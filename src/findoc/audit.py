"""Tamper-evident audit log and run records.

Hash chain
----------
data/audit/runs.jsonl is append-only. Each record carries:
    seq          1, 2, 3, ...
    prev_hash    record_hash of the previous record ("GENESIS" for the first)
    record_hash  sha256 of the canonical JSON of the record without record_hash
Editing, deleting, inserting or reordering any line breaks the chain, and
`findoc audit-verify` reports the first bad record. This shows tampering; it
does not prevent it. In production the log would also go to write-once storage
(e.g. S3 Object Lock) and the latest hash would be anchored somewhere separate.

Run records
-----------
Every command that reads or writes data runs inside `audited_run`, which
records who/what/when/with-which-code, the full config (secrets/PII redacted),
input and output fingerprints, counts, and success or failure. Failed runs are
recorded too: an audit trail that only shows successes is not an audit trail.
"""
from __future__ import annotations

import fcntl
import getpass
import hashlib
import json
import platform
import socket
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from .storage import utc_now

GENESIS = "GENESIS"
REDACT_KEYS = {"user_agent"}  # contains a personal email address
PACKAGES = ("findoc", "pypdf", "requests", "cryptography", "numpy", "scipy",
            "torch", "sentence-transformers", "transformers")


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def file_sha256(path: Path, bufsize: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


def fileset_digest(paths: list[Path], root: Path) -> dict:
    """One fingerprint for a set of files: sha256 over sorted (relpath, sha256) pairs."""
    entries = sorted((str(p.relative_to(root)), file_sha256(p)) for p in paths)
    return {
        "count": len(entries),
        "digest": hashlib.sha256(canonical(entries)).hexdigest(),
        "bytes": sum(p.stat().st_size for p in paths),
    }


def redact(obj):
    if isinstance(obj, dict):
        return {
            k: (f"redacted-sha256:{hashlib.sha256(str(v).encode()).hexdigest()[:16]}"
                if k in REDACT_KEYS and v else redact(v))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [redact(v) for v in obj]
    return obj


# ---------------------------------------------------------------- hash chain

class AuditLog:
    def __init__(self, path: Path):
        self.path = path

    def append(self, record: dict) -> dict:
        """Append under an exclusive file lock so concurrent runs can't fork the chain."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+", encoding="utf-8") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                fh.seek(0)
                last = None
                for line in fh:
                    if line.strip():
                        last = line
                prev = json.loads(last) if last else None
                rec = dict(record)
                rec["seq"] = prev["seq"] + 1 if prev else 1
                rec["prev_hash"] = prev["record_hash"] if prev else GENESIS
                rec["record_hash"] = hashlib.sha256(canonical(rec)).hexdigest()
                fh.seek(0, 2)
                fh.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
                fh.flush()
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
        return rec

    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(l) for l in self.path.read_text(encoding="utf-8").splitlines() if l.strip()]


@dataclass
class VerifyResult:
    ok: bool
    records: int
    bad_line: int | None = None
    reason: str = ""


def verify_chain(path: Path) -> VerifyResult:
    if not path.exists():
        return VerifyResult(True, 0)
    prev_hash, n = GENESIS, 0
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            return VerifyResult(False, n, lineno, "not valid JSON")
        n += 1
        stored = rec.pop("record_hash", None)
        if rec.get("seq") != n:
            return VerifyResult(False, n - 1, lineno, f"seq {rec.get('seq')} != expected {n}")
        if rec.get("prev_hash") != prev_hash:
            return VerifyResult(False, n - 1, lineno, "prev_hash does not match previous record")
        if hashlib.sha256(canonical(rec)).hexdigest() != stored:
            return VerifyResult(False, n - 1, lineno, "record_hash mismatch (record was modified)")
        prev_hash = stored
    return VerifyResult(True, n)


# ---------------------------------------------------------------- run records

def _git_info(cwd: Path) -> dict:
    def run(*args):
        r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else None

    try:
        commit = run("rev-parse", "HEAD")
        if commit is None:
            return {"commit": None}
        dirty = bool(run("status", "--porcelain", "--untracked-files=no"))
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None}


def _versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for pkg in PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return out


def new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]


@dataclass
class RunContext:
    run_id: str
    data_dir: Path
    inputs: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    status: str = "ok"

    def add_file(self, kind: str, label: str, path: Path) -> None:
        target = self.inputs if kind == "input" else self.outputs
        if path.exists():
            target[label] = {"path": str(path), "sha256": file_sha256(path), "bytes": path.stat().st_size}
        else:
            target[label] = {"path": str(path), "missing": True}

    def add_fileset(self, kind: str, label: str, paths: list[Path]) -> None:
        target = self.inputs if kind == "input" else self.outputs
        target[label] = fileset_digest(paths, self.data_dir)

    def input(self, label: str, path: Path) -> None:
        self.add_file("input", label, path)

    def output(self, label: str, path: Path) -> None:
        self.add_file("output", label, path)


@contextmanager
def audited_run(data_dir: Path, command: str, args: dict, config: dict, repo_dir: Path | None = None):
    ctx = RunContext(new_run_id(), data_dir)
    started, t0 = utc_now(), time.monotonic()
    error = None
    try:
        yield ctx
    except BaseException as exc:
        ctx.status = "error"
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        AuditLog(data_dir / "audit" / "runs.jsonl").append({
            "type": "run",
            "run_id": ctx.run_id,
            "command": command,
            "args": redact(args),
            "config": redact(config),
            "config_sha256": hashlib.sha256(canonical(redact(config))).hexdigest(),
            "code": _git_info(repo_dir or Path.cwd()),
            "versions": _versions(),
            "user": getpass.getuser(),
            "host": socket.gethostname(),
            "platform": platform.platform(),
            "started_at": started,
            "finished_at": utc_now(),
            "elapsed_s": round(time.monotonic() - t0, 3),
            "status": ctx.status,
            "error": error,
            "inputs": ctx.inputs,
            "outputs": ctx.outputs,
            "counts": ctx.counts,
        })
