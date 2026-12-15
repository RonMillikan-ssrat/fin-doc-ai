"""Immutable raw storage shared by all sources.

- Files are written to a temp name, fsynced, then renamed, so a crash never
  leaves a partial file under the final name.
- Each source keeps a manifest.jsonl; a record is appended only after its file
  is fully on disk. The manifest is the source of truth for "already have it".
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


class Manifest:
    """Append-only JSONL manifest keyed by one field of each record."""

    def __init__(self, path: Path, key: str):
        self.path = path
        self.key = key
        self.records: dict[str, dict] = {}
        if path.exists():
            with path.open() as fh:
                for line in fh:
                    if line.strip():
                        rec = json.loads(line)
                        self.records[rec[key]] = rec

    def __contains__(self, k: str) -> bool:
        return k in self.records

    def __len__(self) -> int:
        return len(self.records)

    def append(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
        self.records[record[self.key]] = record
