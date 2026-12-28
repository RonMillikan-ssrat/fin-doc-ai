import json

import pytest

from findoc.answer import (
    PROMPT_VERSION, answer_question, audit_answer, build_user_prompt, parse_response, resolve_citations,
)
from findoc.audit import verify_chain
from findoc.eval.answers import (
    extract_numbers, numbers_match, numeric_verdict, parse_judge, score_answer, summarize_answers,
)
from findoc.eval.compare import compare_flag
from findoc.llm import AnthropicLLM, LLMError, LLMResponse, LLMSpec, OpenAICompatibleLLM, make_llm
from findoc.retrieve import Hit, Retriever, build_index
from tests.test_retrieval import _chunks, _golden


# ---------------- HTTP clients (fake session; no network) ----------------

class FakeResp:
    def __init__(self, status, data, headers=None):
        self.status_code, self._data, self.headers = status, data, headers or {}
        self.text = json.dumps(data)

    def json(self):
        return self._data


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def post(self, url, headers, json, timeout):
        self.calls.append({"url": url, "headers": headers, "json": json})
        return self.responses.pop(0)


def test_anthropic_request_shape_and_parsing(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "sk-test")
    sess = FakeSession([FakeResp(200, {
        "id": "msg_1", "model": "claude-sonnet-5-6", "stop_reason": "end_turn",
        "content": [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "hello"}],
        "usage": {"input_tokens": 10, "output_tokens": 3}}, {"request-id": "req_9"})])
    llm = AnthropicLLM(LLMSpec(api_key_env="TEST_KEY", max_tokens=50), session=sess)
    r = llm.complete("sys", "user q")
    call = sess.calls[0]
    assert call["url"] == "https://api.anthropic.com/v1/messages"
    assert call["headers"]["anthropic-version"] == "2026-10-21"
    assert call["headers"]["authorization"] == "Bearer sk-test"
    assert call["json"]["system"] == "sys" and call["json"]["max_tokens"] == 50
    assert "temperature" not in call["json"]  # rejected by API version 2026-10-21
    assert (r.text, r.input_tokens, r.output_tokens, r.request_id) == ("hello", 10, 3, "req_9")


def test_anthropic_requires_key(monkeypatch):
    monkeypatch.delenv("NO_SUCH_KEY", raising=False)
    with pytest.raises(LLMError, match="NO_SUCH_KEY"):
        AnthropicLLM(LLMSpec(api_key_env="NO_SUCH_KEY"))


def test_openai_compatible_shape_and_retry(monkeypatch):
    import findoc.llm as llm_mod
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    sess = FakeSession([FakeResp(503, {}), FakeResp(200, {
        "id": "c1", "model": "qwen", "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 1}})])
    llm = OpenAICompatibleLLM(LLMSpec(provider="openai_compatible", model="qwen",
                                      base_url="http://x:1/v1/", api_key_env=""), session=sess)
    r = llm.complete("sys", "u")
    assert sess.calls[1]["url"] == "http://x:1/v1/chat/completions"
    assert sess.calls[1]["json"]["messages"][0] == {"role": "system", "content": "sys"}
    assert sess.calls[1]["json"]["temperature"] == 0.0
    assert (r.text, r.input_tokens, r.output_tokens) == ("hi", 7, 1)


def test_http_error_raises(monkeypatch):
    sess = FakeSession([FakeResp(400, {"error": "bad"})])
    llm = OpenAICompatibleLLM(LLMSpec(provider="openai_compatible", api_key_env=""), session=sess)
    with pytest.raises(LLMError, match="400"):
        llm.complete("s", "u")


def test_make_llm_unknown_provider():
    with pytest.raises(ValueError):
        make_llm(LLMSpec(provider="nope"))


# ---------------- prompt + parsing ----------------

def _hit(rank, doc="A_2018_10K", page=0, text="capex was $1,577 million"):
    return Hit(rank, 1.0, f"{doc}:p{page:04d}:c00", doc, page, "A", "10k", 2018, text)


def test_prompt_labels_sources_with_human_pages():
    p = build_user_prompt("Q?", [_hit(1, page=59), _hit(2, page=3)])
    assert "[S1] A_2018_10K, page 60" in p and "[S2] A_2018_10K, page 4" in p
    assert p.endswith("Question: Q?")


@pytest.mark.parametrize("raw, ans, labels, insuff, mode", [
    ('{"answer": "Capex was $1,577 million [S1].", "citations": ["S1"], "insufficient": false}',
     "Capex was $1,577 million [S1].", ["S1"], False, "json"),
    ('```json\n{"answer": "x [S2]", "citations": [], "insufficient": false}\n```', "x [S2]", ["S2"], False, "json"),
    ('{"answer": "Not in sources.", "citations": [], "insufficient": true}', "Not in sources.", [], True, "json"),
    ("Capex was $1,577 million [S1][S3].", "Capex was $1,577 million [S1][S3].", ["S1", "S3"], False, "text-fallback"),
    ("The sources do not contain this figure.", "The sources do not contain this figure.", [], True, "text-fallback"),
])
def test_parse_response(raw, ans, labels, insuff, mode):
    assert parse_response(raw) == (ans, labels, insuff, mode)


def test_resolve_citations_flags_out_of_range():
    cs = resolve_citations(["S1", "S4"], [_hit(1, page=59)])
    assert cs[0].valid and cs[0].page_index == 59 and not cs[1].valid


# ---------------- end-to-end with a fake LLM ----------------

class FakeLLM:
    provider, model = "fake", "fake-1"

    def __init__(self, text):
        self.text, self.calls = text, []

    def complete(self, system, user):
        self.calls.append((system, user))
        return LLMResponse(self.text, self.model, self.provider, 100, 20, 5.0, "end_turn", "r1")

    def describe(self):
        return {"provider": self.provider, "model": self.model}


def test_answer_and_audit(tmp_path):
    _chunks(tmp_path)
    build_index(tmp_path, "fb", "page")
    r = Retriever(tmp_path, "fb", "page")
    llm = FakeLLM('{"answer": "Dividend declared [S1].", "citations": ["S1"], "insufficient": false}')
    ans, resp = answer_question("dividend declared per share", r, llm, k=2)
    assert ans.citations[0].doc_id == "B_2022_10K" and ans.prompt_version == PROMPT_VERSION
    rec = audit_answer(tmp_path, ans, resp, "ron", "req-1")
    assert rec["raw_output"] == llm.text and rec["sources"][0]["chunk_id"] == ans.sources[0]["chunk_id"]
    assert "sk-" not in json.dumps(rec)
    assert verify_chain(tmp_path / "audit/answers.jsonl").ok


# ---------------- answer scoring ----------------

def test_extract_numbers_scales_and_skips_years():
    assert extract_numbers("In FY2018 capex was $1,577 million") == [1577e6]
    assert extract_numbers("ratio 0.96 and 12.5% in 2019") == [0.96, 12.5]
    assert extract_numbers("$1.5bn, (230) and 4k") == [1.5e9, -230, 4000]


def test_numbers_match_unit_differences():
    assert numbers_match(1577.00, 1577e6)       # gold "in USD millions" vs "$1,577 million"
    assert numbers_match(1.577e9, 1577e6)
    assert not numbers_match(1577, 1600)
    assert not numbers_match(-5, 5)


def test_numeric_verdict():
    assert numeric_verdict("$1577.00", "Capex was $1,577 million [S1].") == "match"
    assert numeric_verdict("$1577.00", "Capex was $1,600 million.") == "mismatch"
    assert numeric_verdict("Yes, it is capital intensive.", "yes") is None   # no numbers: not scorable
    assert numeric_verdict("1, 2, 3 and 4 million", "1") is None             # too many numbers


def test_parse_judge():
    assert parse_judge('{"verdict": "correct", "reason": "same"}') == ("correct", "same")
    assert parse_judge("garbage")[0] == "unparsed"


def test_score_and_summarize(tmp_path):
    _chunks(tmp_path)
    build_index(tmp_path, "fb", "page")
    r = Retriever(tmp_path, "fb", "page")
    item = _golden("q1", "A_2018_10K", [0], "capital expenditure purchases")
    item["answer"] = "$1,577 million"
    good = FakeLLM('{"answer": "It was 1,577 million [S1].", "citations": ["S1"], "insufficient": false}')
    ans, _ = answer_question(item["question"], r, good, k=2)
    res = score_answer(item, ans, (100, 20))
    assert res.retrieved_evidence and res.cited_evidence and res.numeric == "match"
    refuse = FakeLLM('{"answer": "Not stated.", "citations": [], "insufficient": true}')
    ans2, _ = answer_question(item["question"], r, refuse, k=2)
    res2 = score_answer(item, ans2)
    assert res2.numeric is None and res2.insufficient
    s = summarize_answers([res, res2])
    assert s["numeric_match"] == 1 and s["insufficient_when_evidence_retrieved"] == 1


def test_compare_flag():
    a = [{"id": "q1", "ok": False}, {"id": "q2", "ok": True}]
    b = [{"id": "q1", "ok": True}, {"id": "q2", "ok": True}]
    c = compare_flag(a, b, lambda r: r["ok"])
    assert (c.wins, c.losses, c.ties) == (1, 0, 1)


# ---------------- truncation (first real trial: 4 of 10 cut off at max_tokens) ----------------

TRUNCATED = ('{"answer": "Operating margin fell from 20.8% in 2021 to 19.1% in 2022 [S1][S3].\\n\\n'
             '**Underlying:** Margin fell from 22.2% to 20.8% [S1]:\\n-')


def test_parse_recovers_truncated_json_answer():
    ans, labels, insufficient, mode = parse_response(TRUNCATED)
    assert mode == "json-truncated"
    assert ans.startswith("Operating margin fell from 20.8%") and "\n\n**Underlying" in ans
    assert labels == ["S1", "S3"] and insufficient is False


def test_parse_truncated_mid_escape():
    ans, _, _, mode = parse_response('{"answer": "Revenue was $5 million [S2]\\')
    assert mode == "json-truncated" and ans == "Revenue was $5 million [S2]"


def test_truncated_flag_from_stop_reason(tmp_path):
    _chunks(tmp_path)
    build_index(tmp_path, "fb", "page")
    r = Retriever(tmp_path, "fb", "page")

    class Cut(FakeLLM):
        def complete(self, system, user):
            resp = super().complete(system, user)
            resp.stop_reason = "max_tokens"
            return resp

    ans, resp = answer_question("dividend", r, Cut('{"answer": "Dividend was [S1'), k=2)
    assert ans.truncated and ans.parse_mode == "json-truncated"
    rec = audit_answer(tmp_path, ans, resp, "ron", "req-t")
    assert rec["truncated"] is True
    item = _golden("q", "B_2022_10K", [3], "dividend")
    item["answer"] = "x"
    assert summarize_answers([score_answer(item, ans)])["truncated"] == 1


def test_prompt_v2_asks_for_short_plain_answers():
    from findoc.answer import SYSTEM_PROMPT
    assert PROMPT_VERSION == "answer-v2" and "under 150 words" in SYSTEM_PROMPT and "No markdown" in SYSTEM_PROMPT
