import json
import types

import llm


class FakeCompletions:
    def __init__(self, texts):
        self.texts, self.calls = list(texts), []

    def create(self, **kw):
        self.calls.append(kw)
        msg = types.SimpleNamespace(content=self.texts.pop(0))
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)],
                                     usage=types.SimpleNamespace(total_tokens=10))


def _patch(monkeypatch, tmp_path, texts):
    comp = FakeCompletions(texts)
    fake_client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=comp))
    import openai
    monkeypatch.setattr(openai, "OpenAI", lambda **kw: fake_client)
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setattr(llm, "CACHE_PATH", str(tmp_path / "c.jsonl"))
    monkeypatch.setattr(llm, "_cache", None)
    return comp


def test_empty_reply_is_retried_with_bigger_budget(monkeypatch, tmp_path):
    comp = _patch(monkeypatch, tmp_path, ["", "", '{"ok": 1}'])
    out = llm.complete("m", "sys", "usr", max_tokens=600)
    assert out["text"] == '{"ok": 1}'
    assert [c["max_tokens"] for c in comp.calls] == [600, 1800, 5400]


def test_empty_reply_is_never_cached(monkeypatch, tmp_path):
    comp = _patch(monkeypatch, tmp_path, ["", "", "", "later answer"])
    assert llm.complete("m", "s", "u")["text"] == ""           # all three tries empty
    assert not (tmp_path / "c.jsonl").exists()
    assert llm.complete("m", "s", "u")["text"] == "later answer"   # asked again, not served from cache
    assert len(comp.calls) == 4


def test_good_reply_is_cached(monkeypatch, tmp_path):
    comp = _patch(monkeypatch, tmp_path, ["fine"])
    llm.complete("m", "s", "u")
    again = llm.complete("m", "s", "u")
    assert again["cached"] and len(comp.calls) == 1


def test_old_empty_cache_entry_counts_as_miss(monkeypatch, tmp_path):
    comp = _patch(monkeypatch, tmp_path, ["real answer"])
    key = None
    # write an empty entry for the same request
    import hashlib
    key = hashlib.sha256(json.dumps(["groq", llm.PROVIDERS["groq"]["base_url"], "m", "s", "u", 0.0, 1500]).encode()).hexdigest()
    (tmp_path / "c.jsonl").write_text(json.dumps({"key": key, "value": {"text": "", "latency_s": 0, "tokens": 0}}) + "\n")
    assert llm.complete("m", "s", "u")["text"] == "real answer"
