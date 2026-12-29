import json
import os

from streamlit.testing.v1 import AppTest

import llm

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
ANS = "Our reports were late. I was asked to fix it. I wrote a script. It saves 5 hours a week."


def _fake(model, system, user, **kw):
    parts = {"situation": "Our reports were late", "task": "I was asked to fix it",
             "action": "I wrote a script", "result": "It saves 5 hours a week"}
    return {"text": json.dumps({p: {"present": True, "evidence": e} for p, e in parts.items()})}


def test_typed_answer_with_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(llm, "complete", _fake)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    at.text_area(key="typed").set_value(ANS).run()
    [b for b in at.button if b.label == "Analyze typed answer"][0].click().run()
    assert not at.exception
    assert any(m.value == "100 / 100" for m in at.metric)
    assert any("Our reports were late" in x.value for x in at.markdown)


def test_no_key_still_gives_speech_numbers(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert at.warning
    at.text_area(key="typed").set_value("um I think uh it went well").run()
    [b for b in at.button if b.label == "Analyze typed answer"][0].click().run()
    assert not at.exception
    assert any(m.label == "Words" and m.value == "7" for m in at.metric)


def test_invented_quote_is_shown_as_not_counted(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(llm, "complete", lambda *a, **k: {"text": json.dumps(
        {"result": {"present": True, "evidence": "sales grew 300 percent"}})})
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_area(key="typed").set_value(ANS).run()
    [b for b in at.button if b.label == "Analyze typed answer"][0].click().run()
    assert any(m.value == "0 / 100" for m in at.metric)
    assert any("not in your answer" in x.value for x in at.markdown)
