import json

from coach import report, tips
from metrics import analyze

ANSWER = "Our reports were late. I was asked to fix it. I wrote a script. It saves 5 hours a week."


def fake(parts):
    def f(system, user):
        return json.dumps({p: {"present": p in parts, "evidence": parts.get(p, "")} for p in
                           ["situation", "task", "action", "result"]})
    return f


def test_tips_prioritise_result_and_cap_at_three():
    r = report("q", "um uh um uh short", None, fake({}))
    assert len(r["tips"]) == 3
    assert r["tips"][0].startswith("End with the outcome")


def test_tips_come_from_measured_numbers():
    words = [{"word": "word", "start": i * 0.25, "end": i * 0.25 + 0.2} for i in range(200)]  # 240 wpm
    sm = analyze(words)
    star = {"parts": {p: {"status": "present", "evidence": "x"} for p in ["situation", "task", "action", "result"]},
            "result_quantified": True}
    t = tips(sm, star)
    assert any("spoke fast" in x for x in t)


def test_full_good_answer_gets_no_missing_part_tips():
    r = report("q", ANSWER, None, fake({"situation": "Our reports were late", "task": "I was asked to fix it",
                                        "action": "I wrote a script", "result": "It saves 5 hours a week"}))
    assert r["star"]["score"] == 100
    assert not any("Open with" in t or "End with" in t for t in r["tips"])


def test_typed_answer_works_without_timestamps():
    r = report("q", ANSWER, None, fake({}))
    assert r["metrics"].wpm == 0.0
