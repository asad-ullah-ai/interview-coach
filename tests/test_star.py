import json

from star import judge, quote_in_answer, is_quantified

ANSWER = ("Last spring our weekly report kept arriving late. I was asked to fix it. "
          "I wrote a script that pulled the data at night and emailed it at six. "
          "Reports now arrive on time and it saves about 5 hours a week.")
Q = "Tell me about a time you improved a process."


def reply(**parts):
    base = {p: {"present": False, "evidence": ""} for p in ["situation", "task", "action", "result"]}
    base.update(parts)
    return json.dumps(base)


def test_full_answer_scores_100_and_is_quantified():
    r = judge(Q, ANSWER, lambda s, u: reply(
        situation={"present": True, "evidence": "our weekly report kept arriving late"},
        task={"present": True, "evidence": "I was asked to fix it"},
        action={"present": True, "evidence": "I wrote a script that pulled the data at night"},
        result={"present": True, "evidence": "it saves about 5 hours a week"}))
    assert r["score"] == 100 and r["result_quantified"] and not r["unsupported"]


def test_invented_quote_is_rejected_and_not_scored():
    r = judge(Q, ANSWER, lambda s, u: reply(
        result={"present": True, "evidence": "revenue grew by 40 percent"}))
    assert r["parts"]["result"]["status"] == "unsupported"
    assert r["score"] == 0 and r["unsupported"] == ["result"]


def test_quote_match_ignores_case_and_punctuation():
    assert quote_in_answer("Reports now arrive on time!", ANSWER)
    assert not quote_in_answer("", ANSWER)


def test_present_without_evidence_does_not_count():
    r = judge(Q, ANSWER, lambda s, u: reply(action={"present": True, "evidence": ""}))
    assert r["parts"]["action"]["status"] == "unsupported" and r["score"] == 0


def test_reply_with_extra_text_around_json_still_parses():
    raw = "Sure! Here you go:\n" + reply(task={"present": True, "evidence": "I was asked to fix it"}) + "\nHope it helps"
    assert judge(Q, ANSWER, lambda s, u: raw)["score"] == 25


def test_garbage_reply_gives_zero_and_reports_error():
    r = judge(Q, ANSWER, lambda s, u: "I cannot do that")
    assert r["score"] == 0 and r["error"]


def test_api_failure_is_reported_not_guessed():
    def boom(s, u):
        raise RuntimeError("429")
    r = judge(Q, ANSWER, boom)
    assert r["score"] == 0 and "429" in r["error"]


def test_wrong_types_are_treated_as_absent():
    r = judge(Q, ANSWER, lambda s, u: json.dumps({"situation": "yes", "task": {"present": "true", "evidence": "x"}}))
    assert r["score"] == 0 and r["error"] is None


def test_quantified_detection():
    assert is_quantified("saves 5 hours") and is_quantified("we doubled sales") and is_quantified("cut errors by half")
    assert not is_quantified("things improved a lot")
