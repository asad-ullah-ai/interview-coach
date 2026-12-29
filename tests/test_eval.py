import json

from eval import load_rows, score
from star import PARTS


def oracle(rows):
    """A perfect model: says present exactly when the label says so, quoting the true sentence."""
    out = {}
    for r in rows:
        d = {p: {"present": bool(r[p]), "evidence": r[f"true_{p}"] if r[p] else ""} for p in PARTS}
        out[r["id"]] = json.dumps(d)
    return out


def flatterer(rows):
    """A model that claims every part is present and invents quotes."""
    return {r["id"]: json.dumps({p: {"present": True, "evidence": "made up words that are not in the answer"} for p in PARTS})
            for r in rows}


def test_dataset_shape():
    rows = load_rows()
    assert len(rows) == 60 and len({r["id"] for r in rows}) == 60
    for r in rows:   # each labeled-true part really has its true sentence inside the answer
        for p in PARTS:
            assert (bool(r[f"true_{p}"]) and r[f"true_{p}"] in r["answer"]) == bool(r[p])


def test_oracle_scores_perfectly():
    rows = load_rows()
    res = score(rows, oracle(rows))
    for mode in ("claims only", "with quote check"):
        assert res[mode]["part_accuracy"] == 1.0 and res[mode]["false_credit"] == 0 and res[mode]["missed_credit"] == 0
    assert res["quotes_rejected_by_guardrail"] == 0
    a, b = res["evidence_on_correct_sentence"].split("/")
    assert a == b


def test_guardrail_stops_a_flatterer():
    rows = load_rows()
    res = score(rows, flatterer(rows))
    assert res["claims only"]["false_credit"] == res["claims only"]["absent_parts"]
    assert res["with quote check"]["false_credit"] == 0       # every invented quote rejected
    assert res["with quote check"]["missed_credit"] == res["with quote check"]["present_parts"]
    assert res["quotes_rejected_by_guardrail"] == 240


def test_empty_replies_are_counted():
    rows = load_rows()
    rep = oracle(rows)
    rep[rows[0]["id"]] = ""
    rep[rows[1]["id"]] = "  "
    res = score(rows, rep)
    assert res["empty_replies"] == 2


def test_resume_only_asks_for_missing_or_empty(monkeypatch):
    import eval as E
    import llm
    rows = load_rows()[:4]
    asked = []

    def fake_complete(model, system, user, **kw):
        asked.append(user)
        return {"text": "NEW"}

    monkeypatch.setattr(llm, "complete", fake_complete)
    existing = {rows[0]["id"]: "keep me", rows[1]["id"]: "", rows[2]["id"]: "keep too"}   # rows[3] missing
    out = E.live_replies(rows, "m", existing)
    assert len(asked) == 2
    assert out[rows[0]["id"]] == "keep me" and out[rows[1]["id"]] == "NEW" and out[rows[3]["id"]] == "NEW"
