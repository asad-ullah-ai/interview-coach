"""Score the STAR judge on the 60 labeled answers.

Live run (needs GROQ_API_KEY):   python eval.py --model openai/gpt-oss-120b --save results/llm_replies_run1.json
Replay saved replies (no key):   python eval.py --replay results/llm_replies_run1.json
Fill only the empty replies:     python eval.py --resume results/llm_replies_run1.json --save results/llm_replies_run1.json
Use the first N answers only:    add --limit 30

Rows reported:
  claims only        trust whatever the model says is present (no quote check)
  with quote check   what the app does: a part counts only if its quote is really in the answer
"""
import argparse
import csv
import json
import os
import sys

from star import PARTS, POINTS_PER_PART, _norm, judge, parse_json

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "answers_labeled.csv")


def load_rows(path: str = DATA) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for p in PARTS:
            r[p] = int(r[p])
    return rows


def _claims(reply: str) -> dict:
    """What the model claims per part, with no quote check."""
    try:
        raw = parse_json(reply)
    except Exception:  # noqa: BLE001
        return {p: False for p in PARTS}
    return {p: bool(raw.get(p, {}).get("present")) is True and isinstance(raw.get(p, {}).get("present"), bool)
            if isinstance(raw.get(p), dict) else False for p in PARTS}


def _on_target(evidence: str, true_sentence: str) -> bool:
    e, t = _norm(evidence), _norm(true_sentence)
    return bool(e) and bool(t) and (e in t or t in e)


def score(rows: list[dict], replies: dict) -> dict:
    n = len(rows)
    out = {}
    for mode in ("claims only", "with quote check"):
        tp = fp = fn = tn = 0
        fp_decoy = 0          # said "present" for a part that only had a decoy sentence
        exact = 0
        abs_err = 0
        for r in rows:
            reply = replies[r["id"]]
            if mode == "claims only":
                pred = _claims(reply)
            else:
                res = judge(r["question"], r["answer"], lambda s, u, reply=reply: reply)
                pred = {p: res["parts"][p]["status"] == "present" for p in PARTS}
            for p in PARTS:
                lab = bool(r[p])
                if pred[p] and lab:
                    tp += 1
                elif pred[p] and not lab:
                    fp += 1
                    fp_decoy += 1
                elif not pred[p] and lab:
                    fn += 1
                else:
                    tn += 1
            pred_score = sum(POINTS_PER_PART for p in PARTS if pred[p])
            true_score = sum(POINTS_PER_PART for p in PARTS if r[p])
            exact += pred_score == true_score
            abs_err += abs(pred_score - true_score)
        total = tp + fp + fn + tn
        out[mode] = {
            "part_accuracy": round((tp + tn) / total, 4),
            "false_credit": fp,           # gave credit for a part that is not there (the dangerous error: flatters the user)
            "missed_credit": fn,          # failed to see a part that is there
            "present_parts": tp + fn,
            "absent_parts": tn + fp,
            "exact_score": f"{exact}/{n}",
            "mean_abs_score_error": round(abs_err / n, 2),
        }
    # evidence quality and guardrail rejections (only meaningful with the quote check)
    on_t = checked = unsupported = 0
    for r in rows:
        res = judge(r["question"], r["answer"], lambda s, u, rid=r["id"]: replies[rid])
        unsupported += len(res["unsupported"])
        for p in PARTS:
            if r[p] and res["parts"][p]["status"] == "present":
                checked += 1
                on_t += _on_target(res["parts"][p]["evidence"], r[f"true_{p}"])
    out["quotes_rejected_by_guardrail"] = unsupported
    out["evidence_on_correct_sentence"] = f"{on_t}/{checked}"
    out["n_answers"] = n
    out["empty_replies"] = sum(1 for r in rows if not replies[r["id"]].strip())
    return out


def live_replies(rows: list[dict], model: str, existing: dict | None = None) -> dict:
    """Ask the model for each answer. With `existing`, keep replies that are already non-empty and ask only for the rest."""
    from llm import complete
    from star import SYSTEM
    replies = dict(existing or {})
    for i, r in enumerate(rows, 1):
        if replies.get(r["id"], "").strip():
            continue
        user = f"Interview question: {r['question']}\n\nCandidate's answer:\n\"\"\"\n{r['answer']}\n\"\"\""
        replies[r["id"]] = complete(model, SYSTEM, user, temperature=0.0, max_tokens=3000)["text"]
        if i % 10 == 0:
            print(f"  {i}/{len(rows)}", file=sys.stderr)
    return replies


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--replay")
    ap.add_argument("--save")
    ap.add_argument("--resume", help="replies json to continue from: only empty or missing replies are requested again")
    ap.add_argument("--limit", type=int, help="use only the first N answers")
    a = ap.parse_args()
    rows = load_rows()[: a.limit] if a.limit else load_rows()
    if a.replay:
        with open(a.replay, encoding="utf-8") as f:
            replies = json.load(f)
    else:
        existing = json.load(open(a.resume, encoding="utf-8")) if a.resume else None
        replies = live_replies(rows, a.model, existing)
        if a.save:
            os.makedirs(os.path.dirname(a.save) or ".", exist_ok=True)
            with open(a.save, "w", encoding="utf-8") as f:
                json.dump(replies, f, indent=1, ensure_ascii=False)
    res = score(rows, replies)
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
