"""STAR judge. The LLM only says which parts of the answer are present and quotes the line it used.

Code then checks every quote really appears in the answer, and code computes the score.
The model never produces a score, and a part it cannot back up with a real quote does not count.
"""
import json
import re

PARTS = ["situation", "task", "action", "result"]
POINTS_PER_PART = 25

SYSTEM = """You check interview answers against the STAR format. Reply with JSON only, no other text.

Definitions:
- situation: the background. Where, when, what was going on. A job title or "I work as..." alone is NOT a situation.
- task: the candidate's own goal or responsibility in that situation: what they had to achieve.
- action: specific steps the candidate personally took. Vague "we worked hard" or "I gave my best" is NOT an action.
- result: the outcome that followed from the actions (what changed, what was achieved). Only what the candidate
  learned or felt, with no outcome, is NOT a result.

For each part give "present" (true/false) and "evidence": ONE short phrase (max 25 words) copied EXACTLY, word for word,
from the answer. If the part is absent, present=false and evidence="".

Format: {"situation": {"present": true, "evidence": "..."}, "task": {...}, "action": {...}, "result": {...}}"""


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", s.lower())).strip()


def quote_in_answer(evidence: str, answer: str) -> bool:
    e = _norm(evidence)
    return bool(e) and e in _norm(answer)


def parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON in model reply")
    return json.loads(m.group(0))


_QUANT = re.compile(r"\d|%|\b(double[d]?|triple[d]?|tripled|halved|twice|half|percent)\b", re.I)


def is_quantified(evidence: str) -> bool:
    return bool(_QUANT.search(evidence or ""))


def judge(question: str, answer: str, llm_fn) -> dict:
    """llm_fn(system, user) -> reply text. Returns per-part status and a code-computed score."""
    user = f"Interview question: {question}\n\nCandidate's answer:\n\"\"\"\n{answer}\n\"\"\""
    raw = {}
    error = None
    try:
        raw = parse_json(llm_fn(SYSTEM, user))
    except Exception as e:  # noqa: BLE001  (bad JSON or API failure: report it, never guess)
        error = f"{type(e).__name__}: {e}"

    parts = {}
    for p in PARTS:
        item = raw.get(p) if isinstance(raw.get(p), dict) else {}
        claimed = bool(item.get("present")) if isinstance(item.get("present"), bool) else False
        evidence = item.get("evidence") if isinstance(item.get("evidence"), str) else ""
        if claimed and quote_in_answer(evidence, answer):
            status = "present"
        elif claimed:
            status = "unsupported"      # model said yes but its quote is not in the answer: rejected
            evidence = ""
        else:
            status = "absent"
            evidence = ""
        parts[p] = {"status": status, "evidence": evidence}

    score = sum(POINTS_PER_PART for p in PARTS if parts[p]["status"] == "present")
    return {
        "parts": parts,
        "score": score,
        "result_quantified": parts["result"]["status"] == "present" and is_quantified(parts["result"]["evidence"]),
        "unsupported": [p for p in PARTS if parts[p]["status"] == "unsupported"],
        "error": error,
    }
