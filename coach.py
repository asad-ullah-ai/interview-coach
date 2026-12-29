"""Put the pieces together: speech metrics + STAR check -> a short report with at most 3 tips.

Every tip comes from a fixed rule on measured numbers. No AI writes the advice.
"""
from metrics import analyze, analyze_text
from star import judge

TIP_MISSING = {
    "situation": "Open with the background in one or two sentences: where, when, what was happening.",
    "task": "Say what YOU had to achieve or were responsible for in that situation.",
    "action": "Describe the specific steps you took yourself, in order.",
    "result": "End with the outcome. What changed because of what you did?",
}
SHORT_WORDS = 90     # rough guideline: below this the answer is usually too thin
LONG_WORDS = 350     # above this answers usually ramble (about 2.5 minutes of speech)
FILLER_LIMIT = 4.0   # filler words per 100 words
PAUSE_LIMIT = 3      # long pauses (1s or more)


def tips(sm, star: dict) -> list[str]:
    out = []
    for p in ("result", "action", "task", "situation"):
        if star["parts"][p]["status"] != "present":
            out.append(TIP_MISSING[p])
    if star["parts"]["result"]["status"] == "present" and not star["result_quantified"]:
        out.append("Make the result concrete with a number (percent, time saved, count) if you honestly have one.")
    if sm.word_count and sm.word_count < SHORT_WORDS:
        out.append(f"Your answer is short ({sm.word_count} words). Add detail on what you did and why.")
    if sm.word_count > LONG_WORDS:
        out.append(f"Your answer is long ({sm.word_count} words). Cut it to the key steps and the result.")
    if sm.pace == "fast":
        out.append(f"You spoke fast ({sm.wpm:.0f} words per minute). Slow down on the key points.")
    if sm.pace == "slow":
        out.append(f"You spoke slowly ({sm.wpm:.0f} words per minute). Aim for a steadier flow.")
    if sm.fillers_per_100_words > FILLER_LIMIT:
        out.append(f"Filler words: {sm.fillers_per_100_words} per 100 words. Pause silently instead of saying um/uh.")
    if len(sm.long_pauses) >= PAUSE_LIMIT:
        out.append(f"{len(sm.long_pauses)} long pauses (1s or more). Plan your first sentence before you start.")
    if sm.we_count > sm.i_count and sm.we_count >= 3:
        out.append("You say 'we' much more than 'I'. Make clear what you personally did.")
    return out[:3]


def report(question: str, transcript: str, words: list[dict] | None, llm_fn) -> dict:
    sm = analyze(words) if words else analyze_text(transcript)
    star = judge(question, transcript, llm_fn)
    return {"metrics": sm, "star": star, "tips": tips(sm, star)}
