"""Speech metrics from word timestamps. No AI in this file: plain arithmetic you can check by hand.

Input is a list of words: [{"word": "hello", "start": 0.0, "end": 0.4}, ...] (the shape Whisper returns).
All thresholds are defaults you can change. They are rough coaching guidelines, not science.
"""
import re
from dataclasses import dataclass, field

# Hesitation sounds. Whisper often drops these from transcripts (see README), so counts are a floor.
HESITATIONS = {"um", "uh", "uhm", "umm", "er", "erm", "ah", "hmm", "hm", "mm"}
# Phrase fillers, matched on consecutive words.
FILLER_PHRASES = [("you", "know"), ("i", "mean"), ("kind", "of"), ("sort", "of")]

PACE_LOW = 110      # words per minute below this = slow
PACE_HIGH = 170     # words per minute above this = fast
LONG_PAUSE_S = 1.0  # a gap between words at least this long counts as a long pause


def normalize(word: str) -> str:
    return re.sub(r"[^a-z0-9']", "", word.lower())


@dataclass
class SpeechMetrics:
    word_count: int
    duration_s: float
    wpm: float
    pace: str                      # "slow" | "good" | "fast" | "too short to tell"
    hesitations: int
    filler_phrases: int
    fillers_per_100_words: float
    long_pauses: list = field(default_factory=list)   # [{"after_word": str, "at_s": float, "gap_s": float}]
    longest_pause_s: float = 0.0
    i_count: int = 0
    we_count: int = 0


def count_fillers(tokens: list[str]) -> tuple[int, int]:
    """Return (hesitation sounds, filler phrases) in a list of normalized words."""
    hes = sum(1 for t in tokens if t in HESITATIONS)
    phr = 0
    for i in range(len(tokens) - 1):
        if (tokens[i], tokens[i + 1]) in FILLER_PHRASES:
            phr += 1
    return hes, phr


def pace_label(wpm: float, duration_s: float) -> str:
    if duration_s < 10:
        return "too short to tell"
    if wpm < PACE_LOW:
        return "slow"
    if wpm > PACE_HIGH:
        return "fast"
    return "good"


def analyze(words: list[dict], long_pause_s: float = LONG_PAUSE_S) -> SpeechMetrics:
    words = [w for w in words if normalize(w.get("word", ""))]
    if not words:
        return SpeechMetrics(0, 0.0, 0.0, "too short to tell", 0, 0, 0.0)
    tokens = [normalize(w["word"]) for w in words]
    duration = max(0.0, words[-1]["end"] - words[0]["start"])
    wpm = (len(words) / duration * 60.0) if duration > 0 else 0.0

    pauses = []
    for prev, nxt in zip(words, words[1:]):
        gap = nxt["start"] - prev["end"]
        if gap >= long_pause_s:
            pauses.append({"after_word": prev["word"].strip(), "at_s": round(prev["end"], 2), "gap_s": round(gap, 2)})

    hes, phr = count_fillers(tokens)
    return SpeechMetrics(
        word_count=len(words),
        duration_s=round(duration, 2),
        wpm=round(wpm, 1),
        pace=pace_label(wpm, duration),
        hesitations=hes,
        filler_phrases=phr,
        fillers_per_100_words=round((hes + phr) / len(words) * 100, 1),
        long_pauses=pauses,
        longest_pause_s=max((p["gap_s"] for p in pauses), default=0.0),
        i_count=sum(1 for t in tokens if t in {"i", "i'm", "i've", "i'd", "i'll", "my"}),
        we_count=sum(1 for t in tokens if t in {"we", "we're", "we've", "we'd", "we'll", "our"}),
    )


def analyze_text(text: str) -> SpeechMetrics:
    """No timestamps (typed answer): word count, fillers and I/we only. Pace and pauses stay empty."""
    tokens = [normalize(t) for t in text.split()]
    tokens = [t for t in tokens if t]
    hes, phr = count_fillers(tokens)
    n = len(tokens)
    return SpeechMetrics(
        word_count=n, duration_s=0.0, wpm=0.0, pace="too short to tell",
        hesitations=hes, filler_phrases=phr,
        fillers_per_100_words=round((hes + phr) / n * 100, 1) if n else 0.0,
        i_count=sum(1 for t in tokens if t in {"i", "i'm", "i've", "i'd", "i'll", "my"}),
        we_count=sum(1 for t in tokens if t in {"we", "we're", "we've", "we'd", "we'll", "our"}),
    )
