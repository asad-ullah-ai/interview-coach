"""Speech to text with Groq's Whisper (OpenAI-compatible API). Returns text plus word timestamps."""
import hashlib
import json
import os

MODEL = "whisper-large-v3"
BASE_URL = "https://api.groq.com/openai/v1"
CACHE_DIR = os.environ.get("COACH_ASR_CACHE", "results/asr_cache")
# A prompt full of fillers nudges Whisper to keep them instead of cleaning them up.
# This is a known trick; how well it works is something to measure on your own recordings.
FILLER_PROMPT = "Umm, so, uh, let me think... hmm, well, you know, I mean, uh, like, okay."


def _get(obj, name, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def to_result(resp) -> dict:
    words = [{"word": _get(w, "word", ""), "start": float(_get(w, "start", 0.0)), "end": float(_get(w, "end", 0.0))}
             for w in (_get(resp, "words", None) or [])]
    return {"text": (_get(resp, "text", "") or "").strip(), "words": words}


def transcribe(audio_bytes: bytes, filename: str = "answer.wav", client=None, keep_fillers: bool = True) -> dict:
    """Return {"text", "words", "cached"}. `client` can be a fake in tests."""
    key = hashlib.sha256(audio_bytes + str(keep_fillers).encode() + MODEL.encode()).hexdigest()
    path = os.path.join(CACHE_DIR, key + ".json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return {**json.load(f), "cached": True}
    if client is None:
        from openai import OpenAI
        if not os.environ.get("GROQ_API_KEY"):
            raise RuntimeError("Set GROQ_API_KEY to transcribe audio.")
        client = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url=BASE_URL)
    kwargs = dict(model=MODEL, file=(filename, audio_bytes), response_format="verbose_json",
                  timestamp_granularities=["word"], language="en", temperature=0.0)
    if keep_fillers:
        kwargs["prompt"] = FILLER_PROMPT
    result = to_result(client.audio.transcriptions.create(**kwargs))
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f)
    return {**result, "cached": False}
