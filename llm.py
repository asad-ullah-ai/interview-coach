"""One function, complete(), that talks to any OpenAI-compatible API (Groq, Gemini) with a disk cache.

The cache means re-running a suite costs nothing for cases already answered, so you can fix a
check or a report and re-run without spending free-tier quota.
"""
import hashlib
import json
import os
import time

PROVIDERS = {
    "groq": {"key": "GROQ_API_KEY", "base_url": "https://api.groq.com/openai/v1"},
    "gemini": {"key": "GEMINI_API_KEY", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/"},
}
CACHE_PATH = os.environ.get("COACH_LLM_CACHE", "results/llm_cache.jsonl")
_cache = None


def get_provider():
    forced = os.environ.get("LLM_PROVIDER")
    if forced:
        return forced
    for name, cfg in PROVIDERS.items():
        if os.environ.get(cfg["key"]):
            return name
    return None


def _load_cache():
    global _cache
    if _cache is None:
        _cache = {}
        if os.path.exists(CACHE_PATH):
            with open(CACHE_PATH, encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        _cache[rec["key"]] = rec["value"]
                    except (ValueError, KeyError):
                        continue
    return _cache


def _save(key, value):
    os.makedirs(os.path.dirname(CACHE_PATH) or ".", exist_ok=True)
    with open(CACHE_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")


def _with_retry(fn, tries: int = 4):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            limited = getattr(e, "status_code", None) == 429 or "RateLimit" in type(e).__name__
            if not limited or i == tries - 1:
                raise
            time.sleep(8 * (i + 1))


def complete(model: str, system: str, user: str, temperature: float = 0.0, max_tokens: int = 1500) -> dict:
    """Return {"text", "latency_s", "tokens", "cached"}."""
    provider = get_provider()
    if provider not in PROVIDERS:
        raise RuntimeError("No API key found. Set GROQ_API_KEY or GEMINI_API_KEY.")
    cfg = PROVIDERS[provider]
    base_url = os.environ.get("LLM_BASE_URL") or cfg["base_url"]
    key = hashlib.sha256(json.dumps([provider, base_url, model, system, user, temperature, max_tokens]).encode()).hexdigest()
    cache = _load_cache()
    if key in cache and cache[key].get("text", "").strip():   # an empty cached reply is treated as a miss
        return {**cache[key], "cached": True}
    from openai import OpenAI

    client = OpenAI(api_key=os.environ[cfg["key"]], base_url=base_url)
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    t0 = time.time()
    text, tokens, budget = "", 0, max_tokens
    # Reasoning models spend tokens thinking before they answer. If the budget runs out the reply is empty.
    # Retry with a bigger budget instead of returning (or caching) an empty answer.
    for _ in range(3):
        resp = _with_retry(lambda: client.chat.completions.create(model=model, messages=msgs, temperature=temperature, max_tokens=budget))
        text = resp.choices[0].message.content or ""
        tokens += getattr(resp.usage, "total_tokens", None) or 0
        if text.strip():
            break
        budget *= 3
    value = {"text": text, "latency_s": round(time.time() - t0, 2), "tokens": tokens}
    if text.strip():
        cache[key] = value
        _save(key, value)
    return {**value, "cached": False}
