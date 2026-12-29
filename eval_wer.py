"""Measure Whisper on YOUR recording: word error rate, and whether the filler prompt keeps um/uh.

Usage: python eval_wer.py --audio my_answer.m4a --ref my_answer.txt
my_answer.txt must hold exactly what you said, including every um/uh (type it while you listen).
Needs GROQ_API_KEY. Prints WER and filler counts with and without the filler prompt.
"""
import argparse
import json

from metrics import analyze_text
from transcribe import transcribe
from wer import wer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--ref", required=True)
    a = ap.parse_args()
    audio = open(a.audio, "rb").read()
    ref = open(a.ref, encoding="utf-8").read()
    ref_m = analyze_text(ref)
    out = {"reference": {"words": ref_m.word_count, "hesitations": ref_m.hesitations}}
    for name, keep in (("with filler prompt", True), ("without filler prompt", False)):
        t = transcribe(audio, a.audio.split("/")[-1], keep_fillers=keep)
        m = analyze_text(t["text"])
        out[name] = {"wer": round(wer(ref, t["text"]), 4), "hesitations_found": m.hesitations}
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
