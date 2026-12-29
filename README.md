# Interview Coach

Speak (or type) an interview answer. The tool tells you two things:

1. **Speech numbers**: pace, filler words, long pauses, "I" vs "we". Plain code, no AI.
2. **STAR check**: did the answer have a Situation, Task, Action and Result? An LLM reads the answer, but every claim it makes must come with a quote, and the code rejects any quote that is not really in your answer.

The score and the tips come from fixed rules in code. The LLM never writes a score or advice.

## Why it is built this way

LLM feedback tools tend to be generous: they say "great structure!" without proof. Here a part only counts if the model points at a real sentence. An LLM that flatters, or makes up a quote, gets zero credit (tested, see `tests/test_eval.py`).

```
audio -> Whisper (Groq) -> transcript + word timestamps
                               |-> metrics.py   pace, fillers, pauses, I/we      (no AI)
                               |-> star.py      LLM marks S/T/A/R + quotes -> code verifies quotes -> code scores
                               '-> coach.py     rule-based tips (max 3) from the numbers above
```

## Safeguards

- A STAR part counts only if its evidence quote is found in the answer (after ignoring case and punctuation). Otherwise it is shown as "claimed but not counted".
- Score = 25 points per verified part, computed by code.
- A broken or empty model reply gives score 0 and shows the error. It never guesses.
- Tips come from thresholds in `coach.py` and `metrics.py` (words per minute, fillers per 100 words, pause length). These are rough coaching guidelines I chose, not scientific cut-offs. Change them in one place.

## Tests

41 tests, no API key needed: `python -m pytest -q`

- Speech metrics checked against hand calculations (120 words in 60 s = 120 wpm, pause at exactly 1.0 s, filler phrases, "I" vs "we").
- Word error rate checked on small examples.
- STAR judge: perfect reply, invented quote, quote with different case or punctuation, JSON wrapped in extra text, wrong types, API failure.
- Eval script checked with a perfect fake model (must score 100%) and a flattering fake model (guardrail must reject all 240 invented quotes).
- Whisper client checked with a fake client (word timestamps requested, caching works, SDK objects accepted).
- Streamlit app run with Streamlit's test runner, including the no-key and invented-quote cases.

## Evaluation

`data/answers_labeled.csv`: 60 synthetic answers (5 questions x 12), each built from sentences I wrote. For every STAR part there are true sentences and **decoys** that sound right but are not (for example "I learned a lot from this" is not a result; "we all tried our best" is not an action). A part is labeled present only if a true sentence is in the answer.

`python eval.py` scores two ways on the same model replies: "claims only" (trust the model) and "with quote check" (what the app does). It reports part accuracy, **false credit** (credit for a part that is not there, the error that flatters you), missed credit, exact score matches, and whether the quote points at the right sentence.

### Live results

Model: `openai/gpt-oss-120b` on Groq, temperature 0. Numbers are from real runs; raw replies are in `results/`, and `python eval.py --replay results/llm_replies_run1.json` reproduces them without a key.

| Run | Answers | Part accuracy | False credit | Missed credit | Exact score | Quotes rejected |
|---|---|---|---|---|---|---|
| Run 1 | 60 | **89.2%** (214/240) | 11 of 119 absent parts | 15 of 121 present parts | 44/60 | 0 |
| Run 1, first 30 only | 30 | 85.0% | 7 | 11 | 19/30 | 0 |
| Run 2, first 30 (fresh run) | 30 | 81.7% | 12 | 10 | 15/30 | 1 |

- **Not perfectly repeatable.** On the same 30 answers the model scored 85.0% in one run and 81.7% in the next, and made different mistakes. With only 30 answers, a gap of a few points is noise. Treat the accuracy as "roughly 82 to 89%", not one number.
- **The dangerous error is false credit** (praising a part that is not there). It was 11 of 119 in run 1 (9%). Most of it (8 of 11) was on **Action**: the model accepted vague lines such as "I took the lead and motivated the others" or "I apologised and promised to be more careful" as real actions. These are the decoy sentences, and they do fool the model about one time in ten.
- **The quote check catches invented quotes, but it is also strict.** In run 2 it rejected one quote, and that part was real: the model had paraphrased the sentence slightly instead of copying it. So the guardrail cost one correct credit. I kept it strict on purpose: a missed credit is a smaller harm than a made-up one.
- When the model quoted a sentence, it was the right sentence 105 times out of 106 (run 1).
- **A bug I found and fixed.** My first runs had 10 of 60 replies empty: the model spends tokens reasoning and my 600-token limit ran out. Accuracy on the answered ones was 87%, but the overall number was 76% until I raised the limit and made empty replies retry (never cached). The numbers above are after the fix. Tests cover it (`tests/test_llm.py`).
- The prompt was not tuned on these 60 answers, so the table is a fair first measurement. If I tune the prompt on this set, the number would stop being honest; a new set would be needed.

### Whisper on one recording

I read a 118-word script (4 um/uh in it) as a WhatsApp voice note and compared it with the transcript (`results/eval_wer.txt`):

| | Word error rate | um/uh found (of 4) |
|---|---|---|
| With the filler prompt | 6.8% | 3 |
| Without it | 9.3% | 0 |

Without the prompt Whisper removed every um/uh. With it, 3 of 4 survived. This is **one speaker, one recording, read from a script, compressed WhatsApp audio**. It shows the effect exists; it does not say how accurate Whisper is for you in general.

## Limits (read these)

- **Labels are mine.** One author, written definitions, synthetic answers. Real interview answers are messier. Treat the accuracy as a test on a clean set, not a promise for real answers.
- **Whisper often drops "um" and "uh".** The app asks for them with a filler prompt, which helped on my one recording (see above), but filler counts are still a minimum. `eval_wer.py` repeats the check on your own recording.
- **Speech-to-text accuracy is measured on one recording only.** Accent, noise and microphone change the word error rate.
- Only one model (`gpt-oss-120b`) was tested.
- English only. STAR is one common interview format, not the only good one.
- The tool judges structure and delivery, not whether your story is true or impressive.

## Run it

```
pip install -r requirements.txt
export GROQ_API_KEY=...        # never commit it; on Streamlit Cloud put it in Secrets
streamlit run app.py
python eval.py --save results/llm_replies_run1.json
python eval.py --replay results/llm_replies_run1.json     # no key needed
```

## Files

| File | What it does |
|---|---|
| `metrics.py` | pace, fillers, pauses, I/we from word timestamps |
| `star.py` | STAR prompt, quote verification, score |
| `coach.py` | combines both, picks up to 3 tips by rule |
| `transcribe.py` | Groq Whisper client with word timestamps and a disk cache |
| `wer.py`, `eval_wer.py` | word error rate, and a check on your own recording |
| `make_data.py`, `data/` | builds the labeled set |
| `eval.py` | scores the STAR judge |
| `app.py` | Streamlit app |
| `tests/` | 41 tests |
