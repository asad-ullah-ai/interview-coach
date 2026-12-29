"""Interview Coach: speak or type an answer, get a STAR check and speech numbers."""
import os

import streamlit as st

import llm
from coach import report
from transcribe import transcribe

MODEL = "openai/gpt-oss-120b"
QUESTIONS = [
    "Tell me about a time you disagreed with a teammate.",
    "Tell me about a time you worked under a tight deadline.",
    "Tell me about a time you had to learn a new skill quickly.",
    "Tell me about a time you made a mistake.",
    "Tell me about a time you took initiative.",
]
ICON = {"present": "✅", "absent": "❌", "unsupported": "⚠️"}

st.set_page_config(page_title="Interview Coach", page_icon="🎙️", layout="centered")
st.title("🎙️ Interview Coach")
st.caption("Speech numbers come from plain code. An LLM only checks STAR, and every claim needs a real quote from your answer.")

try:  # Streamlit Cloud: key in Secrets. Locally: environment variable.
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:  # noqa: BLE001  (no secrets file)
    pass
has_key = bool(os.environ.get("GROQ_API_KEY"))
if not has_key:
    st.warning("No GROQ_API_KEY set: speech-to-text and the STAR check are off. Typed answers still get speech numbers.")


def llm_fn(system: str, user: str) -> str:
    return llm.complete(MODEL, system, user, temperature=0.0, max_tokens=3000)["text"]


def show(rep: dict, transcript: str, has_timing: bool):
    sm, star = rep["metrics"], rep["star"]
    st.subheader("Your STAR score")
    if has_key:
        st.metric("Score", f"{star['score']} / 100")
        if star["error"]:
            st.error(f"The STAR check failed, so no score is trusted: {star['error']}")
        for p, item in star["parts"].items():
            line = f"{ICON[item['status']]} **{p.capitalize()}**"
            if item["status"] == "present":
                line += f" — “{item['evidence']}”"
            elif item["status"] == "unsupported":
                line += " — the model claimed it but its quote is not in your answer, so it is not counted"
            st.markdown(line)
    else:
        st.info("STAR check needs a key.")
    st.subheader("Speech numbers")
    c = st.columns(4)
    c[0].metric("Words", sm.word_count)
    c[1].metric("Pace (wpm)", f"{sm.wpm:.0f}" if has_timing else "n/a", sm.pace if has_timing else None, delta_color="off")
    c[2].metric("Fillers / 100 words", sm.fillers_per_100_words)
    c[3].metric("Long pauses", len(sm.long_pauses) if has_timing else "n/a")
    st.caption(f"'I' words: {sm.i_count} · 'we' words: {sm.we_count}. Whisper often leaves out um/uh, so filler counts are a minimum.")
    if has_key:
        st.subheader("Top tips")
        for t in rep["tips"] or ["Nothing major to fix. Keep practising."]:
            st.markdown(f"- {t}")
    with st.expander("Transcript"):
        st.write(transcript)
        if has_timing and sm.long_pauses:
            st.write("Long pauses:", [f"{p['gap_s']}s after “{p['after_word']}” at {p['at_s']}s" for p in sm.long_pauses])


question = st.selectbox("Question", QUESTIONS)
tab_speak, tab_type = st.tabs(["🎤 Speak", "⌨️ Type"])

with tab_speak:
    rec = st.audio_input("Record your answer (aim for 1 to 2 minutes)")
    up = st.file_uploader("…or upload a recording", type=["wav", "mp3", "m4a", "webm", "ogg"])
    audio = rec or up
    if st.button("Analyze my speech", disabled=not (audio and has_key)):
        with st.spinner("Transcribing…"):
            try:
                tr = transcribe(audio.getvalue(), getattr(audio, "name", "answer.wav") or "answer.wav")
            except Exception as e:  # noqa: BLE001
                st.error(f"Transcription failed: {e}")
                st.stop()
        if not tr["text"]:
            st.error("No speech found in the recording.")
        else:
            with st.spinner("Checking your answer…"):
                rep = report(question, tr["text"], tr["words"], llm_fn)
            show(rep, tr["text"], has_timing=True)
    if not has_key:
        st.caption("Speaking needs GROQ_API_KEY.")

with tab_type:
    typed = st.text_area("Your answer", height=200, key="typed")
    if st.button("Analyze typed answer", disabled=not typed.strip()):
        rep = report(question, typed.strip(), None, llm_fn if has_key else (lambda s, u: "{}"))
        show(rep, typed.strip(), has_timing=False)
