import pytest

from metrics import analyze, analyze_text, count_fillers, pace_label


def W(word, start, end):
    return {"word": word, "start": start, "end": end}


def test_wpm_hand_calculation():
    # 120 words spoken from 0s to 60s -> exactly 120 words per minute
    words = [W("word", i * 0.5, i * 0.5 + 0.4) for i in range(120)]
    words[-1]["end"] = 60.0
    m = analyze(words)
    assert m.word_count == 120 and m.duration_s == 60.0 and m.wpm == 120.0 and m.pace == "good"


def test_pace_labels():
    assert pace_label(100, 30) == "slow"
    assert pace_label(180, 30) == "fast"
    assert pace_label(140, 30) == "good"
    assert pace_label(300, 5) == "too short to tell"


def test_long_pause_found_with_position():
    words = [W("so", 0, 0.3), W("I", 0.4, 0.5), W("decided", 2.0, 2.4), W("to", 2.5, 2.6)]
    m = analyze(words)
    assert len(m.long_pauses) == 1
    assert m.long_pauses[0] == {"after_word": "I", "at_s": 0.5, "gap_s": 1.5}
    assert m.longest_pause_s == 1.5


def test_pause_exactly_at_threshold_counts_and_just_below_does_not():
    assert len(analyze([W("a", 0, 1), W("b", 2.0, 2.5)]).long_pauses) == 1
    assert len(analyze([W("a", 0, 1), W("b", 1.99, 2.5)]).long_pauses) == 0


def test_fillers():
    tokens = "um so i uh think you know it was kind of hard".split()
    assert count_fillers(tokens) == (2, 2)  # um, uh | you know, kind of


def test_fillers_ignore_punctuation_and_case():
    m = analyze([W("Um,", 0, 0.2), W("Uh...", 0.3, 0.5), W("okay.", 0.6, 0.9)])
    assert m.hesitations == 2 and m.fillers_per_100_words == pytest.approx(66.7)


def test_i_vs_we():
    m = analyze_text("I led it and my team helped. We shipped it, our launch worked and we won.")
    assert m.i_count == 2 and m.we_count == 3


def test_empty_input_does_not_crash():
    m = analyze([])
    assert m.word_count == 0 and m.wpm == 0.0
    assert analyze_text("").word_count == 0


def test_text_only_has_no_pace():
    m = analyze_text("um this is a typed answer")
    assert m.pace == "too short to tell" and m.hesitations == 1
