import pytest

from ai_sniper.domain.layer4.windows import (
    Window,
    build_windows,
    sentence_values,
    share_above_threshold,
    split_sentences,
    windows_covering,
)


def sent(text: str):
    pieces = split_sentences(text)
    assert len(pieces) == 1
    return pieces[0]


# --- splitting ---------------------------------------------------------------


def test_split_on_sentence_punctuation():
    pieces = split_sentences("First one. Second one! Third one?")
    assert [s.text for s in pieces] == ["First one.", "Second one!", "Third one?"]


def test_split_on_newlines_without_punctuation():
    pieces = split_sentences("my dog is cute\nso fluffy btw\n")
    assert [s.text for s in pieces] == ["my dog is cute", "so fluffy btw"]


def test_bullet_lines_stay_whole_even_without_punctuation():
    pieces = split_sentences("- first bullet point\n- second bullet\n* third bullet\n1. numbered item\n2) other")
    assert [s.text for s in pieces] == [
        "- first bullet point",
        "- second bullet",
        "* third bullet",
        "1. numbered item",
        "2) other",
    ]


def test_bullet_line_with_punctuation_stays_whole():
    pieces = split_sentences("- one thing. and another!\nplain. text here")
    assert [s.text for s in pieces] == ["- one thing. and another!", "plain.", "text here"]


def test_emojis_survive_splitting():
    pieces = split_sentences("so happy 🎉🎉\nNext sentence. 🚀")
    assert pieces[0].text == "so happy 🎉🎉"
    assert pieces[1].text == "Next sentence. 🚀"


def test_empty_lines_are_ignored():
    pieces = split_sentences("\n\nFirst.\n\n\nSecond.\n\n")
    assert [s.text for s in pieces] == ["First.", "Second."]


def test_ellipsis_is_a_boundary():
    pieces = split_sentences("well… maybe. ok then")
    assert [s.text for s in pieces] == ["well…", "maybe.", "ok then"]


def test_word_counts_are_reported():
    pieces = split_sentences("one two three. four five")
    assert [s.words for s in pieces] == [3, 2]


# --- windows -----------------------------------------------------------------


def build(sents):
    return [(s.words) for s in sents], sents


def test_short_text_falls_back_to_one_window():
    sents = split_sentences("Short. Also short.")
    windows = build_windows(sents, window_words=120, stride_words=60)
    assert len(windows) == 1
    assert windows[0].start == 0 and windows[0].end == 2
    assert windows[0].text == "Short. Also short."


def test_windows_end_on_sentence_boundaries():
    sents = split_sentences(
        " ".join(f"Sentence number {i} with filler words." for i in range(12))
    )
    windows = build_windows(sents, window_words=15, stride_words=5)
    assert len(windows) >= 2
    for window in windows:
        assert 0 < window.end <= len(sents)
        assert window.start < window.end
        assert window.text == " ".join(s.text for s in sents[window.start : window.end])


def test_stride_advances_the_start():
    sents = split_sentences("a b c. d e f. g h i.")
    windows = build_windows(sents, window_words=4, stride_words=2)
    assert len(windows) >= 2
    assert windows[1].start > windows[0].start


def test_single_oversized_sentence_becomes_its_own_window():
    long_sentence = " ".join(["word"] * 50) + "."
    sents = split_sentences(f"{long_sentence} tail.")
    windows = build_windows(sents, window_words=20, stride_words=10)
    assert windows[0].end - windows[0].start == 1  # the big sentence alone
    assert any(w.words == 1 for w in windows)  # 'tail.' follows eventually


def test_all_sentences_are_covered_by_some_window():
    sents = split_sentences(" ".join(f"word{i}" for i in range(30)) + ".")
    windows = build_windows(sents, window_words=8, stride_words=3)
    for index in range(len(sents)):
        assert windows_covering(_mk_doc(sents, windows), index)


def _mk_doc(sents, windows):
    from ai_sniper.domain.layer4.windows import WindowedDocument

    return WindowedDocument(sentences=sents, windows=windows)


def test_invalid_window_params_fail():
    sents = split_sentences("Hello there.")
    with pytest.raises(ValueError):
        build_windows(sents, window_words=0)
    with pytest.raises(ValueError):
        build_windows(sents, window_words=10, stride_words=0)


# --- mapping and shares ------------------------------------------------------


def test_sentence_values_average_covering_windows():
    from ai_sniper.domain.layer4.windows import WindowedDocument

    sents = split_sentences("a. b. c.")  # sentences have 1 word each
    windows = (
        Window(start=0, end=2, text="a. b.", words=2),
        Window(start=1, end=3, text="b. c.", words=2),
    )
    doc = WindowedDocument(sentences=sents, windows=windows)
    values = sentence_values(doc, [0.2, 0.8])
    assert values[0] == pytest.approx(0.2)  # only window 0 covers 'a.'
    assert values[1] == pytest.approx(0.5)  # both windows cover 'b.'
    assert values[2] == pytest.approx(0.8)  # only window 1 covers 'c.'


def test_sentence_values_require_matching_window_count():
    sents = split_sentences("a. b.")
    from ai_sniper.domain.layer4.windows import WindowedDocument

    doc = WindowedDocument(sentences=sents, windows=(Window(0, 2, "a. b.", 2),))
    with pytest.raises(ValueError):
        sentence_values(doc, [0.1, 0.2])


def test_share_is_word_weighted():
    sents = split_sentences("ten words " * 2 + ".")  # 5 words each
    long_piece = sent(" ".join(["w"] * 10) + ".")
    short_piece = sent("x y.")
    sentences = (long_piece, short_piece)
    share = share_above_threshold(sentences, [0.9, 0.4], threshold=0.5)
    assert share == pytest.approx(100.0 * 10 / 12)


def test_share_threshold_is_inclusive():
    sents = split_sentences("a b. c d.")
    assert share_above_threshold(sents, [0.5, 0.49], threshold=0.5) == pytest.approx(50.0)
