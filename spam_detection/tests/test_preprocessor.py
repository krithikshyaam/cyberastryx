"""Text cleaning: what the BiLSTM actually receives."""

import pytest

from src.preprocessor import clean_text, clean_texts


def test_lowercases_and_collapses_whitespace():
    assert clean_text("  FREE   Money\n\tNow  ") == "free money now"


# The next four tests pin behaviour that is arguably not what clean_text set
# out to do. They are pinned rather than "fixed" on purpose: the served model
# was trained on text cleaned exactly this way, so changing the cleaning
# without retraining would hand it input it has never seen. See the
# limitations section of docs/TECHNICAL_DESIGN.md.

def test_urls_are_removed_entirely():
    # clean_text substitutes " URL ", but the later letters-only step keeps
    # a-z only and so deletes the upper-case placeholder again.
    cleaned = clean_text("visit http://win.xyz/claim?id=1 or www.example.com today")
    assert cleaned == "visit or today"


def test_email_addresses_are_removed_entirely():
    assert clean_text("write to someone@example.com please") == "write to please"


def test_html_tags_are_removed_but_their_text_is_kept():
    assert clean_text("<div><p>Welcome</p> <b>Open</b> the app</div>") == "welcome open the app"


def test_a_url_inside_a_tag_swallows_the_text_up_to_the_next_space():
    # URLs are matched before tags are stripped, and the match runs to the
    # next whitespace: here it takes the closing tags and "Open" with it.
    assert clean_text("<p>Welcome</p><a href='https://x.example'>Open</a></div>") == "welcome a href"


def test_digits_and_punctuation_are_dropped():
    assert clean_text("Win $1,000,000 NOW!!! Call 555-0100.") == "win now call"


@pytest.mark.parametrize("value", ["", "   ", "\n\t", "12345 !!! ???", "🙏🙏"])
def test_text_with_no_letters_cleans_to_empty(value):
    assert clean_text(value) == ""


def test_non_latin_script_cleans_to_empty():
    # The model only knows a-z. Tamil, Hindi, Chinese and so on carry no signal
    # for it; this pins that limitation so a change to it is deliberate.
    assert clean_text("வணக்கம் நாளை கூட்டம்") == ""


@pytest.mark.parametrize("value", [None, 12345, 3.14])
def test_non_string_input_does_not_raise(value):
    assert isinstance(clean_text(value), str)


def test_stopword_removal_is_opt_in():
    assert clean_text("this is the offer") == "this is the offer"
    assert clean_text("this is the offer", remove_stopwords=True) == "offer"


def test_clean_texts_keeps_order_and_length():
    assert clean_texts(["A b", "", "C"]) == ["a b", "", "c"]
