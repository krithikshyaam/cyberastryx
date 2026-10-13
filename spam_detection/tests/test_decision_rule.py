"""
The pipeline's decision rule and text format.

The model's raw label is not what the Gmail automation acts on. An email is
archived only if the label is SPAM, confidence >= 0.85 and, when Gmail has put
it in a category, spam_prob >= 0.99. evaluate_classifier_api.py mirrors the
n8n "If" node; these tests pin that mirror down.
"""

import pandas as pd
import pytest

from evaluate_classifier_api import (
    CATEGORISED_MIN_SPAM_PROB,
    MIN_CONFIDENCE,
    SNIPPET_MAX,
    apply_workflow_rule,
    build_email_text,
)


def decide(label, spam_prob, category="") -> str:
    confidence = spam_prob if label == "SPAM" else 1 - spam_prob
    df = pd.DataFrame([{
        "pred_label": label, "spam_prob": spam_prob, "confidence": confidence, "gmail_category": category,
    }])
    return apply_workflow_rule(df)["pred_label_adjusted"].iloc[0]


def test_thresholds_match_the_documented_rule():
    assert MIN_CONFIDENCE == 0.85
    assert CATEGORISED_MIN_SPAM_PROB == 0.99


def test_a_ham_label_is_never_upgraded():
    assert decide("HAM", 0.10) == "HAM"
    assert decide("HAM", 0.49, "CATEGORY_PERSONAL") == "HAM"


@pytest.mark.parametrize("spam_prob", [0.50, 0.70, 0.849])
def test_low_confidence_spam_is_not_archived(spam_prob):
    assert decide("SPAM", spam_prob) == "HAM"


@pytest.mark.parametrize("spam_prob", [0.85, 0.90, 0.989])
def test_uncategorised_spam_needs_only_the_confidence_bar(spam_prob):
    assert decide("SPAM", spam_prob) == "SPAM"


@pytest.mark.parametrize("category", ["CATEGORY_PERSONAL", "CATEGORY_UPDATES", "CATEGORY_PROMOTIONS"])
@pytest.mark.parametrize("spam_prob", [0.85, 0.95, 0.989])
def test_categorised_mail_below_the_high_bar_is_kept(category, spam_prob):
    assert decide("SPAM", spam_prob, category) == "HAM"


@pytest.mark.parametrize("spam_prob", [0.99, 0.999, 1.0])
def test_categorised_mail_at_the_high_bar_is_archived(spam_prob):
    assert decide("SPAM", spam_prob, "CATEGORY_UPDATES") == "SPAM"


@pytest.mark.parametrize("empty", ["", "   ", float("nan"), None])
def test_a_missing_category_counts_as_uncategorised(empty):
    assert decide("SPAM", 0.90, empty) == "SPAM"


def test_rule_works_without_a_category_column():
    df = pd.DataFrame([{"pred_label": "SPAM", "spam_prob": 0.9, "confidence": 0.9}])
    assert apply_workflow_rule(df)["pred_label_adjusted"].iloc[0] == "SPAM"


# ── Text format ──────────────────────────────────────────────────────────────

def test_text_format_matches_the_n8n_edit_fields_node():
    row = pd.Series({"subject": "Hello", "from": "A <a@example.com>", "snippet": "Body text"})
    assert build_email_text(row) == "Subject: Hello From: A <a@example.com> Body text"


def test_double_quotes_become_apostrophes():
    row = pd.Series({"subject": 'Say "hi"', "from": '"A" <a@example.com>', "snippet": 'He said "ok"'})
    assert '"' not in build_email_text(row)
    assert "Say 'hi'" in build_email_text(row)


def test_snippet_is_truncated():
    row = pd.Series({"subject": "s", "from": "f", "snippet": "x" * (SNIPPET_MAX + 500)})
    assert build_email_text(row) == "Subject: s From: f " + "x" * SNIPPET_MAX


def test_missing_fields_become_empty_not_the_string_nan():
    row = pd.Series({"subject": float("nan"), "from": None, "snippet": float("nan")})
    assert build_email_text(row) == "Subject:  From:  "
