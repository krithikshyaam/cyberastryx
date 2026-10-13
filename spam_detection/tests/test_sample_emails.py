"""
The model and the pipeline rule against sample_data/sample_emails.csv.

Three kinds of row:

  spam   must be caught: labelled SPAM by the model and archived by the rule
  legit  must never be archived by the rule
  edge   must be handled without error; no verdict is asserted, because what
         the model says about an empty or symbols-only email is not meaningful

The model's raw label on legitimate mail is checked separately and is expected
to fail. That is the system's main known limitation, and the reason the
pipeline rule exists.
"""

import pandas as pd
import pytest

from conftest import sample_ids
from evaluate_classifier_api import apply_workflow_rule, build_email_text


@pytest.fixture(scope="module")
def scored(client, samples) -> pd.DataFrame:
    """Every sample classified through the API, with the pipeline decision added."""
    rows = []
    for _, row in samples.iterrows():
        response = client.post("/v1/classify", json={"text": build_email_text(row)})
        assert response.status_code == 200, f"{row['id']}: {response.text}"
        result = response.json()
        rows.append({**row.to_dict(), "pred_label": result["label"], "spam_prob": result["spam_prob"], "confidence": result["confidence"]})
    return apply_workflow_rule(pd.DataFrame(rows)).set_index("id")


# ── The sample file itself ───────────────────────────────────────────────────

def test_sample_file_has_the_columns_the_evaluator_needs(samples):
    assert {"subject", "from", "snippet", "gmail_category", "true_label"} <= set(samples.columns)


def test_sample_file_covers_all_three_kinds(samples):
    counts = samples["kind"].value_counts().to_dict()
    assert set(counts) == {"spam", "legit", "edge"}
    assert all(n >= 8 for n in counts.values()), counts


def test_sample_ids_are_unique_and_labels_are_binary(samples):
    assert samples["id"].is_unique
    assert set(samples["true_label"].astype(int)) <= {0, 1}
    assert (samples[samples["kind"] == "spam"]["true_label"].astype(int) == 1).all()
    assert (samples[samples["kind"] != "spam"]["true_label"].astype(int) == 0).all()


def test_sample_file_contains_only_reserved_or_invented_addresses(samples):
    # Safe to publish: every sender is on a reserved example domain or an
    # invented one on a TLD chosen to look like spam.
    allowed = (".example", "example.com", "example.org", "example.net", ".xyz", ".top", ".click", ".tk", ".win", ".loan", ".date")
    for sender in samples["from"]:
        if sender:
            domain = sender.split("@")[-1].rstrip(">")
            assert domain.endswith(allowed), sender


# ── Spam ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("sample_id", sample_ids("spam"))
def test_spam_is_labelled_spam_by_the_model(scored, sample_id):
    row = scored.loc[sample_id]
    assert row["pred_label"] == "SPAM", f"{row['note']}: spam_prob={row['spam_prob']}"


@pytest.mark.parametrize("sample_id", sample_ids("spam"))
def test_spam_is_archived_by_the_pipeline(scored, sample_id):
    row = scored.loc[sample_id]
    assert row["pred_label_adjusted"] == "SPAM", f"{row['note']}: spam_prob={row['spam_prob']}"


# ── Legitimate mail ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("sample_id", sample_ids("legit"))
def test_legitimate_mail_is_not_archived_by_the_pipeline(scored, sample_id):
    row = scored.loc[sample_id]
    assert row["pred_label_adjusted"] == "HAM", f"{row['note']}: spam_prob={row['spam_prob']}"


@pytest.mark.xfail(strict=False, reason=(
    "Known limitation: trained on Enron/TREC-era mail, the model's raw label flags much modern "
    "legitimate email as spam. The pipeline rule above is what protects the inbox."
))
def test_raw_label_is_correct_on_all_legitimate_mail(scored):
    legit = scored[scored["kind"] == "legit"]
    wrong = legit[legit["pred_label"] == "SPAM"]
    assert wrong.empty, f"{len(wrong)} of {len(legit)} flagged: {list(wrong.index)}"


# ── Edge cases ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("sample_id", sample_ids("edge"))
def test_edge_case_gets_a_well_formed_result(scored, sample_id):
    row = scored.loc[sample_id]
    assert row["pred_label"] in ("SPAM", "HAM")
    assert 0.0 <= row["spam_prob"] <= 1.0
    assert row["pred_label_adjusted"] in ("SPAM", "HAM")


def test_legitimate_mail_using_spam_vocabulary_is_not_archived(scored):
    row = scored.loc["E03"]   # "FREE LUNCH FRIDAY!!!" from the office admin
    assert row["pred_label_adjusted"] == "HAM", f"spam_prob={row['spam_prob']}"


def test_fields_with_quotes_commas_and_newlines_survive_the_csv(samples):
    row = samples.set_index("id").loc["E07"]
    assert row["subject"] == 'Quote "test", with commas'
    assert "\n" in row["snippet"]
    assert '"' not in build_email_text(row)


# ── Overall ──────────────────────────────────────────────────────────────────

def test_pipeline_makes_no_mistakes_on_spam_and_legitimate_samples(scored):
    judged = scored[scored["kind"].isin(["spam", "legit"])]
    predicted = (judged["pred_label_adjusted"] == "SPAM").astype(int)
    wrong = judged[predicted != judged["true_label"].astype(int)]
    assert wrong.empty, f"wrong on: {list(wrong.index)}"
