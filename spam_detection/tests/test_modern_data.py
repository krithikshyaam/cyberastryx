"""
The modern training data: building it, and adding it to training the way the
served model was trained. No network: small mailboxes and feeds written here.
"""

import os
from datetime import date

import numpy as np
import pandas as pd
import pytest

import modern_data
from modern_data import extend, held_out, pipeline_text, preview


def mbox(path, messages):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        for subject, sender, body in messages:
            f.write(f"From x@y Mon Jan  1 00:00:00 2026\nSubject: {subject}\nFrom: {sender}\n"
                    f"Content-Type: text/plain\n\n{body}\n\n".encode())


WORDS = "please review the attached quarterly report before the meeting on thursday afternoon"


@pytest.fixture
def modern_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(modern_data, "MODERN_DIR", str(tmp_path))
    monkeypatch.setattr(modern_data, "RAW_DIR", str(tmp_path / "raw"))
    monkeypatch.setattr(modern_data, "PUBLIC_FILE", str(tmp_path / "public.parquet"))
    return tmp_path


def test_the_text_matches_what_the_pipeline_sends():
    assert pipeline_text('Say "hi"', '"Shop" <s@x.com>', "a   b\n c") == "Subject: Say 'hi' From: 'Shop' <s@x.com> a b c"
    assert len(pipeline_text("s", "f", "w " * 5000)) <= len("Subject: s From: f ") + modern_data.BODY_MAX


def test_a_preview_keeps_subject_and_sender_and_cuts_the_body():
    text = pipeline_text("Invoice", "Figma <billing@figma.com>", "x" * 1000)
    assert preview(text) == "Subject: Invoice From: Figma <billing@figma.com> " + "x" * 200


def test_the_last_full_months():
    assert modern_data.recent_months(3, date(2026, 2, 10)) == ["2026-01", "2025-12", "2025-11"]


def test_public_sources_become_labelled_rows(modern_dir):
    raw = modern_dir / "raw"
    mbox(str(raw / "nazario" / "phishing-2026"), [("Verify your account", "Security <a@evil.top>", WORDS + " verify now")])
    mbox(str(raw / "apache" / "dev@kafka.apache.org-2026-10.mbox"), [
        ("Release vote", "Jun Rao <jun@apache.org>", WORDS),
        ("[PR] Fix flaky test", "GitHub <notifications@github.com>", WORDS + " merged"),
    ])
    (raw / "untroubled" / "2026-10").mkdir(parents=True)
    (raw / "untroubled" / "2026-10" / "1").write_bytes(f"Subject: Cheap pills\nFrom: a@b.ru\n\n{WORDS} buy".encode())
    (raw / "substack").mkdir()
    (raw / "substack" / "noahpinion.xml").write_text(
        '<rss xmlns:content="http://purl.org/rss/1.0/modules/content/"><channel><title>Noahpinion</title>'
        f'<item><title>The economy</title><content:encoded>&lt;p&gt;{WORDS * 3}&lt;/p&gt;</content:encoded></item>'
        '</channel></rss>', encoding="utf-8")

    assert modern_data.build_public() == 5
    df = pd.read_parquet(modern_dir / "public.parquet").set_index("source")
    assert df.loc["nazario", "label"] == 1 and df.loc["untroubled", "label"] == 1
    assert df.loc["apache_people", "label"] == 0 and df.loc["apache_notifications", "label"] == 0
    assert df.loc["substack", "kind"] == "newsletter" and df.loc["substack", "group"] == "noahpinion"
    assert df.loc["substack", "text"].startswith("Subject: The economy From: Noahpinion from Noahpinion <noahpinion@substack.com>")


def test_mail_the_tokenizer_cannot_read_is_left_out(modern_dir):
    mbox(str(modern_dir / "raw" / "nazario" / "phishing-2026"), [("您好", "x@y.cn", "您的账户已被暂停 请立即验证")])
    with pytest.raises(SystemExit):
        modern_data.build_public()


def rows(kind, n, group=lambda i: f"g{i}", label=0, category=""):
    # Bodies longer than a preview, so an email and its preview differ.
    return pd.DataFrame({"text": [f"Subject: {kind} {i} From: A <a@b.c> body {i} " + "w" * 300 for i in range(n)],
                         "label": label, "kind": kind, "source": kind, "group": [group(i) for i in range(n)],
                         "category": category})


def base():
    df = pd.DataFrame({"text": ["old corpus email"] * 10, "label": [0, 1] * 5})
    return df, df.iloc[:2], df.iloc[:2]


def test_without_modern_data_training_is_unchanged(modern_dir):
    splits = base()
    assert extend(splits) == (splits, None)


def test_a_group_is_never_on_both_sides():
    df = rows("public", 400, group=lambda i: f"campaign {i % 40}")
    (train, val, _), held = extend(base(), df)
    trained = set(df[df["text"].isin(train["text"]) | df["text"].isin(val["text"])]["group"])
    assert trained and set(held["group"]) and not trained & set(held["group"])


def test_held_out_groups_are_the_same_on_every_machine():
    assert [held_out(f"g{i}") for i in range(50)] == [held_out(f"g{i}") for i in range(50)]
    share = np.mean([held_out(f"group {i}") for i in range(2000)])
    assert abs(share - modern_data.HELD_OUT_PERCENT / 100) < 0.04


def test_each_kind_is_copied_by_its_weight_and_own_mail_also_as_previews():
    df = pd.concat([rows("public", 200), rows("newsletter", 200), rows("gmail", 200)], ignore_index=True)
    (train, _, _), held = extend(base(), df)
    rest = df[~df["text"].isin(held["text"])]
    for kind in ("public", "newsletter", "gmail"):
        one = next(t for t in rest[rest["kind"] == kind]["text"] if (train["text"] == t).any())
        assert (train["text"] == one).sum() == modern_data.WEIGHTS[kind]
    gmail_text = next(t for t in rest[rest["kind"] == "gmail"]["text"] if (train["text"] == t).any())
    assert (train["text"] == preview(gmail_text)).sum() == modern_data.WEIGHTS["gmail"]


def test_the_quality_gates_test_emails_are_never_added(modern_dir, monkeypatch):
    import src.quality_gate as quality_gate

    df = rows("gmail", 20)
    df.to_parquet(modern_dir / "gmail_abc.parquet")
    monkeypatch.setattr(quality_gate, "holdout_prefixes", lambda: (df["text"][0],))
    assert df["text"][0] not in set(modern_data.load()["text"])


def test_held_out_mail_is_judged_by_the_pipelines_rule():
    held = pd.concat([rows("gmail", 2, category="CATEGORY_UPDATES"), rows("gmail", 2, label=1)], ignore_index=True)
    held["text"] = [f"email {i}" for i in range(4)]
    scores = {t: p for t, p in zip(held["text"], [0.95, 0.995, 0.95, 0.5])}
    report = modern_data.evaluate(lambda texts: [scores[t] for t in texts], held)
    assert report == {"gmail: legitimate labelled as spam": "50.0% of 2", "gmail: spam caught": "50.0% of 2"}


def test_own_gmail_is_saved_under_a_name_that_hides_the_address(modern_dir):
    path = modern_data.gmail_file("Anya@Gmail.com")
    assert "anya" not in path.lower() and path == modern_data.gmail_file("anya@gmail.com")


def test_importing_gmail_leaves_out_what_our_labeller_marked(modern_dir, monkeypatch):
    import accounts
    import gmail_link

    user = accounts.create_user("anya@example.com", "Anya", "a-long-password")
    monkeypatch.setattr(gmail_link, "_link", lambda uid: {"label_id": "Label_9", "address": "anya@gmail.com"})
    mail = {
        "INBOX": [("m1", ["INBOX", "CATEGORY_UPDATES"]), ("m2", ["INBOX", "Label_9"])],
        "SPAM": [("s1", ["SPAM"])],
    }

    def api(uid, method, path, params=None, **_):
        assert uid == user["id"]
        if path == "/messages":
            return {"messages": [{"id": i} for i, _ in mail[params["labelIds"][0]]]}
        mid = path.split("/")[2]
        labels = dict(sum(mail.values(), []))[mid]
        return {"id": mid, "labelIds": labels, "snippet": WORDS, "payload": {"headers": [
            {"name": "Subject", "value": f"subject {mid}"}, {"name": "From", "value": "Shop <s@shop.in>"}]}}

    monkeypatch.setattr(gmail_link, "_api", api)
    assert modern_data.import_gmail("anya@example.com") == {"inbox": 1, "spam": 1}
    saved = pd.read_parquet(modern_data.gmail_file("anya@gmail.com")).set_index("label")
    assert "subject m1" in saved.loc[0, "text"] and "subject s1" in saved.loc[1, "text"]
    assert saved.loc[0, "category"] == "CATEGORY_UPDATES" and saved.loc[0, "group"] == "shop.in"
