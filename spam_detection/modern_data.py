"""
modern_data.py - Build the modern training set the served model was trained on.

The old corpus (Enron, TREC) predates today's newsletters, receipts and
phishing. This module rebuilds the modern part on any machine, into
data/modern/ (git-ignored; nothing here is committed):

  python modern_data.py --download              public sources, about 400 MB
  python modern_data.py --gmail you@gmail.com   that account's own mail
  python modern_data.py --status                what is there

Then train with it:  python -m src.trainer --model baseline --modern
(Feedback retrains add it too, whenever data/modern/ has it.)

Public sources, downloaded fresh each time:
  - Nazario phishing corpus, this year and last    spam
  - untroubled.org spam trap, the last full months  spam
  - Apache public mailing lists, last full months  legitimate (people and bots)
  - Public Substack newsletter feeds                legitimate

They are fetched for local training only: the files keep their owners'
terms and are never redistributed by this project.

--gmail reads one account's mail through its Gmail connection (gmail_link.py,
read-only): inbox as legitimate, Gmail's Spam folder as spam, leaving out
anything our own labeller marked. Gmail's own sorting is the label. Run it
only for an account whose owner has agreed; the file stays on this machine.

Why the mix and the weights: on 2026-11-07 public data alone was refused by
the quality gate twice (it labelled 12 of 20 legitimate real emails), and so
was a model with public spam weighted three times (invoices and sign-in alerts
looked like phishing to it). What passed: public mail once, newsletters six
times, the person's own mail eight times and again as 200-character previews.
"""

import argparse
import email
import email.header
import email.policy
import glob
import hashlib
import html
import json
import mailbox
import os
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import date

_HERE = os.path.dirname(os.path.abspath(__file__))
MODERN_DIR = os.environ.get("CYBERASTRYX_MODERN_DIR") or os.path.join(_HERE, "data", "modern")
RAW_DIR = os.path.join(MODERN_DIR, "raw")
PUBLIC_FILE = os.path.join(MODERN_DIR, "public.parquet")

USER_AGENT = "cyberastryx-dataset-fetch"
TIMEOUT = 300
BODY_MAX = 2000              # what the pipeline sends the model
PREVIEW_CHARS = 200          # what the extension and the quality-gate set see
HAM_CAP = 8000               # per legitimate source, so mailing lists don't swamp spam
HELD_OUT_PERCENT = 25        # of each source's groups, kept out of training to measure on
VAL_SHARE = 0.15

# Copies of each training email: see the module docstring.
WEIGHTS = {"public": 1, "newsletter": 6, "gmail": 8}

APACHE_LISTS = [
    "announce@apache.org", "dev@httpd.apache.org", "users@tomcat.apache.org", "dev@kafka.apache.org",
    "user@spark.apache.org", "dev@airflow.apache.org", "user@flink.apache.org", "dev@arrow.apache.org",
    "commits@airflow.apache.org",   # GitHub notifications: the bot mail every inbox gets
]
SUBSTACK_FEEDS = [
    "aiguide", "aisupremacy", "artificialintelligencemadesimple", "astralcodexten", "bigtechnology",
    "bytebytego", "chinatalk", "constructionphysics", "creatoreconomy", "doomberg", "elezea", "every",
    "experimentalhistory", "freddiedeboer", "garbageday", "garymarcus", "highgrowthengineer", "importai",
    "kyla", "lettersfromanamerican", "matthewball", "natesilver", "netinterest", "newcomer", "noahpinion",
    "notboring", "oneusefulthing", "persuasion1", "platformer", "refactoring", "seattledataguy",
    "semianalysis", "sinocism", "slowboring", "tedgioia", "thealgorithmicbridge", "thebrowser",
    "thegeneralist", "themargins", "understandingai", "yaschamounk",
]
BOTS = re.compile(r"github|jira|gitbox|notifications|git@|jenkins|buildbot", re.I)
_TAGS = re.compile(r"<(script|style)\b.*?</\1>|<[^>]+>", re.S | re.I)


# ── Turning mail into the pipeline's text ────────────────────────────────────

def pipeline_text(subject: str, sender: str, body: str) -> str:
    """The string the n8n workflow and gmail_link.py send the model."""
    body = re.sub(r"\s+", " ", body).strip()[:BODY_MAX]
    return f"Subject: {subject} From: {sender} {body}".replace('"', "'")


def preview(text: str, chars: int = PREVIEW_CHARS) -> str:
    """The same email as a list-view preview: subject, sender and the start of the body."""
    head, _, rest = text.partition(" From: ")
    sender, sep, body = rest.partition("> ")
    if not sep:
        return text[:len(head) + chars]
    return f"{head} From: {sender}> {body[:chars]}"


def _decoded(value) -> str:
    try:
        return str(email.header.make_header(email.header.decode_header(str(value or ""))))
    except Exception:
        return str(value or "")


def _body(msg) -> str:
    plain = markup = None
    for part in msg.walk():
        if part.get_content_maintype() != "text" or part.get_filename():
            continue
        payload = part.get_payload(decode=True) or b""
        try:
            text = payload.decode(part.get_content_charset() or "utf-8", "replace")
        except LookupError:
            text = payload.decode("utf-8", "replace")
        if part.get_content_subtype() == "plain" and plain is None:
            plain = text
        elif part.get_content_subtype() == "html" and markup is None:
            markup = html.unescape(_TAGS.sub(" ", text))
    return plain or markup or ""


def parse_message(raw: bytes):
    """(subject, sender, body) of one RFC 822 message, or None if unreadable."""
    try:
        msg = email.message_from_bytes(raw, policy=email.policy.compat32)
        return _decoded(msg.get("Subject")), _decoded(msg.get("From")), _body(msg)
    except Exception:
        return None


def _readable(text: str) -> bool:
    # Enough English-like words for the tokenizer to use; other mail is left out.
    return len(re.findall(r"[a-z]{2,}", text.lower())) >= 8


def _campaign(subject: str) -> str:
    """Spam sent in bulk shares a subject; group on it so one campaign sits on one side."""
    return re.sub(r"[^a-z]+", " ", subject.lower()).strip() or "(none)"


# ── Downloading the public sources ───────────────────────────────────────────

def _fetch(url: str, path: str) -> bool:
    """Download to path unless it is already there. False if the source had nothing."""
    import requests

    if os.path.exists(path) and os.path.getsize(path) > 0:
        return True
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"  {url}", flush=True)
    try:
        with requests.get(url, stream=True, timeout=TIMEOUT, headers={"User-Agent": USER_AGENT}) as res:
            if res.status_code == 404:
                return False
            res.raise_for_status()
            tmp = path + ".part"
            with open(tmp, "wb") as f:
                for chunk in res.iter_content(1 << 20):
                    f.write(chunk)
        if os.path.getsize(tmp) == 0:
            os.remove(tmp)
            return False
        os.replace(tmp, path)
        return True
    except requests.RequestException as e:
        print(f"    skipped: {e}", flush=True)
        return False


def recent_months(count: int, today: date = None) -> list:
    """The last count full months, newest first, as YYYY-MM."""
    today = today or date.today()
    year, month = today.year, today.month
    out = []
    for _ in range(count):
        month -= 1
        if month == 0:
            year, month = year - 1, 12
        out.append(f"{year:04d}-{month:02d}")
    return out


def _extract_7z(archive: str, into: str) -> bool:
    os.makedirs(into, exist_ok=True)
    try:
        import py7zr
        with py7zr.SevenZipFile(archive) as z:
            z.extractall(into)
        return True
    except ImportError:
        pass
    # bsdtar reads 7z; GNU tar (Linux, Git for Windows) does not. Windows 10+
    # ships bsdtar as System32	ar.exe, macOS as tar.
    system_tar = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "tar.exe")
    for tar in (shutil.which("bsdtar"), system_tar if os.path.exists(system_tar) else None, shutil.which("tar")):
        if tar and subprocess.run([tar, "-xf", archive, "-C", into], capture_output=True).returncode == 0                 and _has_files(into):
            return True
    shutil.rmtree(into, ignore_errors=True)
    print(f"    cannot open {os.path.basename(archive)}: pip install py7zr", flush=True)
    return False


def _has_files(folder: str) -> bool:
    return any(files for _, _, files in os.walk(folder))


def download(months: int = 2) -> dict:
    """Fetch every public source into data/modern/raw/. Returns what was fetched."""
    got = {"nazario": [], "untroubled": [], "apache": [], "substack": []}
    year = date.today().year
    print("Nazario phishing corpus", flush=True)
    for y in (year - 1, year):
        path = os.path.join(RAW_DIR, "nazario", f"phishing-{y}")
        if _fetch(f"https://monkey.org/~jose/phishing/phishing-{y}", path):
            got["nazario"].append(path)
    print("untroubled.org spam trap", flush=True)
    for m in recent_months(months):
        archive = os.path.join(RAW_DIR, "untroubled", f"{m}.7z")
        target = os.path.join(RAW_DIR, "untroubled", m)
        if _fetch(f"http://untroubled.org/spam/{m}.7z", archive) and (_has_files(target) or _extract_7z(archive, target)):
            got["untroubled"].append(target)
    print("Apache mailing lists", flush=True)
    for name in APACHE_LISTS:
        local, domain = name.split("@")
        for m in recent_months(1 if local == "commits" else months):   # commits@ is ~150 MB a month
            path = os.path.join(RAW_DIR, "apache", f"{name}-{m}.mbox")
            if _fetch(f"https://lists.apache.org/api/mbox.lua?list={local}&domain={domain}&date={m}", path):
                got["apache"].append(path)
    print("Substack newsletters", flush=True)
    for feed in SUBSTACK_FEEDS:
        path = os.path.join(RAW_DIR, "substack", f"{feed}.xml")
        if _fetch(f"https://{feed}.substack.com/feed", path):
            got["substack"].append(path)
    return got


# ── Building the table ───────────────────────────────────────────────────────

def _mbox_messages(path: str):
    for msg in mailbox.mbox(path, create=False):
        try:
            yield msg.as_bytes()
        except Exception:
            continue


def _rows_from_mail(raw_messages, label: int, kind: str, source: str) -> list:
    rows = []
    for raw in raw_messages:
        parsed = parse_message(raw)
        if not parsed or not parsed[2].strip():
            continue
        subject, sender, body = parsed
        text = pipeline_text(subject, sender, body)
        if _readable(text):
            rows.append({"text": text, "label": label, "kind": kind, "source": source,
                         "group": _campaign(subject), "category": ""})
    return rows


def newsletter_rows(path: str) -> list:
    """A Substack RSS feed as newsletter emails."""
    ns = {"content": "http://purl.org/rss/1.0/modules/content/", "dc": "http://purl.org/dc/elements/1.1/"}
    feed = os.path.splitext(os.path.basename(path))[0]
    try:
        channel = ET.parse(path).getroot().find("channel")
    except ET.ParseError:
        return []
    if channel is None:
        return []
    publication = channel.findtext("title") or feed
    rows = []
    for item in channel.findall("item"):
        body = item.findtext("content:encoded", namespaces=ns) or item.findtext("description") or ""
        body = html.unescape(_TAGS.sub(" ", body))
        if len(body.strip()) < 200:
            continue
        author = item.findtext("dc:creator", namespaces=ns) or publication
        sender = f"{author} from {publication} <{feed}@substack.com>"
        rows.append({"text": pipeline_text(item.findtext("title") or "", sender, body), "label": 0,
                     "kind": "newsletter", "source": "substack", "group": feed, "category": ""})
    return rows


def build_public() -> int:
    """Turn data/modern/raw/ into public.parquet. Returns the number of emails."""
    import pandas as pd

    rows = []
    for path in sorted(glob.glob(os.path.join(RAW_DIR, "nazario", "phishing-*"))):
        rows += _rows_from_mail(_mbox_messages(path), 1, "public", "nazario")
    files = [p for p in glob.glob(os.path.join(RAW_DIR, "untroubled", "**", "*"), recursive=True)
             if os.path.isfile(p) and not p.endswith(".7z")]
    rows += _rows_from_mail((open(p, "rb").read() for p in files), 1, "public", "untroubled")
    apache = []
    for path in sorted(glob.glob(os.path.join(RAW_DIR, "apache", "*.mbox"))):
        apache += _rows_from_mail(_mbox_messages(path), 0, "public", "apache")
    for row in apache:
        sender = row["text"].partition(" From: ")[2]
        row["source"] = "apache_notifications" if BOTS.search(sender[:120]) else "apache_people"
    rows += apache
    for path in sorted(glob.glob(os.path.join(RAW_DIR, "substack", "*.xml"))):
        rows += newsletter_rows(path)
    if not rows:
        raise SystemExit("Nothing to build: run with --download first.")

    df = pd.DataFrame(rows).drop_duplicates("text")
    capped = [g.sample(min(len(g), HAM_CAP), random_state=42) if g["label"].iloc[0] == 0 else g
              for _, g in df.groupby("source")]
    df = pd.concat(capped, ignore_index=True)
    os.makedirs(MODERN_DIR, exist_ok=True)
    df.to_parquet(PUBLIC_FILE)
    return len(df)


# ── One account's own Gmail ──────────────────────────────────────────────────

def gmail_file(address: str) -> str:
    """The file an account's mail is saved to. Named by a hash, not the address."""
    return os.path.join(MODERN_DIR, f"gmail_{hashlib.sha256(address.lower().encode()).hexdigest()[:12]}.parquet")


def import_gmail(account_email: str, inbox_max: int = 1500, spam_max: int = 500) -> dict:
    """Read a connected account's Gmail (read-only) into data/modern/."""
    from concurrent.futures import ThreadPoolExecutor

    import pandas as pd
    import accounts
    import gmail_link

    user = accounts.find_user(account_email)
    link = gmail_link._link(user["id"])
    if link is None:
        raise SystemExit(f"{account_email} has no Gmail connected on this machine. Connect it on the site first.")
    own_label = link["label_id"]

    def ids(labels, limit, spam_trash):
        found, page = [], None
        while len(found) < limit:
            params = {"labelIds": labels, "maxResults": min(500, limit - len(found)), "includeSpamTrash": spam_trash}
            if page:
                params["pageToken"] = page
            body = gmail_link._api(user["id"], "GET", "/messages", params=params)
            found += [m["id"] for m in body.get("messages", [])]
            page = body.get("nextPageToken")
            if not page:
                return found
        return found

    def fetch(mid):
        for attempt in range(8):
            try:
                msg = gmail_link._api(user["id"], "GET", f"/messages/{mid}", params={"format": "full"})
                break
            except gmail_link.GoogleError as e:
                if e.status not in (403, 429) or attempt == 7:
                    raise
                time.sleep(2 ** attempt)        # Gmail's per-minute quota
        row = gmail_link.parse(msg)
        row["own_label"] = own_label in (msg.get("labelIds") or [])
        return row

    rows, counts = [], {}
    for folder, labels, limit, label in (("inbox", ["INBOX"], inbox_max, 0), ("spam", ["SPAM"], spam_max, 1)):
        wanted = ids(labels, limit, folder == "spam")
        with ThreadPoolExecutor(3) as pool:
            got = list(pool.map(fetch, wanted))
        kept = [r for r in got if not r["own_label"]]     # never train on our own guesses
        counts[folder] = len(kept)
        for r in kept:
            domain = re.search(r"@([\w.-]+)", r["from"])
            rows.append({"text": r["text"], "label": label, "kind": "gmail", "source": "gmail",
                         "group": domain.group(1).lower() if domain else r["from"], "category": r["category"]})
        print(f"  {folder}: {len(got)} read, {len(got) - len(kept)} left out (labelled by Cyberastryx)", flush=True)
    df = pd.DataFrame(rows).drop_duplicates("text")
    os.makedirs(MODERN_DIR, exist_ok=True)
    df.to_parquet(gmail_file(link["address"]))
    return counts


# ── Using it in training ─────────────────────────────────────────────────────

def available() -> list:
    """The modern data files present on this machine."""
    files = [PUBLIC_FILE] if os.path.exists(PUBLIC_FILE) else []
    return files + sorted(glob.glob(os.path.join(MODERN_DIR, "gmail_*.parquet")))


def held_out(group: str) -> bool:
    """Whether a group is kept out of training. Stable across machines and runs."""
    return int(hashlib.md5(group.encode("utf-8")).hexdigest(), 16) % 100 < HELD_OUT_PERCENT


def load():
    """All modern rows, the quality gate's own test emails removed, or None if there are none."""
    import pandas as pd
    from src.quality_gate import holdout_prefixes

    files = available()
    if not files:
        return None
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df[~df["text"].str.startswith(holdout_prefixes())].reset_index(drop=True)


def extend(splits, df=None):
    """
    (train, val, test) with the modern training rows added at their weights.
    Returns (splits, held-out rows); unchanged, with None, if there is no
    modern data on this machine.
    """
    import pandas as pd
    from sklearn.model_selection import train_test_split

    df = load() if df is None else df
    if df is None or df.empty:
        return splits, None
    train, val, test = splits
    out = df["group"].map(held_out)
    rest = df[~out]
    tr, va = train_test_split(rest, test_size=VAL_SHARE, random_state=42)

    copies = []
    for kind, weight in WEIGHTS.items():
        part = tr[tr["kind"] == kind][["text", "label"]]
        if kind == "gmail" and len(part):
            # The extension and the quality-gate set see previews; teach those too.
            part = pd.concat([part, part.assign(text=part["text"].map(preview))], ignore_index=True)
        copies += [part] * weight
    train = pd.concat([train] + copies, ignore_index=True).sample(frac=1, random_state=42)
    val = pd.concat([val, va[["text", "label"]]], ignore_index=True)
    return (train, val, test), df[out].reset_index(drop=True)


def evaluate(probabilities, held: "pd.DataFrame") -> dict:
    """
    What the decision rule does to held-out modern mail: share of each
    source's legitimate mail labelled, and of its spam caught.
    probabilities(texts) returns spam probabilities.
    """
    import numpy as np

    out = {}
    for source, g in held.groupby("source"):
        p = np.asarray(probabilities(g["text"].tolist()), dtype=float)
        acted = (p >= 0.85) & ((g["category"] == "").to_numpy() | (p >= 0.99))
        spam = g["label"].to_numpy() == 1
        if (~spam).any():
            out[f"{source}: legitimate labelled as spam"] = f"{acted[~spam].mean():.1%} of {(~spam).sum()}"
        if spam.any():
            out[f"{source}: spam caught"] = f"{acted[spam].mean():.1%} of {spam.sum()}"
    return out


def status() -> dict:
    import pandas as pd

    out = {}
    for f in available():
        df = pd.read_parquet(f)
        out[os.path.basename(f)] = {s: {"legitimate": int((g.label == 0).sum()), "spam": int(g.label.sum())}
                                    for s, g in df.groupby("source")}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the modern training data in data/modern/")
    parser.add_argument("--download", action="store_true", help="Fetch the public sources and build public.parquet")
    parser.add_argument("--months", type=int, default=2, help="Full months of spam-trap and mailing-list mail (default 2)")
    parser.add_argument("--gmail", metavar="ACCOUNT_EMAIL",
                        help="Add this website account's own Gmail (it must be connected on this machine)")
    parser.add_argument("--status", action="store_true", help="Show what modern data is on this machine")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    if args.download:
        download(args.months)
        print(f"public.parquet: {build_public():,} emails -> {PUBLIC_FILE}")
    if args.gmail:
        print(f"Reading {args.gmail}'s Gmail (read-only)...")
        print(f"Saved: {import_gmail(args.gmail)}")
    if args.status or not (args.download or args.gmail):
        report = status()
        print(json.dumps(report, indent=2) if report else
              "No modern data yet. Run: python modern_data.py --download")
