"""
The trained hostname classifier: what it reads, and how it joins the checks.
"""

import pytest

from link_image_checker import URLChecker
from phishing_url_model import SIGNAL_THRESHOLD, PhishingUrlModel, hostname


@pytest.fixture(scope="module")
def model():
    loaded = PhishingUrlModel.load()
    assert loaded is not None, "Train it first: python phishing_url_model.py --train"
    return loaded


@pytest.mark.parametrize("url,host", [
    ("https://www.Example.com/a/b?c=1", "example.com"),
    ("example.com", "example.com"),
    ("http://sub.example.co.uk:8080/x", "sub.example.co.uk"),
    ("not a url at all", ""),
])
def test_hostname(url, host):
    assert hostname(url) == host


def test_a_path_makes_no_difference(model):
    # The dataset's legitimate URLs are all bare homepages. If the path counted,
    # every real link in an email would look like phishing.
    assert model.score("https://github.com") == model.score("https://github.com/a/b/pull/3?x=1")


@pytest.mark.parametrize("url", [
    "https://accounts.google.com/signin", "https://mail.google.com", "https://github.com/a/b",
    "https://www.amazon.in/dp/B0", "https://e.udemymail.com/x", "https://updates.truecaller.com/y",
])
def test_everyday_hosts_stay_below_the_signal(model, url):
    assert model.score(url) < SIGNAL_THRESHOLD


@pytest.mark.parametrize("url", [
    "https://paypa1-secure-login.xyz/verify", "http://secure-update-account.apple.id.verify-user.top/login",
])
def test_obvious_phishing_hosts_raise_the_signal(model, url):
    assert model.score(url) >= SIGNAL_THRESHOLD


def test_the_score_joins_the_other_signals(monkeypatch):
    checker = URLChecker()
    monkeypatch.setattr(checker, "resolve_redirects", lambda u: (u, [u], {}))
    monkeypatch.setattr(checker, "fetch_and_classify", lambda u: ([], {}))
    result = checker.check("https://paypa1-secure-login.xyz/verify")
    assert "hostname_model_phishing" in {s["signal"] for s in result.signals}
    assert result.details["hostname_phishing_score"] >= SIGNAL_THRESHOLD


def test_an_untrained_model_just_adds_nothing(monkeypatch):
    checker = URLChecker()
    checker._url_model = None
    assert checker.score_hostname("https://paypa1-secure-login.xyz/", {}) == []


@pytest.mark.parametrize("url,weight", [
    ("https://bafybeih.ipfs.dweb.link/index.html", 25),
    ("https://pub-3f9a.r2.dev/login.html", 25),
    ("https://cloudflare-ipfs.com/ipfs/bafybeih/verify.html", 25),
    ("https://secure-docs.vercel.app/", 15),
])
def test_links_to_free_hosting_raise_a_signal(url, weight):
    signals, _ = URLChecker().analyze_structure(url)
    hosted = [s for s in signals if s["signal"] == "free_hosting_link"]
    assert [s["weight"] for s in hosted] == [weight]


@pytest.mark.parametrize("url", [
    "https://docs.google.com/document/d/1", "https://github.io", "https://wesm.github.io/post",
    "https://s3.amazonaws.com/bucket/x.pdf", "https://www.r2dev.com", "https://notpages.dev.example.com",
])
def test_hosts_legitimate_mail_uses_raise_no_free_hosting_signal(url):
    signals, _ = URLChecker().analyze_structure(url)
    assert "free_hosting_link" not in {s["signal"] for s in signals}


@pytest.mark.parametrize("url,domain", [
    ("https://web.app.example.com/x", "web.app.example.com"),
    ("https://www.wesm.github.io/", "wesm.github.io"),
    ("https://wwwexample.com/", "wwwexample.com"),
])
def test_only_a_leading_www_dot_is_removed(url, domain):
    # lstrip("www.") used to remove any leading w and dot: web.app became eb.app.
    _, details = URLChecker().analyze_structure(url)
    assert details["domain"] == domain
