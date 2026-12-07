"""
The link and image checks fetch from the API's machine, so the API must not
let them reach that machine, its local network, or its files.
"""

import pytest

from link_image_checker import BlockedAddressError, _new_session, address_problem


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:5678/webhook/cyberastryx-scan",
    "http://localhost:8000/v1/keys",
    "http://10.0.0.1/",
    "http://192.168.1.1/admin",
    "http://169.254.169.254/latest/meta-data/",
    "http://[::1]/",
    "http://[::ffff:127.0.0.1]/",
    "http://0.0.0.0/",
])
def test_local_and_private_addresses_are_refused(url):
    assert address_problem(url)


@pytest.mark.parametrize("url", ["file:///C:/Windows/win.ini", "C:/Users/someone/screenshot.png", "ftp://example.com/x"])
def test_non_http_addresses_and_file_paths_are_refused(url):
    assert address_problem(url)


def test_a_public_address_is_allowed():
    assert address_problem("http://93.184.215.14/") is None


def test_an_unresolvable_host_is_left_for_the_checker_to_score():
    assert address_problem("http://no-such-host.invalid/") is None


def test_the_guarded_session_refuses_a_hop_to_a_private_address():
    # Redirects go through the same adapter, so this is what a public page
    # redirecting to localhost runs into.
    with pytest.raises(BlockedAddressError):
        _new_session(public_only=True).get("http://127.0.0.1:9/", timeout=2)


@pytest.mark.parametrize("path,body", [
    ("/v1/check-link", {"url": "http://127.0.0.1:5678/"}),
    ("/v1/check-image", {"image_url": "http://127.0.0.1:8000/x.png"}),
    ("/v1/check-image", {"image_url": "C:/Users/someone/screenshot.png"}),
])
def test_the_api_refuses_them_with_a_400(client, path, body):
    res = client.post(path, json=body)
    assert res.status_code == 400
    assert "can be checked" in res.json()["detail"] or "cannot be checked" in res.json()["detail"]
