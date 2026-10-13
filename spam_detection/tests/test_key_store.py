"""API keys: creation, revocation, usage counting, and where they are stored."""

import json
import os

import key_store


def test_files_live_in_the_test_state_directory(state_dir):
    assert os.path.dirname(key_store.API_KEYS_FILE) == state_dir
    assert os.path.dirname(key_store.USAGE_FILE) == state_dir


def test_empty_store_reads_as_no_keys():
    assert key_store.load_api_keys() == {}
    assert key_store.load_usage() == {}


def test_generated_key_is_stored_and_active():
    key = key_store.generate_api_key("alpha")
    assert key.startswith("sk-spam-") and len(key) == len("sk-spam-") + 32
    record = key_store.load_api_keys()[key]
    assert record["name"] == "alpha"
    assert key_store.is_active(record)


def test_keys_are_unique():
    assert len({key_store.generate_api_key("k") for _ in range(20)}) == 20


def test_revoking_removes_only_that_key():
    keep = key_store.generate_api_key("keep")
    drop = key_store.generate_api_key("drop")
    assert key_store.revoke_api_key(drop) == "drop"
    assert list(key_store.load_api_keys()) == [keep]


def test_revoking_an_unknown_key_reports_none():
    assert key_store.revoke_api_key("sk-spam-does-not-exist") is None


def test_a_record_without_the_active_field_counts_as_active():
    assert key_store.is_active({"name": "legacy"})
    assert not key_store.is_active({"name": "off", "active": False})


def test_requests_are_counted_outside_the_key_file():
    key = key_store.generate_api_key("counted")
    before = open(key_store.API_KEYS_FILE, encoding="utf-8").read()
    for _ in range(3):
        key_store.record_request(key)
    assert key_store.request_count(key, key_store.load_api_keys()[key]) == 3
    # Counting must not rewrite the key store: that rewrite is what used to
    # let the server overwrite a key generate_key.py had just created.
    assert open(key_store.API_KEYS_FILE, encoding="utf-8").read() == before


def test_usage_file_holds_no_key_material():
    key = key_store.generate_api_key("secret")
    key_store.record_request(key)
    usage = open(key_store.USAGE_FILE, encoding="utf-8").read()
    assert key not in usage and key[len("sk-spam-"):] not in usage


def test_legacy_request_count_in_the_record_is_added():
    key = key_store.generate_api_key("legacy")
    keys = key_store.load_api_keys()
    keys[key]["requests"] = 10
    key_store.save_api_keys(keys)
    key_store.record_request(key)
    assert key_store.request_count(key, key_store.load_api_keys()[key]) == 11


def test_saving_leaves_valid_json_and_no_temp_file():
    key_store.generate_api_key("a")
    key_store.generate_api_key("b")
    with open(key_store.API_KEYS_FILE, encoding="utf-8") as f:
        assert len(json.load(f)) == 2
    assert not os.path.exists(key_store.API_KEYS_FILE + ".tmp")


def test_a_corrupt_usage_file_is_treated_as_empty():
    with open(key_store.USAGE_FILE, "w", encoding="utf-8") as f:
        f.write("{not json")
    assert key_store.load_usage() == {}
