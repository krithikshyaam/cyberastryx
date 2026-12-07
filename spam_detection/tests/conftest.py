"""
Shared test setup.

The suite runs the real API in-process against the trained model in
outputs/models, and reads the synthetic emails in sample_data/.

Nothing here may touch real runtime state. CYBERASTRYX_STATE_DIR is pointed at
a temporary directory before any project module is imported, so API keys,
usage counts, the feedback store and the prediction log all land there.
"""

import os
import shutil
import sys
import tempfile

_STATE_DIR = tempfile.mkdtemp(prefix="cyberastryx-tests-")
os.environ["CYBERASTRYX_STATE_DIR"] = _STATE_DIR
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
# No background Gmail labelling: tests run passes themselves (test_gmail.py).
os.environ["CYBERASTRYX_GMAIL_POLL_SEC"] = "0"
# Modern training data (modern_data.py) on this machine must not reach the tests.
os.environ["CYBERASTRYX_MODERN_DIR"] = os.path.join(_STATE_DIR, "modern")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)

# TensorFlow before pandas: on some Windows installs, loading pandas first
# makes TensorFlow's native DLL fail to initialise and every test errors out.
import tensorflow  # noqa: F401

import pandas as pd
import pytest

import key_store

SAMPLE_CSV = os.path.join(PROJECT_DIR, "sample_data", "sample_emails.csv")

# If this fails, something imported key_store before the variable was set and
# the tests would be writing into the real key store. Stop before any harm.
assert os.path.dirname(key_store.API_KEYS_FILE) == os.path.abspath(_STATE_DIR), key_store.API_KEYS_FILE


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_STATE_DIR, ignore_errors=True)


@pytest.fixture(scope="session")
def state_dir() -> str:
    return os.path.abspath(_STATE_DIR)


@pytest.fixture(scope="session")
def api_server():
    import api_server as module
    return module


@pytest.fixture(scope="session")
def client(api_server):
    """The API with its model loaded, as a client would reach it."""
    from fastapi.testclient import TestClient

    with TestClient(api_server.app) as test_client:
        assert api_server.predictor is not None, (
            "The model did not load. Train one first: python -m src.trainer --model baseline"
        )
        yield test_client


@pytest.fixture(autouse=True)
def no_api_keys():
    """
    Every test starts with an empty key store and no website accounts, i.e.
    the API open in dev mode.
    """
    import accounts
    import event_log

    for path in (key_store.API_KEYS_FILE, key_store.USAGE_FILE, accounts.USERS_DB, event_log.EVENTS_FILE):
        if os.path.exists(path):
            os.remove(path)
    key_store._usage = None
    accounts._failures.clear()
    accounts._attempts.clear()
    yield


@pytest.fixture
def api_key() -> str:
    """A valid key. Creating it turns authentication on for the test."""
    return key_store.generate_api_key("tests")


@pytest.fixture
def auth(api_key) -> dict:
    return {"Authorization": f"Bearer {api_key}"}


@pytest.fixture(scope="session")
def samples() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_CSV, keep_default_na=False)


def sample_ids(kind: str) -> list:
    """Row ids of one kind, for parametrising a test per sample email."""
    df = pd.read_csv(SAMPLE_CSV, keep_default_na=False)
    return df[df["kind"] == kind]["id"].tolist()
