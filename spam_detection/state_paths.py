"""
state_paths.py - Where the API keeps the files it writes while running.

By default each file sits where it always has, inside this project:

    api_keys.json, api_key_usage.json      spam_detection/
    feedback_store.jsonl, retrain_history.json, augmented_dataset.csv
                                           spam_detection/data/
    predictions.jsonl, dashboard.html, predictions_export_*.csv
                                           spam_detection/outputs/monitoring/

Set the CYBERASTRYX_STATE_DIR environment variable to keep all of them in one
directory of your choosing instead. That is what the test suite does, so tests
never touch real keys or logs, and it is useful in deployment: the server then
writes nothing inside the source tree.

The variable is read once, when this module is imported.
"""

import os

STATE_DIR = os.environ.get("CYBERASTRYX_STATE_DIR", "").strip() or None

if STATE_DIR:
    STATE_DIR = os.path.abspath(STATE_DIR)
    os.makedirs(STATE_DIR, exist_ok=True)


def state_path(default_path) -> str:
    """The path to use for a runtime file whose built-in location is default_path."""
    default_path = str(default_path)
    if STATE_DIR:
        return os.path.join(STATE_DIR, os.path.basename(default_path))
    return default_path
