"""
event_log.py - What happened on the server, for the admin console.

One JSON object per line in events.jsonl, in the state directory: sign-ins,
account changes, scan failures, retrains, server errors. Separate from the
prediction log, and like it holds no email text. Never holds a password or key.

Levels are INFO, WARN and ERROR. Recording never raises: a full disk must not
take a sign-in down with it.
"""

import json
import logging
import os
import threading
from datetime import datetime, timezone

from state_paths import state_path

_HERE = os.path.dirname(os.path.abspath(__file__))
EVENTS_FILE = state_path(os.path.join(_HERE, "outputs", "monitoring", "events.jsonl"))

MAX_EVENTS = 5000       # kept in the file; older lines are dropped

log = logging.getLogger("events")
_lock = threading.Lock()
_appended = 0           # lines since the file was last trimmed


def record(level: str, source: str, message: str):
    global _appended
    event = {
        "ts"     : datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "level"  : level,
        "source" : source,
        "message": message[:300],
    }
    try:
        with _lock:
            os.makedirs(os.path.dirname(EVENTS_FILE), exist_ok=True)
            with open(EVENTS_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(event) + "\n")
            _appended += 1
            if _appended >= 500:
                _appended = 0
                _trim()
    except OSError as e:
        log.warning(f"Could not write {EVENTS_FILE}: {e}")


def _trim():
    with open(EVENTS_FILE, encoding="utf-8") as f:
        lines = f.readlines()
    if len(lines) > MAX_EVENTS:
        with open(EVENTS_FILE, "w", encoding="utf-8") as f:
            f.writelines(lines[-MAX_EVENTS:])


def read(limit: int = 200, level: str = None) -> list:
    """The latest events, newest first, optionally of one level."""
    if not os.path.exists(EVENTS_FILE):
        return []
    with _lock, open(EVENTS_FILE, encoding="utf-8") as f:
        lines = f.readlines()
    events = []
    for line in reversed(lines):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if level is None or event.get("level") == level:
            events.append(event)
            if len(events) >= limit:
                break
    return events
