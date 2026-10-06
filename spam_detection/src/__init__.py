# src package

import sys

# Training and serving print arrows, ticks and box-drawing characters. On
# Windows, when stdout is a pipe or a file rather than a console (a service,
# `> server.log`, n8n's Execute Command) Python falls back to cp1252, and each
# of those prints raises UnicodeEncodeError — which aborted retrains midway.
# Degrade unencodable characters to "?" instead of crashing.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")
