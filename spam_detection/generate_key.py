"""
generate_key.py - Standalone script to generate API keys for your spam detection API.

Usage:
    python generate_key.py                      # generate key named "default"
    python generate_key.py --name n8n-prod      # generate key with custom name
    python generate_key.py --list               # list all existing keys
    python generate_key.py --revoke sk-spam-... # revoke a key
"""

import argparse
import sys

from key_store import (
    API_KEYS_FILE, load_api_keys, generate_api_key, revoke_api_key, is_active,
    load_usage, request_count,
)


def list_keys():
    keys = load_api_keys()
    if not keys:
        print("No API keys found.")
        return
    print(f"\n{'─'*78}")
    print(f"{'Name':<20} {'Key (preview)':<30} {'Created':<20} {'Requests':<9} Active")
    print(f"{'─'*78}")
    usage = load_usage()
    for k, v in keys.items():
        preview = k[:20] + "..."
        print(
            f"{v.get('name', ''):<20} {preview:<30} {str(v.get('created', ''))[:19]:<20} "
            f"{request_count(k, v, usage):<9} {'yes' if is_active(v) else 'no'}"
        )
    print(f"{'─'*78}\n")


def revoke_key(key: str):
    name = revoke_api_key(key)
    if name is None:
        print(f"Key not found: {key[:20]}...")
    else:
        print(f"Revoked key for '{name}': {key[:20]}...")


if __name__ == "__main__":
    # The banner uses box-drawing characters; on Windows with output piped or
    # redirected, stdout is cp1252 and printing them raised after the key had
    # already been saved. Degrade them rather than crash (see src/__init__.py).
    sys.stdout.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(description="Manage API keys for Spam Detection API")
    parser.add_argument("--name",   default="default", help="Name for the new key")
    parser.add_argument("--list",   action="store_true", help="List all keys")
    parser.add_argument("--revoke", metavar="KEY", help="Revoke a key")
    args = parser.parse_args()

    if args.list:
        list_keys()

    elif args.revoke:
        revoke_key(args.revoke)

    else:
        key = generate_api_key(args.name)
        port = 8000

        print(f"""
{'='*60}
  API Key Generated Successfully
{'='*60}
  Name     : {args.name}
  Key      : {key}
  Saved to : {API_KEYS_FILE}
{'='*60}

HOW TO ADD THIS IN N8N:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  Step 1 — Start your API server:
    python api_server.py --model baseline

  Step 2 — In n8n, go to:
    Settings > Credentials > Add Credential > OpenAI API

  Step 3 — Fill in:
    API Key   : {key}
    Base URL  : http://YOUR_SERVER_IP:{port}

  Step 4 — In your "OpenAI Chat Model" node:
    Model     : spam-detector-v1

  Step 5 — In your "If" node, set condition:
    {{ $json.choices[0].message.content | fromJson | .label }} = "SPAM"

{'='*60}
""")
