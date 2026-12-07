"""
manage_users.py - Manage website accounts from the command line.

This is how the first admin is created: nobody can make themselves an admin
from the website. Use the same CYBERASTRYX_STATE_DIR as the API server, or the
account lands somewhere the server does not look.

Usage:
    python manage_users.py add you@example.com --name "Your Name" --admin
    python manage_users.py add friend@example.com            # a regular user
    python manage_users.py list
    python manage_users.py passwd you@example.com            # set a new password
    python manage_users.py role friend@example.com admin
    python manage_users.py disable friend@example.com        # signs them out too
    python manage_users.py enable friend@example.com
    python manage_users.py remove friend@example.com

Connecting someone's Gmail (their copy of the n8n workflow):
    python manage_users.py webhook friend@example.com http://localhost:5678/webhook/cyberastryx-scan-friend
    python manage_users.py key friend@example.com             # a new API key for that workflow
    python manage_users.py key friend@example.com --existing n8n   # or give them an existing key
    python manage_users.py webhook-secret                     # the value for n8n's webhook credential
    python manage_users.py webhook-secret --rotate            # replace it

Passwords are asked for interactively and never appear on the command line.
"""

import argparse
import getpass
import sys

import accounts
import key_store
from accounts import AccountError


def ask_password() -> str:
    while True:
        first = getpass.getpass("Password: ")
        if first != getpass.getpass("Repeat password: "):
            print("Passwords do not match. Try again.")
            continue
        return first


def main() -> int:
    parser = argparse.ArgumentParser(description="Manage Cyberastryx website accounts")
    sub = parser.add_subparsers(dest="command", required=True)

    add = sub.add_parser("add", help="Create an account")
    add.add_argument("email")
    add.add_argument("--name", default="")
    add.add_argument("--admin", action="store_true", help="Give the account admin rights")

    sub.add_parser("list", help="List accounts")

    for name, help_text in (
        ("passwd", "Set a new password (signs the user out everywhere)"),
        ("disable", "Deactivate an account and sign it out"),
        ("enable", "Reactivate an account"),
        ("remove", "Delete an account"),
    ):
        sub.add_parser(name, help=help_text).add_argument("email")

    role = sub.add_parser("role", help="Change an account's role")
    role.add_argument("email")
    role.add_argument("role", choices=accounts.ROLES)

    webhook = sub.add_parser("webhook", help="Connect an account to its n8n workflow's scan webhook")
    webhook.add_argument("email")
    webhook.add_argument("url", help='The production webhook address; "" disconnects')

    key = sub.add_parser("key", help="Create an API key belonging to an account, for its n8n workflow")
    key.add_argument("email")
    key.add_argument("--existing", metavar="NAME", help="Assign the existing key with this name instead")

    secret = sub.add_parser("webhook-secret", help="Show the secret n8n's webhook credential must hold")
    secret.add_argument("--rotate", action="store_true", help="Replace it; every n8n credential must then be updated")

    args = parser.parse_args()

    try:
        if args.command == "list":
            users = accounts.list_users()
            if not users:
                print(f"No accounts yet ({accounts.USERS_DB}).")
            for u in users:
                status = "active" if u["active"] else "disabled"
                print(f"{u['id']:>4}  {u['email']:<32} {u['name']:<24} {u['role']:<6} {status:<9} "
                      f"last sign-in {u['last_login'] or 'never'}")
            return 0

        if args.command == "add":
            user = accounts.create_user(args.email, args.name, ask_password(),
                                        role="admin" if args.admin else "user")
            print(f"Created {user['role']} {user['email']} in {accounts.USERS_DB}")
            return 0

        if args.command == "webhook-secret":
            print(accounts.webhook_secret(rotate=args.rotate))
            return 0

        user = accounts.find_user(args.email)
        if args.command == "webhook":
            accounts.update_user(user["id"], webhook_url=args.url)
            print(f"{user['email']} scans {args.url}" if args.url else f"Disconnected {user['email']}'s inbox.")
            return 0
        if args.command == "key":
            if args.existing:
                if not key_store.assign_key_owner(args.existing, user["id"]):
                    print(f"Error: no API key named {args.existing}.", file=sys.stderr)
                    return 1
                print(f"Key '{args.existing}' now belongs to {user['email']}.")
            else:
                print(key_store.generate_api_key(f"n8n-{user['email']}", user_id=user["id"]))
            return 0
        if args.command == "passwd":
            accounts.update_user(user["id"], password=ask_password())
            print(f"Password changed for {user['email']}; their sessions were signed out.")
        elif args.command == "role":
            accounts.update_user(user["id"], role=args.role)
            print(f"{user['email']} is now {args.role}.")
        elif args.command == "disable":
            accounts.update_user(user["id"], active=False)
            print(f"Disabled {user['email']} and signed them out.")
        elif args.command == "enable":
            accounts.update_user(user["id"], active=True)
            print(f"Enabled {user['email']}.")
        elif args.command == "remove":
            accounts.delete_user(user["id"])
            print(f"Removed {user['email']}.")
        return 0
    except AccountError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
