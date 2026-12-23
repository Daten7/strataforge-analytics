"""Manage StrataForge accounts from the command line.

Works whether or not the server is running; changes apply to running servers at
once (a disabled or deleted account is signed out on its next request).

  python manage_users.py list
  python manage_users.py create <username> [--admin] [--password-stdin]
  python manage_users.py reset-password <username> [--password-stdin]
  python manage_users.py disable <username>
  python manage_users.py enable <username>
  python manage_users.py set-role <username> admin|user
  python manage_users.py delete <username>
  python manage_users.py audit [--limit N] [--user NAME]

Without --password-stdin a random one-time password is generated and printed; the
person must replace it at first sign-in. With --password-stdin the password is read
from standard input (first line) and is not temporary.
The accounts database is STRATAFORGE_AUTH_DB (default: data/strataforge_auth.db).
"""

from __future__ import annotations

import argparse
import sys

from app.auth import AuthError, AuthManager, generate_password
from app.projects import ProjectStore


def _read_password() -> str:
    line = sys.stdin.readline()
    return line.rstrip("\r\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Manage StrataForge accounts.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list accounts")
    p_create = sub.add_parser("create", help="create an account")
    p_create.add_argument("username")
    p_create.add_argument("--admin", action="store_true", help="make it an administrator")
    p_create.add_argument("--password-stdin", action="store_true", help="read the password from standard input")
    p_reset = sub.add_parser("reset-password", help="set a new password and sign the account out")
    p_reset.add_argument("username")
    p_reset.add_argument("--password-stdin", action="store_true", help="read the password from standard input")
    for name, help_text in (("disable", "block sign-in"), ("enable", "allow sign-in again"), ("delete", "delete the account")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("username")
    p_role = sub.add_parser("set-role", help="change an account's role")
    p_role.add_argument("username")
    p_role.add_argument("role", choices=["admin", "user"])
    p_audit = sub.add_parser("audit", help="show recent audit events")
    p_audit.add_argument("--limit", type=int, default=50)
    p_audit.add_argument("--user", default=None)
    args = parser.parse_args(argv)

    auth = AuthManager()
    try:
        if args.command == "list":
            users = auth.list_users()
            if not users:
                print("No accounts yet. Start the server once, or run: python manage_users.py create <name> --admin")
            for u in users:
                flags = [u["role"], "active" if u["active"] else "DISABLED"]
                if u["must_change_password"]:
                    flags.append("must change password")
                if u["email"]:
                    flags.append(u["email"] + ("" if u["email_verified"] else " (unconfirmed)"))
                print(f"{u['username']:<24} {', '.join(flags):<45} last sign-in: {u['last_login_at'] or 'never'}")
        elif args.command in ("create", "reset-password"):
            temporary = not args.password_stdin
            password = generate_password() if temporary else _read_password()
            if args.command == "create":
                user = auth.create_user(
                    args.username,
                    password,
                    role="admin" if args.admin else "user",
                    must_change_password=temporary,
                    created_by="manage_users.py",
                )
                auth.audit("account_created", username=user["username"], detail=f"via manage_users.py role={user['role']}")
                print(f"Created {user['role']} account '{user['username']}'.")
            else:
                auth.set_password(args.username, password, must_change_password=temporary)
                auth.audit("password_reset", username=args.username.lower(), detail="via manage_users.py")
                print(f"Password reset for '{args.username.lower()}'; existing sign-ins were ended.")
            if temporary:
                print(f"One-time password: {password}")
                print("It must be changed at first sign-in. Share it over a private channel.")
        elif args.command in ("disable", "enable"):
            auth.set_active(args.username, args.command == "enable")
            auth.audit(f"account_{args.command}d", username=args.username.lower(), detail="via manage_users.py")
            print(f"Account '{args.username.lower()}' {args.command}d.")
        elif args.command == "set-role":
            auth.set_role(args.username, args.role)
            auth.audit("role_changed", username=args.username.lower(), detail=f"via manage_users.py role={args.role}")
            print(f"Account '{args.username.lower()}' is now {args.role}.")
        elif args.command == "delete":
            account = auth.get_user(args.username)
            auth.delete_user(args.username)
            ProjectStore().delete_owner(account["uid"])
            auth.audit("account_deleted", username=args.username.lower(), detail="via manage_users.py")
            print(f"Account '{args.username.lower()}' deleted, with its saved projects.")
        elif args.command == "audit":
            for e in reversed(auth.audit_events(limit=args.limit, username=args.user)):
                print(f"{e['at']}  {e['event']:<20} {e['username'] or '-':<20} {e['address'] or '-':<16} {e['detail'] or ''}")
    except AuthError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
