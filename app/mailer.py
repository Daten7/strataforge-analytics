"""Outgoing email (password-reset codes, email confirmation, security notices).

Email is optional. It is off until an SMTP server is configured:
  STRATAFORGE_SMTP_HOST       SMTP server, e.g. smtp.gmail.com
  STRATAFORGE_SMTP_PORT       default 587 (465 when STRATAFORGE_SMTP_SECURITY=ssl)
  STRATAFORGE_SMTP_SECURITY   "starttls" (default), "ssl", or "none" (local relays only)
  STRATAFORGE_SMTP_USERNAME   sign-in for the SMTP server, if it needs one
  STRATAFORGE_SMTP_PASSWORD   (an app password for Gmail and similar)
  STRATAFORGE_MAIL_FROM       sender address (default: the SMTP username)

For trying it out without a mail server, STRATAFORGE_MAIL_CONSOLE=1 prints each
message in the server's terminal instead of sending it. Never use that on a shared
server: anyone who can read the terminal can read the reset codes.
"""

from __future__ import annotations

import os
import smtplib
import ssl
import sys
from email.message import EmailMessage

from app.brand import BRAND

TIMEOUT_SECONDS = 15


def _setting(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _console_mode() -> bool:
    return _setting("STRATAFORGE_MAIL_CONSOLE").lower() in ("1", "true", "yes")


def email_enabled() -> bool:
    return bool(_setting("STRATAFORGE_SMTP_HOST")) or _console_mode()


def send_email(to: str, subject: str, body: str) -> bool:
    """Send one plain-text message. Returns False (and logs why) if it could not be sent."""
    host = _setting("STRATAFORGE_SMTP_HOST")
    if not host:
        if not _console_mode():
            return False
        bar = "-" * 72
        print(f"\n{bar}\n[StrataForge email, not sent] To: {to}\nSubject: {subject}\n\n{body}\n{bar}\n", file=sys.stderr, flush=True)
        return True

    security = _setting("STRATAFORGE_SMTP_SECURITY", "starttls").lower()
    username = _setting("STRATAFORGE_SMTP_USERNAME")
    try:
        if security not in ("starttls", "ssl", "none"):
            raise ValueError("STRATAFORGE_SMTP_SECURITY must be starttls, ssl or none")
        port = int(_setting("STRATAFORGE_SMTP_PORT") or (465 if security == "ssl" else 587))
        message = EmailMessage()
        message["From"] = _setting("STRATAFORGE_MAIL_FROM") or username or f"no-reply@{host}"
        message["To"] = to
        message["Subject"] = f"{BRAND['name']}: {subject}"
        message.set_content(body)
        if security == "ssl":
            server = smtplib.SMTP_SSL(host, port, timeout=TIMEOUT_SECONDS, context=ssl.create_default_context())
        else:
            server = smtplib.SMTP(host, port, timeout=TIMEOUT_SECONDS)
        with server:
            if security == "starttls":
                server.starttls(context=ssl.create_default_context())
            if username:
                server.login(username, os.environ.get("STRATAFORGE_SMTP_PASSWORD", ""))
            server.send_message(message)
        return True
    except (OSError, smtplib.SMTPException, ValueError) as exc:
        # The recipient and the message (which may hold a code) stay out of the log
        print(f"[StrataForge] Email could not be sent: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return False
