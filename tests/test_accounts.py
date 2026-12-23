"""Profile, email, password recovery and account deletion."""

from __future__ import annotations

import re
import socketserver
import sqlite3
import threading

import pytest
from fastapi.testclient import TestClient

from test_platform import TEST_PASSWORD, signed_in_client  # sets the throwaway database first

import app.main as main
from app.auth import AuthError, AuthManager
from app.main import AUTH, STORE, app
from app.mailer import send_email

NEW_PASSWORD = "a brand new passphrase"


@pytest.fixture
def outbox(monkeypatch):
    """Turn email on and collect what would be sent as (to, subject, body)."""
    sent = []
    monkeypatch.setenv("STRATAFORGE_MAIL_CONSOLE", "1")
    monkeypatch.setattr(main, "send_email", lambda to, subject, body: sent.append((to, subject, body)) or True)
    # Other tests use the same client address
    for limiter in (AUTH.reset_requests, AUTH.mailed_codes, AUTH.code_requests):
        monkeypatch.setattr(limiter, "_by_addr", type(limiter._by_addr)())
    return sent


def code_in(message) -> str:
    return re.search(r"\b[A-Z0-9]{5}-[A-Z0-9]{5}\b", message[2]).group(0)


def confirm_address(c: TestClient, email: str, outbox) -> None:
    r = c.post("/api/account/email", json={"email": email, "current_password": TEST_PASSWORD})
    assert r.status_code == 200, r.text
    r = c.post("/api/account/email/confirm", json={"code": code_in(outbox[-1])})
    assert r.status_code == 200 and r.json()["email"] == email.lower() and r.json()["email_verified"]
    outbox.clear()


def sign_in(identifier: str, password: str):
    return TestClient(app).post("/api/auth/login", json={"username": identifier, "password": password})


def forgot(identifier: str):
    return TestClient(app).post("/api/auth/forgot-password", json={"identifier": identifier})


def reset(identifier: str, code: str, password: str = NEW_PASSWORD):
    return TestClient(app).post(
        "/api/auth/reset-password", json={"identifier": identifier, "code": code, "new_password": password}
    )


def test_username_change_keeps_the_session_and_data():
    c = signed_in_client("old-name")
    ds = c.post("/api/samples/housing_regression").json()["dataset_id"]
    assert c.post("/api/account/username", json={"new_username": "new-name", "current_password": "nope"}).status_code == 400
    assert c.post("/api/account/username", json={"new_username": "tester", "current_password": TEST_PASSWORD}).status_code == 400
    r = c.post("/api/account/username", json={"new_username": "New-Name", "current_password": TEST_PASSWORD})
    assert r.status_code == 200 and r.json()["username"] == "new-name"
    assert c.get(f"/api/datasets/{ds}/table.csv").status_code == 200
    assert sign_in("old-name", TEST_PASSWORD).status_code == 401
    assert sign_in("new-name", TEST_PASSWORD).status_code == 200


def test_renaming_does_not_reset_rate_limits():
    AUTH.create_user("limit-a", TEST_PASSWORD)
    AUTH.run_limiter.acquire("limit-a")
    AUTH.run_limiter.release("limit-a")
    AUTH.rename_user("limit-a", "limit-b")
    assert len(AUTH.run_limiter._hits["limit-b"]) == 1


def test_email_must_be_confirmed_before_it_can_be_used(outbox):
    c = signed_in_client("mail-user")
    r = c.post("/api/account/email", json={"email": "Mail.User@Example.com", "current_password": TEST_PASSWORD})
    assert r.json()["pending_email"] == "mail.user@example.com" and not r.json()["email_verified"]
    assert outbox[0][0] == "mail.user@example.com"
    code = code_in(outbox[0])
    assert sign_in("mail.user@example.com", TEST_PASSWORD).status_code == 401
    outbox.clear()
    forgot("mail-user")
    assert outbox == []  # nothing is mailed to an unconfirmed address
    assert c.post("/api/account/email/confirm", json={"code": "AAAAA-AAAAA"}).status_code == 400
    assert c.post("/api/account/email/confirm", json={"code": code.lower().replace("-", " ")}).status_code == 200
    assert sign_in("mail.user@example.com", TEST_PASSWORD).json()["username"] == "mail-user"
    # The code is spent
    assert c.post("/api/account/email/confirm", json={"code": code}).status_code == 400


def test_changing_email_keeps_the_old_one_until_confirmed_and_warns_it(outbox):
    c = signed_in_client("mover")
    confirm_address(c, "first@example.com", outbox)
    c.post("/api/account/email", json={"email": "second@example.com", "current_password": TEST_PASSWORD})
    assert c.get("/api/account").json()["email"] == "first@example.com"
    c.post("/api/account/email/confirm", json={"code": code_in(outbox[-1])})
    assert c.get("/api/account").json()["email"] == "second@example.com"
    assert outbox[-1][0] == "first@example.com" and "changed" in outbox[-1][1]


def test_an_address_in_use_is_not_revealed_or_taken_over(outbox):
    confirm_address(signed_in_client("owner-1"), "taken@example.com", outbox)
    c = signed_in_client("other-1")
    taken = c.post("/api/account/email", json={"email": "taken@example.com", "current_password": TEST_PASSWORD})
    assert taken.status_code == 200 and taken.json()["pending_email"] == "taken@example.com"
    assert c.get("/api/account").json()["pending_email"] == "taken@example.com"  # looks like any other address
    assert outbox[-1][0] == "taken@example.com" and "someone tried" in outbox[-1][1]
    assert not re.search(r"[A-Z0-9]{5}-[A-Z0-9]{5}", outbox[-1][2])
    # Even the right code could not take the address over
    code = AUTH.create_code("other-1", "verify", "taken@example.com")
    assert c.post("/api/account/email/confirm", json={"code": code}).status_code == 400
    assert AUTH.find_account("taken@example.com")["username"] == "owner-1"


def test_forgotten_password_reset_by_email(outbox):
    c = signed_in_client("forgetful")
    confirm_address(c, "forgetful@example.com", outbox)
    known, unknown = forgot("forgetful@example.com"), forgot("no-such-person")
    assert known.status_code == unknown.status_code == 200 and known.json() == unknown.json()
    assert len(outbox) == 1
    code = code_in(outbox[0])
    assert code not in str(AUTH.audit_events(50))
    # A password that breaks the rules does not use the code up; another account cannot use it
    assert "12 characters" in reset("forgetful", code, "short").json()["detail"]
    signed_in_client("bystander")
    assert reset("bystander", code).status_code == 400
    assert reset("forgetful", code).status_code == 200
    assert c.get("/api/catalog").status_code == 401  # signed out everywhere
    assert sign_in("forgetful", TEST_PASSWORD).status_code == 401
    assert sign_in("forgetful", NEW_PASSWORD).status_code == 200
    assert reset("forgetful", code).status_code == 400  # single use
    assert "reset" in outbox[-1][1]  # the owner is told


def test_reset_codes_expire_and_limit_guesses(outbox, monkeypatch):
    confirm_address(signed_in_client("guessed"), "guessed@example.com", outbox)
    code = AUTH.create_code("guessed", "reset", "guessed@example.com")
    for _ in range(10):
        with pytest.raises(AuthError):
            AUTH.reset_password_with_code("guessed", "WRONG-CODE2", NEW_PASSWORD)
    with pytest.raises(AuthError):
        AUTH.reset_password_with_code("guessed", code, NEW_PASSWORD)
    code = AUTH.create_code("guessed", "reset", "guessed@example.com")
    real = main.AUTH.create_code.__globals__["time"].time
    monkeypatch.setattr("app.auth.time.time", lambda: real() + 16 * 60)
    with pytest.raises(AuthError):
        AUTH.reset_password_with_code("guessed", code, NEW_PASSWORD)


def test_reset_messages_are_limited_per_mailbox(outbox):
    confirm_address(signed_in_client("flooded"), "flooded@example.com", outbox)
    for _ in range(8):
        assert forgot("flooded").status_code == 200
    assert len(outbox) == 4  # five an hour, including the confirmation


def test_failed_sign_ins_cannot_block_password_resets(outbox):
    for _ in range(7):
        sign_in("", "x")
    assert reset("nobody", "AAAAA-AAAAA").status_code == 400  # not 429


def test_without_a_mail_server_the_limits_are_explained():
    assert forgot("tester").status_code == 503
    c = signed_in_client("no-mail")
    r = c.post("/api/account/email", json={"email": "later@example.com", "current_password": TEST_PASSWORD}).json()
    assert r["email"] == "later@example.com" and not r["email_verified"] and not r["email_enabled"]
    assert c.post("/api/account/email", json={"email": "not an email", "current_password": TEST_PASSWORD}).status_code == 400
    assert c.post("/api/account/email", json={"email": "", "current_password": TEST_PASSWORD}).json()["email"] is None


def test_sign_up_with_an_email_sends_a_code(outbox):
    c = TestClient(app, client=("10.20.0.1", 50000))
    bad = c.post("/api/auth/register", json={"username": "with-mail", "password": NEW_PASSWORD, "email": "nope"})
    assert bad.status_code == 400 and AUTH.get_user("with-mail") is None
    r = c.post("/api/auth/register", json={"username": "with-mail", "password": NEW_PASSWORD, "email": "with@example.com"})
    assert r.status_code == 200 and r.json()["email_confirmation_sent"]
    assert c.post("/api/account/email/confirm", json={"code": code_in(outbox[-1])}).json()["email_verified"]


def test_people_can_delete_their_own_account():
    c = signed_in_client("leaver")
    c.post("/api/samples/housing_regression")
    before = STORE.stats()["datasets"]
    assert c.post("/api/account/delete", json={"current_password": "wrong"}).status_code == 400
    assert c.post("/api/account/delete", json={"current_password": TEST_PASSWORD}).status_code == 200
    assert STORE.stats()["datasets"] == before - 1
    assert c.get("/api/catalog").status_code == 401
    assert AUTH.get_user("leaver") is None


def test_administrators_can_delete_themselves_unless_they_are_the_last(monkeypatch, tmp_path):
    c = signed_in_client("second-admin", role="admin")
    assert c.post("/api/account/delete", json={"current_password": TEST_PASSWORD}).status_code == 200

    lone = AuthManager(db_path=str(tmp_path / "lone.db"))
    lone.create_user("only-admin", TEST_PASSWORD, role="admin")
    monkeypatch.setattr(main, "AUTH", lone)
    c = TestClient(app)
    c.post("/api/auth/login", json={"username": "only-admin", "password": TEST_PASSWORD})
    r = c.post("/api/account/delete", json={"current_password": TEST_PASSWORD})
    assert r.status_code == 400 and "only active administrator" in r.json()["detail"]
    assert lone.get_user("only-admin")


def test_existing_databases_are_upgraded(tmp_path):
    path = str(tmp_path / "old.db")
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE users (username TEXT PRIMARY KEY, password_hash TEXT NOT NULL, role TEXT NOT NULL, active INTEGER"
        " NOT NULL DEFAULT 1, must_change_password INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, created_by TEXT,"
        " last_login_at TEXT, auth_epoch INTEGER NOT NULL DEFAULT 0)"
    )
    conn.execute("INSERT INTO users (username, password_hash, role, created_at) VALUES ('early', 'x', 'admin', '2026')")
    conn.commit()
    conn.close()
    assert AuthManager(db_path=path).get_user("early")["email"] is None
    assert AuthManager(db_path=path).get_user("early")["email_verified"] is False  # and again, already upgraded


def test_mail_is_delivered_over_smtp(monkeypatch, capsys):
    received = []

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            self.wfile.write(b"220 test\r\n")
            in_data = False
            for raw in self.rfile:
                line = raw.decode().rstrip("\r\n")
                if in_data:
                    if line == ".":
                        in_data = False
                        self.wfile.write(b"250 ok\r\n")
                    else:
                        received.append(line)
                    continue
                verb = line[:4].upper()
                in_data = verb == "DATA"
                self.wfile.write({"DATA": b"354 go\r\n", "QUIT": b"221 bye\r\n"}.get(verb, b"250 ok\r\n"))
                if verb == "QUIT":
                    return

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        monkeypatch.setenv("STRATAFORGE_SMTP_HOST", "127.0.0.1")
        monkeypatch.setenv("STRATAFORGE_SMTP_PORT", str(server.server_address[1]))
        monkeypatch.setenv("STRATAFORGE_SMTP_SECURITY", "none")
        assert send_email("a@example.com", "hello", "the body")
        # A server that offers no encryption is refused by default
        monkeypatch.delenv("STRATAFORGE_SMTP_SECURITY")
        assert send_email("a@example.com", "secret", "top secret code") is False
        server.shutdown()
    text = "\n".join(received)
    assert "To: a@example.com" in text and "hello" in text and "the body" in text and "top secret" not in text
    assert "top secret" not in capsys.readouterr().err
