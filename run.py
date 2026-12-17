"""Entry point to start the Data Science Platform server."""

import os

import uvicorn

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    # Local-only by default: StrataForge has no login, so anyone who can reach the
    # port can use it. Set HOST=0.0.0.0 to share it on your network on purpose.
    host = os.environ.get("HOST", "127.0.0.1")
    if host not in LOOPBACK_HOSTS:
        print(
            f"WARNING: StrataForge is listening on {host}:{port}, reachable from other machines.\n"
            "         It has no built-in authentication: anyone who can reach this address can\n"
            "         upload data and run models. Each browser's data is kept separate, but put an\n"
            "         authenticating reverse proxy in front of it on any shared network."
        )
    uvicorn.run("app.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
