"""Entry point to start the Data Science Platform server."""

import os

import uvicorn

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    # Local-only by default. Set HOST=0.0.0.0 to share it on your network on purpose.
    host = os.environ.get("HOST", "127.0.0.1")
    if host not in LOOPBACK_HOSTS:
        print(
            f"WARNING: StrataForge is listening on {host}:{port}, reachable from other machines.\n"
            "         Everyone must sign in, but passwords travel with each sign-in: serve it over\n"
            "         HTTPS (a reverse proxy such as Caddy or nginx) and set STRATAFORGE_SECURE_COOKIES=1."
        )
    uvicorn.run("app.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
