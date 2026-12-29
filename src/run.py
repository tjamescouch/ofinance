"""Serve the ofinance viewer locally on 127.0.0.1 (no server is needed once it is hosted).

    python src/run.py
    python src/run.py --port 8769 --no-open
"""
from __future__ import annotations

import argparse
import functools
import http.server
import pathlib
import socketserver
import webbrowser

HERE = pathlib.Path(__file__).resolve().parent.parent


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


class Local(http.server.ThreadingHTTPServer):
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Serve the ofinance browser workbench locally.")
    ap.add_argument("--port", type=int, default=8769)
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args(argv)
    srv = Local(("127.0.0.1", a.port), functools.partial(Quiet, directory=str(HERE / "viewer")))
    url = f"http://127.0.0.1:{srv.server_port}/"
    print(url, "(ctrl-C to stop)", flush=True)
    if not a.no_open:
        webbrowser.open(url)
    srv.serve_forever()


if __name__ == "__main__":
    main()
