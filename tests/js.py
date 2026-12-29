"""Runs jobs through the browser engine (viewer/finance.mjs) under node; see run_deck.mjs for what a job may ask."""
import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent


def run(jobs: dict) -> dict:
    p = subprocess.run(["node", str(ROOT / "tests" / "run_deck.mjs")], input=json.dumps(jobs), text=True, capture_output=True, timeout=600)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout)
    for name, r in out.items():
        assert not (isinstance(r, dict) and r.get("stack")), (name, r["error"], r["stack"])
    return out
