"""Smoke test with a known answer. Runs offline: word matching replaces the real models."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from rag import NO_ANSWER, answer, build_index

WORDS = ["udp", "header", "dns", "tcp"]


def embed(text):
    found = set(re.findall(r"[a-z]+", text.lower()))
    return [float(word in found) for word in WORDS]


def run():
    documents = {p.name: p.read_text(encoding="utf-8")
                 for p in sorted((ROOT / "docs").glob("*.txt"))}
    index = build_index(documents, embed, 500, 100)
    known = answer("UDP header", index, embed, lambda prompt: "ok", k=1, min_score=0.8)
    unknown = answer("biryani recipe", index, embed, lambda prompt: "ok")
    return known.sources == ["udp.txt"] and unknown.text == NO_ANSWER


if __name__ == "__main__":
    passed = run()
    print("smoke test passed" if passed else "smoke test FAILED")
    sys.exit(0 if passed else 1)
