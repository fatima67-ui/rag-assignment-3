"""Retrieval evaluation: hit rate at 3 and refusals for two chunk settings."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from embedders import load_embedder
from rag import NO_ANSWER, answer, build_index, retrieve

SETTINGS = [(200, 40), (500, 100)]


def main():
    documents = {p.name: p.read_text(encoding="utf-8")
                 for p in sorted((ROOT / "docs").glob("*.txt"))}
    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    embed = load_embedder()
    for size, overlap in SETTINGS:
        index = build_index(documents, embed, size, overlap)
        print(f"\nsize={size} overlap={overlap} chunks={len(index)}")
        found = total = 0
        for item in questions:
            hits = retrieve(item["q"], index, embed)
            top = hits[0].score if hits else 0.0
            if item["source"]:
                total += 1
                ok = item["source"] in [h.source for h in hits]
                found += ok
                print(f"  {'HIT ' if ok else 'MISS'} top={top:.3f} {item['q']}")
            else:
                # the stand-in model shows whether the refusal happened without it
                reply = answer(item["q"], index, embed, lambda _: "MODEL CALLED").text
                status = reply if reply == NO_ANSWER else "NOT REFUSED"
                print(f"  {status} top={top:.3f} {item['q']}")
        print(f"  hit rate@3 = {found}/{total} = {found / total:.0%}")


if __name__ == "__main__":
    main()
