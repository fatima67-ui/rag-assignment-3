"""Command-line bot. Uses a local Ollama model, so no API key is needed."""

import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from embedders import load_embedder
from rag import answer, build_index


def ollama(prompt):
    body = json.dumps({"model": os.environ.get("OLLAMA_MODEL", "llama3.2:1b"),
                       "prompt": prompt, "stream": False}).encode()
    request = urllib.request.Request("http://localhost:11434/api/generate", body,
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)["response"].strip()


def main():
    folder = Path(__file__).parent / "docs"
    documents = {p.name: p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.txt"))}
    embed = load_embedder()
    index = build_index(documents, embed, 500, 100)
    while question := input("\nQuestion (empty to quit): ").strip():
        result = answer(question, index, embed, ollama)
        print(result.text)
        if result.sources:
            print("Sources:", ", ".join(result.sources))


if __name__ == "__main__":
    main()
