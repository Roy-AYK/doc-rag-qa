"""Run keyword evals against the local RagStore (no server required)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from rag import RagStore  # noqa: E402


def main() -> int:
    store = RagStore()
    store.reset()
    samples = sorted((ROOT / "samples").glob("*.md"))
    for p in samples:
        store.ingest_file(p)

    questions = json.loads((ROOT / "evals" / "questions.json").read_text(encoding="utf-8"))
    passed = 0
    for q in questions:
        result = store.ask(q["question"])
        blob = (result.get("answer") or "").lower()
        missing = [kw for kw in q["expected_keywords"] if kw.lower() not in blob]
        ok = not missing
        passed += int(ok)
        status = "PASS" if ok else "FAIL"
        print(f"{status} {q['id']}: {q['question']}")
        if missing:
            print(f"  missing keywords: {missing}")
            print(f"  sources: {[s.get('source') for s in result.get('sources', [])]}")

    total = len(questions)
    print(f"\n{passed}/{total} passed (backend={store.backend})")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
