"""Measure how well search finds the right note or column.

Uses the bundled sample dataset plus fifteen made-up notes, and two kinds of
questions: ones that share words with the answer, and paraphrases that mostly
don't. Every question has exactly one correct source. The notes and questions
live in retrieval_eval_set.py. The paraphrases are where a semantic model
should beat local-hash.

    python scripts/eval_retrieval.py                              # local-hash
    EMBEDDING_MODEL=nomic-embed-text EMBEDDING_BASE_URL=http://localhost:11434/v1 python scripts/eval_retrieval.py

Runs against a throwaway folder, never your real data.
"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["DATABASE_URL"] = ""  # always the file store, never a real database

import pandas as pd  # noqa: E402

from app import embeddings, knowledge, storage  # noqa: E402

from retrieval_eval_set import NOTES, QUESTIONS  # noqa: E402


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        storage.DATA_DIR = Path(tmp)
        dataset_id = "0" * 32
        df = pd.read_csv(ROOT / "app" / "static" / "sample_revenue.csv")
        storage.dataset_dir(dataset_id).mkdir(parents=True)
        storage._write_metadata_file(dataset_id, {"id": dataset_id, "name": "sample_revenue.csv", "rows": len(df),
                                                 "columns": len(df.columns), "created_at": "", "updated_at": ""})
        knowledge.index_profile(dataset_id, "sample_revenue.csv", df)
        note_ids = {knowledge.add_note(dataset_id, title, text)["id"]: key for key, (title, text) in NOTES.items()}

        results: dict[str, list[int | None]] = {}
        print(f"embedding model: {embeddings.model_name()}\n")
        for group, question, expected in QUESTIONS:
            hits = knowledge.search(question, dataset_id, k=5, min_score=0)
            labels = [f"note:{note_ids[h['source_id']]}" if h["source_type"] == "note" else f"{h['source_type']}:{h['source_id']}" for h in hits]
            rank = labels.index(expected) + 1 if expected in labels else None
            results.setdefault(group, []).append(rank)
            print(f"{'ok ' if rank == 1 else 'MISS' if rank is None else f'#{rank} '} {question!r} -> {labels[0] if labels else 'nothing'}")

        print()
        for group, ranks in [*results.items(), ("all", [r for rs in results.values() for r in rs])]:
            n = len(ranks)
            hit1 = sum(r == 1 for r in ranks) / n
            hit3 = sum(r is not None and r <= 3 for r in ranks) / n
            mrr = sum(1 / r for r in ranks if r) / n
            hit5 = sum(r is not None and r <= 5 for r in ranks) / n
            print(f"{group:<13} n={n:<3} recall@1={hit1:.2f}  recall@3={hit3:.2f}  recall@5={hit5:.2f}  MRR={mrr:.2f}")


if __name__ == "__main__":
    main()
