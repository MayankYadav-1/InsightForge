"""Notes and dataset profiles, chunked and embedded for retrieval.

With PostgreSQL the chunks live in a pgvector table and search runs in the
database. In the no-Docker mode each dataset folder keeps a knowledge.json and
search is a NumPy dot product, which is plenty for a single user's notes.
"""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from app import analysis, embeddings, storage
from app.config import RAG_TOP_K

CHUNK_CHARS = 900
PROFILE_TYPES = ("dataset", "column")


def split_text(text: str, limit: int = CHUNK_CHARS) -> list[str]:
    """Pack paragraphs into chunks of up to ``limit`` characters; split long paragraphs at sentences."""
    pieces: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        paragraph = " ".join(paragraph.split())
        if len(paragraph) <= limit:
            pieces.append(paragraph)
            continue
        sentence_buffer = ""
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
            while len(sentence) > limit:  # one huge "sentence", e.g. a pasted table row
                pieces.append(sentence[:limit])
                sentence = sentence[limit:]
            if sentence_buffer and len(sentence_buffer) + len(sentence) + 1 > limit:
                pieces.append(sentence_buffer)
                sentence_buffer = ""
            sentence_buffer = f"{sentence_buffer} {sentence}".strip()
        if sentence_buffer:
            pieces.append(sentence_buffer)

    chunks: list[str] = []
    for piece in filter(None, pieces):
        if chunks and len(chunks[-1]) + len(piece) + 2 <= limit:
            chunks[-1] = f"{chunks[-1]}\n\n{piece}"
        else:
            chunks.append(piece)
    return chunks


def _readable(name: str) -> str:
    """discount_rate / storeVisits -> "discount rate" / "store visits", so questions in plain words match."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", re.sub(r"[_\-.]+", " ", name)).lower().strip()


def profile_documents(dataset_name: str, df: pd.DataFrame) -> list[dict]:
    """Describe the dataset and each column in sentences, so questions can find the right columns."""
    p = analysis.profile(df)
    column_names = ", ".join(c["name"] for c in p["column_details"])
    docs = [{
        "source_type": "dataset", "source_id": "summary", "title": f"{dataset_name} overview",
        "content": f"Dataset {dataset_name} has {p['rows']} rows and {p['columns']} columns: {column_names}. "
                   f"It contains {p['duplicate_rows']} duplicate rows.",
    }]
    for c in p["column_details"]:
        if c["kind"] == "numeric" and "min" in c:
            detail = f"numeric values from {c['min']} to {c['max']}, mean {c['mean']}"
        else:
            detail = f"{c['unique']} distinct values, for example {', '.join(c['samples']) or 'none'}"
        readable = _readable(c["name"])
        alias = f" ({readable})" if readable != c["name"].lower() else ""
        docs.append({
            "source_type": "column", "source_id": c["name"], "title": f"Column {c['name']}",
            "content": f"Column {c['name']}{alias} in {dataset_name} ({c['dtype']}): {detail}. "
                       f"{c['missing']} missing values ({c['missing_pct']}%).",
        })
    return docs


def _vector_literal(vector: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vector) + "]"


def _knowledge_file(dataset_id: str):
    return storage.dataset_dir(dataset_id) / "knowledge.json"


def _read_file_chunks(dataset_id: str) -> list[dict]:
    path = _knowledge_file(dataset_id)
    return json.loads(path.read_text(encoding="utf-8"))["chunks"] if path.is_file() else []


def _write_file_chunks(dataset_id: str, chunks: list[dict]) -> None:
    path = _knowledge_file(dataset_id)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps({"chunks": chunks}), encoding="utf-8")
    temp.replace(path)


def _embed_documents(docs: list[dict]) -> list[dict]:
    """Turn {source_type, source_id, title, content} docs into chunk rows with vectors."""
    now = datetime.now(timezone.utc).isoformat()
    rows = []
    for doc in docs:
        for index, text in enumerate(split_text(doc["content"])):
            rows.append({"id": uuid.uuid4().hex, "source_type": doc["source_type"], "source_id": doc["source_id"],
                         "title": doc["title"], "chunk_index": index, "content": text, "created_at": now})
    # The title goes into the embedded text too: notes are often named after
    # exactly what they are about ("March supplier delay").
    vectors = embeddings.embed([f"{r['title']}\n{r['content']}" for r in rows])
    model = embeddings.model_name()
    for row, vector in zip(rows, vectors):
        row["embedding"] = vector
        row["embedding_model"] = model
    return rows


def _store(dataset_id: str, rows: list[dict], replace_types: tuple[str, ...] = (), replace_source: str | None = None) -> None:
    if storage._postgres_enabled():
        with storage._connection() as conn:
            if replace_types:
                conn.execute("DELETE FROM insightforge_chunks WHERE dataset_id = %s AND source_type = ANY(%s)",
                             (dataset_id, list(replace_types)))
            with conn.cursor() as cursor:
                cursor.executemany(
                    """INSERT INTO insightforge_chunks
                       (id, dataset_id, source_type, source_id, title, chunk_index, content, embedding, embedding_model, created_at)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector, %s, %s)""",
                    [(r["id"], dataset_id, r["source_type"], r["source_id"], r["title"], r["chunk_index"], r["content"],
                      _vector_literal(r["embedding"]), r["embedding_model"], r["created_at"]) for r in rows])
        return
    chunks = [c for c in _read_file_chunks(dataset_id) if c["source_type"] not in replace_types]
    for r in rows:
        chunks.append({**r, "embedding": [round(float(x), 6) for x in r["embedding"]]})
    _write_file_chunks(dataset_id, chunks)


def index_profile(dataset_id: str, dataset_name: str, df: pd.DataFrame) -> int:
    """(Re)index the dataset summary and column descriptions. Returns the number of chunks stored."""
    rows = _embed_documents(profile_documents(dataset_name, df))
    _store(dataset_id, rows, replace_types=PROFILE_TYPES)
    return len(rows)


def add_note(dataset_id: str, title: str, text: str) -> dict:
    storage.load_metadata(dataset_id)  # 404 for unknown datasets before spending time on embeddings
    note_id = uuid.uuid4().hex
    rows = _embed_documents([{"source_type": "note", "source_id": note_id, "title": title.strip(), "content": text}])
    if not rows:
        raise ValueError("The note is empty.")
    _store(dataset_id, rows)
    return {"id": note_id, "title": title.strip(), "chunks": len(rows), "created_at": rows[0]["created_at"]}


def list_notes(dataset_id: str) -> list[dict]:
    storage.load_metadata(dataset_id)
    if storage._postgres_enabled():
        with storage._connection() as conn:
            rows = conn.execute(
                """SELECT source_id, title, min(created_at), count(*),
                          string_agg(content, E'\\n\\n' ORDER BY chunk_index)
                   FROM insightforge_chunks WHERE dataset_id = %s AND source_type = 'note'
                   GROUP BY source_id, title ORDER BY min(created_at) DESC""", (dataset_id,)).fetchall()
        return [{"id": r[0], "title": r[1], "created_at": r[2].isoformat(), "chunks": r[3], "text": r[4]} for r in rows]
    notes: dict[str, dict] = {}
    for c in sorted(_read_file_chunks(dataset_id), key=lambda c: c["chunk_index"]):
        if c["source_type"] != "note":
            continue
        note = notes.setdefault(c["source_id"], {"id": c["source_id"], "title": c["title"],
                                                 "created_at": c["created_at"], "chunks": 0, "text": ""})
        note["chunks"] += 1
        note["text"] = f"{note['text']}\n\n{c['content']}".strip()
    return sorted(notes.values(), key=lambda n: n["created_at"], reverse=True)


def delete_note(dataset_id: str, note_id: str) -> bool:
    storage.load_metadata(dataset_id)
    if storage._postgres_enabled():
        with storage._connection() as conn:
            deleted = conn.execute("DELETE FROM insightforge_chunks WHERE dataset_id = %s AND source_type = 'note' AND source_id = %s",
                                   (dataset_id, note_id)).rowcount
        return deleted > 0
    chunks = _read_file_chunks(dataset_id)
    kept = [c for c in chunks if not (c["source_type"] == "note" and c["source_id"] == note_id)]
    if len(kept) == len(chunks):
        return False
    _write_file_chunks(dataset_id, kept)
    return True


def search(query: str, dataset_id: str | None = None, k: int = RAG_TOP_K, min_score: float | None = None) -> list[dict]:
    """Best-matching chunks for ``query``, across all datasets unless ``dataset_id`` is given."""
    vector = embeddings.embed([query], kind="query")[0]
    model = embeddings.model_name()
    if storage._postgres_enabled():
        literal = _vector_literal(vector)
        sql = """SELECT c.id, c.dataset_id, d.name, c.source_type, c.source_id, c.title, c.content,
                        1 - (c.embedding <=> %s::vector) AS score
                 FROM insightforge_chunks c JOIN insightforge_datasets d ON d.id = c.dataset_id
                 WHERE c.embedding_model = %s"""
        params: list = [literal, model]
        if dataset_id:
            sql += " AND c.dataset_id = %s"
            params.append(storage._safe_id(dataset_id))
        sql += " ORDER BY c.embedding <=> %s::vector LIMIT %s"
        params += [literal, k]
        with storage._connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        hits = [{"id": r[0], "dataset_id": r[1].strip(), "dataset_name": r[2], "source_type": r[3], "source_id": r[4],
                 "title": r[5], "content": r[6], "score": round(float(r[7]), 4)} for r in rows]
    else:
        ids = [storage._safe_id(dataset_id)] if dataset_id else [d["id"] for d in storage.list_datasets()]
        hits = []
        for ds_id in ids:
            chunks = [c for c in _read_file_chunks(ds_id) if c["embedding_model"] == model]
            if not chunks:
                continue
            name = storage.load_metadata(ds_id)["name"]
            scores = np.asarray([c["embedding"] for c in chunks], dtype=np.float32) @ vector
            hits += [{"id": c["id"], "dataset_id": ds_id, "dataset_name": name, "source_type": c["source_type"],
                      "source_id": c["source_id"], "title": c["title"], "content": c["content"],
                      "score": round(float(s), 4)} for c, s in zip(chunks, scores)]
        hits = sorted(hits, key=lambda h: h["score"], reverse=True)[:k]
    cutoff = embeddings.default_min_score() if min_score is None else min_score
    return [h for h in hits if h["score"] >= cutoff]


def reindex_all() -> dict:
    """Rebuild profile chunks and re-embed notes with the current model.

    Needed after switching EMBEDDING_MODEL, and for datasets uploaded before
    notes and search existed.
    """
    model = embeddings.model_name()
    total = 0
    for ds in storage.list_datasets():
        total += index_profile(ds["id"], ds["name"], storage.load_dataframe(ds["id"]))
        if storage._postgres_enabled():
            with storage._connection() as conn:
                notes = conn.execute("SELECT id, title, content FROM insightforge_chunks WHERE dataset_id = %s AND source_type = 'note'",
                                     (ds["id"],)).fetchall()
            vectors = embeddings.embed([f"{title}\n{content}" for _, title, content in notes])
            with storage._connection() as conn, conn.cursor() as cursor:
                cursor.executemany("UPDATE insightforge_chunks SET embedding = %s::vector, embedding_model = %s WHERE id = %s",
                                   [(_vector_literal(v), model, chunk_id) for (chunk_id, _, _), v in zip(notes, vectors)])
        else:
            chunks = _read_file_chunks(ds["id"])
            notes = [c for c in chunks if c["source_type"] == "note"]
            for c, v in zip(notes, embeddings.embed([f"{c['title']}\n{c['content']}" for c in notes])):
                c["embedding"] = [round(float(x), 6) for x in v]
                c["embedding_model"] = model
            if notes:
                _write_file_chunks(ds["id"], chunks)
        total += len(notes)
    return {"chunks": total, "embedding_model": model}
