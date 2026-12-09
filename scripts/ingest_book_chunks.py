"""Load textbook chunks (chunks_buku.json) into curriculum_chunks.

The JSON is produced outside this repo by rag-experiment/ekspor_chunk.py. It holds copyrighted
textbook text, so it is never committed. Vectors are NOT computed here: run
`python -m scripts.backfill_embeddings` (and `--space local`) afterwards.

Idempotent: chunk ids are uuid5(namespace, "<source>:<seq>"), so re-running updates rows in
place. A row whose text changed gets its vectors reset to NULL so backfill recomputes them.

Safety: refuses a non-local DATABASE_URL unless --allow-shared is passed, so the shared
Supabase DB is never written by accident.

Usage:
    python -m scripts.ingest_book_chunks --file ../rag-experiment/chunks_buku.json --dry-run
    python -m scripts.ingest_book_chunks --file ../rag-experiment/chunks_buku.json
"""
import argparse
import asyncio
import json
import uuid
from pathlib import Path
from urllib.parse import urlparse

import sqlalchemy as sa

from app.core.config import settings
from app.core.database import async_session_factory

SOURCE = "buku_kemdikbud_kelas7_bab1"
_NAMESPACE = uuid.UUID("6f1c0a52-3a8e-4f0b-9d51-2b7a5c1d9e40")
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}

_UPSERT_SQL = """
INSERT INTO curriculum_chunks (id, concept_id, content, metadata)
VALUES (:id, (SELECT id FROM concepts WHERE code = :code), :content, CAST(:metadata AS jsonb))
ON CONFLICT (id) DO UPDATE SET
    concept_id = EXCLUDED.concept_id,
    metadata = EXCLUDED.metadata,
    embedding = CASE WHEN curriculum_chunks.content = EXCLUDED.content
                     THEN curriculum_chunks.embedding END,
    embedding_local = CASE WHEN curriculum_chunks.content = EXCLUDED.content
                           THEN curriculum_chunks.embedding_local END,
    content = EXCLUDED.content
"""


def chunk_id(seq: int) -> uuid.UUID:
    return uuid.uuid5(_NAMESPACE, f"{SOURCE}:{seq}")


def _is_local_db() -> bool:
    return (urlparse(settings.database_url).hostname or "") in _LOCAL_HOSTS


def _rows(path: Path) -> list[dict]:
    items = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for it in items:
        metadata = {
            "source": SOURCE,
            "role": "book_excerpt",
            "bagian": it["bagian"],
            "halaman_cetak": it["halaman_cetak"],
            "halaman_pdf": it["halaman_pdf"],
            "needs_embedding": True,
        }
        rows.append(
            {
                "id": chunk_id(it["seq"]),
                "code": it["concept_code"],
                "content": it["content"],
                "metadata": json.dumps(metadata, ensure_ascii=False),
            }
        )
    return rows


async def run(path: Path, dry_run: bool, allow_shared: bool) -> None:
    rows = _rows(path)
    host = urlparse(settings.database_url).hostname
    print(f"{len(rows)} chunk dari {path.name}; DB host: {host}")
    if not _is_local_db() and not allow_shared:
        print("DITOLAK: DATABASE_URL bukan lokal. Pakai --allow-shared hanya atas keputusan eksplisit.")
        return

    async with async_session_factory() as db:
        codes = {r["code"] for r in rows}
        found = {
            row.code
            for row in (
                await db.execute(sa.text("SELECT code FROM concepts WHERE code = ANY(:codes)"), {"codes": list(codes)})
            ).all()
        }
        missing = codes - found
        if missing:
            print(f"BERHENTI: konsep belum ada di DB (jalankan migration): {sorted(missing)}")
            return
        if dry_run:
            print("dry-run: tidak ada yang ditulis.")
            return
        for r in rows:
            await db.execute(sa.text(_UPSERT_SQL), r)
        await db.commit()
        total = (await db.execute(sa.text("SELECT count(*) FROM curriculum_chunks"))).scalar_one()
        book = (
            await db.execute(
                sa.text("SELECT count(*) FROM curriculum_chunks WHERE metadata->>'source' = :s"), {"s": SOURCE}
            )
        ).scalar_one()
        print(f"selesai: {book} chunk buku, {total} chunk total.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-shared", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args.file, args.dry_run, args.allow_shared))


if __name__ == "__main__":
    main()
