import logging
import re
from dataclasses import dataclass
from uuid import UUID

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.embedding import SPACE_COLUMN, EmbeddingRouter
from app.core.llm_client import LLMClient

logger = logging.getLogger(__name__)

_WORD = re.compile(r"\w+")
# Question words and glue words that match almost every textbook chunk and drown the real terms.
_STOPWORDS = frozenset(
    "bagaimana bagaimanakah apa apakah siapa kenapa mengapa berapa cara itu ini yang dan atau dengan "
    "dari untuk ada bisa dapat sudah belum aku saya kamu kalian adalah jadi lalu kalau jika maka agar "
    "supaya tentang pada dalam oleh akan telah sama bukan tidak ceritakan tunjukkan langkah benar".split()
)


@dataclass
class RetrievedChunk:
    id: UUID
    concept_id: UUID
    content: str
    similarity: float
    metadata: dict


class CurriculumRetriever:
    """Retrieves relevant curriculum knowledge chunks from PostgreSQL using pgvector HNSW."""

    def __init__(self, db: AsyncSession, llm_client: LLMClient):
        self.db = db
        self.llm_client = llm_client
        self.router = EmbeddingRouter.from_settings(llm_client)

    async def search(self, query: str, top_k: int = 2, threshold: float | None = None) -> list[RetrievedChunk]:
        """Search curriculum_chunks table using cosine similarity against the query embedding."""
        if not query or not query.strip():
            return []

        try:
            space, vectors = await self.router.embed([query.strip()], kind="query")
        except Exception as exc:
            logger.warning("embedding unavailable (%s); falling back to keyword search", exc)
            return await self._keyword_search(query, top_k)

        try:
            if not vectors:
                return []
            column = SPACE_COLUMN[space]  # fixed whitelist, never user input
            if threshold is None:
                threshold = settings.retrieval_threshold_local if space == "local" else settings.retrieval_threshold_gemini

            vec_literal = "[" + ",".join(str(x) for x in vectors[0]) + "]"

            sql = f"""
                SELECT id, concept_id, content, metadata,
                       round((1 - ({column} <=> CAST(:vec AS vector)))::numeric, 4) as similarity
                FROM curriculum_chunks
                WHERE {column} IS NOT NULL
                ORDER BY {column} <=> CAST(:vec AS vector)
                LIMIT :limit;
            """
            result = await self.db.execute(
                sa.text(sql),
                {"vec": vec_literal, "limit": top_k},
            )
            rows = result.fetchall()

            chunks: list[RetrievedChunk] = []
            for row in rows:
                sim = float(row.similarity)
                if sim >= threshold:
                    chunks.append(
                        RetrievedChunk(
                            id=row.id,
                            concept_id=row.concept_id,
                            content=row.content,
                            similarity=sim,
                            metadata=row.metadata if isinstance(row.metadata, dict) else {},
                        )
                    )
            return chunks
        except Exception as exc:
            logger.warning("CurriculumRetriever search failed gracefully: %s", exc)
            return []

    async def _keyword_search(self, query: str, top_k: int, threshold: float | None = None) -> list[RetrievedChunk]:
        """Full-text fallback (no embedding model): any query word may match (OR), ranked by ts_rank_cd."""
        terms = sorted({w.lower() for w in _WORD.findall(query) if len(w) >= 2 and w.lower() not in _STOPWORDS})
        if not terms:
            return []
        if threshold is None:
            threshold = settings.retrieval_threshold_keyword
        try:
            result = await self.db.execute(
                sa.text(
                    """
                    SELECT id, concept_id, content, metadata,
                           round(ts_rank_cd(content_tsv, q)::numeric, 4) AS similarity
                    FROM curriculum_chunks, to_tsquery('indonesian', :tsq) AS q
                    WHERE content_tsv @@ q
                    ORDER BY similarity DESC
                    LIMIT :limit
                    """
                ),
                {"tsq": " | ".join(terms), "limit": top_k},
            )
            return [
                RetrievedChunk(
                    id=row.id,
                    concept_id=row.concept_id,
                    content=row.content,
                    similarity=float(row.similarity),
                    metadata=row.metadata if isinstance(row.metadata, dict) else {},
                )
                for row in result.fetchall()
                if float(row.similarity) >= threshold
            ]
        except Exception as exc:
            logger.warning("keyword search failed gracefully: %s", exc)
            return []
