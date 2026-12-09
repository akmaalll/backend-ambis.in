"""add book-only concepts and full-text search on curriculum_chunks

Revision ID: f5b9d2e7a4c1
Revises: d4f1a8c2b603
Create Date: 2026-12-08

1. Two concepts for textbook sections 1.6 (multiplication/division of fractions) and
   1.7 (positive integer powers). They have no exercises, so the Learning Path (which lists
   only concepts that own exercises) does not show them; they exist so book chunks can carry
   a valid concept_id.
2. curriculum_chunks.content_tsv: generated tsvector (Indonesian config) + GIN index, the
   keyword-search path that needs no embedding model.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "f5b9d2e7a4c1"
down_revision: Union[str, None] = "d4f1a8c2b603"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

UNIT_PECAHAN = "00000000-0000-0000-0000-000000000101"
CONCEPT_PERKALIAN = "00000000-0000-0000-0000-000000000204"
CONCEPT_BERPANGKAT = "00000000-0000-0000-0000-000000000205"


def upgrade() -> None:
    op.execute(
        sa.text(
            f"""
            insert into concepts (id, unit_id, code, name, description, position) values
              ('{CONCEPT_PERKALIAN}', '{UNIT_PECAHAN}', 'MTK.PECAHAN.PERKALIAN_PEMBAGIAN',
               'Perkalian dan Pembagian Pecahan',
               'Materi buku 1.6; hanya sebagai rujukan RAG, belum punya soal latihan.', 4),
              ('{CONCEPT_BERPANGKAT}', '{UNIT_PECAHAN}', 'MTK.BILANGAN.BERPANGKAT',
               'Bilangan Berpangkat Bulat Positif',
               'Materi buku 1.7; hanya sebagai rujukan RAG, belum punya soal latihan.', 5)
            on conflict (id) do nothing
            """
        )
    )
    op.execute(
        sa.text(
            """
            alter table curriculum_chunks
              add column if not exists content_tsv tsvector
              generated always as (to_tsvector('indonesian', content)) stored
            """
        )
    )
    op.execute(
        sa.text(
            "create index if not exists curriculum_chunks_content_tsv_idx "
            "on curriculum_chunks using gin (content_tsv)"
        )
    )


def downgrade() -> None:
    op.execute(sa.text("drop index if exists curriculum_chunks_content_tsv_idx"))
    op.execute(sa.text("alter table curriculum_chunks drop column if exists content_tsv"))
    op.execute(
        sa.text(
            f"delete from concepts where id in ('{CONCEPT_PERKALIAN}', '{CONCEPT_BERPANGKAT}')"
        )
    )
