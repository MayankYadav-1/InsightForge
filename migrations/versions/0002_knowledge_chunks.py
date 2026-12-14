"""Add pgvector chunk store for notes and dataset profiles."""
from alembic import op

revision = "0002_knowledge_chunks"
down_revision = "0001_initial_catalog"
branch_labels = None
depends_on = None


def upgrade():
    # Needs the pgvector extension in the server image (docker-compose uses pgvector/pgvector).
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("""
        CREATE TABLE IF NOT EXISTS insightforge_chunks (
            id CHAR(32) PRIMARY KEY,
            dataset_id CHAR(32) NOT NULL REFERENCES insightforge_datasets(id) ON DELETE CASCADE,
            source_type TEXT NOT NULL CHECK (source_type IN ('dataset', 'column', 'note')),
            source_id TEXT NOT NULL,
            title TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            content TEXT NOT NULL,
            embedding vector(768) NOT NULL,
            embedding_model TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL
        )""")
    op.execute("CREATE INDEX IF NOT EXISTS insightforge_chunks_dataset_idx ON insightforge_chunks (dataset_id, source_type)")
    op.execute("CREATE INDEX IF NOT EXISTS insightforge_chunks_embedding_idx ON insightforge_chunks USING hnsw (embedding vector_cosine_ops)")


def downgrade():
    op.execute("DROP TABLE IF EXISTS insightforge_chunks")
