"""Retrieve stage-specific evidence and an approved upstream baseline."""

import asyncio
import logging
import math

from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, AsyncSession

from ...db.models import KnowledgeChunk, KnowledgeDocument
from ...knowledge_base.core.embeddings import EmbeddingService
from ...logs.exceptions import ValidationError
from ._shared import DocType, evidence_filters, evidence_record, load_baseline, resolve_project

logger = logging.getLogger("trackspace.mcp.retriever")


class RetrieverTool:
    def __init__(self, sessions: async_sessionmaker[AsyncSession], organization_id: int):
        self.sessions = sessions
        self.organization_id = organization_id
        self._embedder: EmbeddingService | None = None
        self._lock = asyncio.Lock()

    async def _embed(self, query: str) -> list[float]:
        # Reuse a single model and serialize access to its synchronous encoder.
        async with self._lock:
            if self._embedder is None:
                self._embedder = await asyncio.to_thread(EmbeddingService)
            return (await asyncio.to_thread(self._embedder.embed_texts, [query]))[0]

    async def retrieve_context(
        self, doc_type: DocType, project_code: str, query: str, top_k: int = 6,
        upstream_version_id: int | None = None, include_synthetic: bool = True,
        min_similarity: float | None = None,
    ) -> dict:
        """Return evidence with citation IDs and the approved immediate predecessor."""
        if not query.strip() or type(top_k) is not int or not 1 <= top_k <= 12:
            raise ValidationError("Use a non-empty focused query and top_k between 1 and 12.")
        if min_similarity is not None and (
            not math.isfinite(min_similarity) or not -1 <= min_similarity <= 1
        ):
            raise ValidationError("min_similarity must be between -1 and 1.")

        async with self.sessions() as session:
            scope = await resolve_project(session, self.organization_id, project_code)
            baseline = await load_baseline(
                session, scope, doc_type, upstream_version_id, require_pinned=False,
            )

        vector = await self._embed(query)
        distance = KnowledgeChunk.embedding.cosine_distance(vector)
        stmt = (
            select(KnowledgeChunk, KnowledgeDocument, distance.label("distance"))
            .join(KnowledgeDocument, KnowledgeChunk.document_id == KnowledgeDocument.id)
            .where(*evidence_filters(scope, doc_type, include_synthetic))
            .order_by(distance.asc(), KnowledgeChunk.id.asc())
            .limit(top_k)
        )
        if min_similarity is not None:
            stmt = stmt.where(distance <= 1.0 - min_similarity)

        async with self.sessions() as session:
            rows = (await session.execute(stmt)).all()

        chunks = [
            {**evidence_record(chunk, doc), "cosine_distance": float(score),
             "similarity": 1.0 - float(score)}
            for chunk, doc, score in rows
            if score is not None and math.isfinite(float(score))
        ]
        logger.info("Retrieved %d chunks for %s.", len(chunks), doc_type)
        return {
            "doc_type": doc_type,
            "project_code": scope.code,
            "module": scope.module,
            "upstream_document": baseline,
            "chunks": chunks,
            "count": len(chunks),
            "notice": "Synthetic sources are examples, not authoritative regulatory evidence.",
        }
