"""Persist source metadata, chunks and vectors in PostgreSQL + pgvector.

Storage only: semantic retrieval belongs in the separate MCP tool layer.
"""

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import IntegrityError, OperationalError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ...db.models import (
    EMBEDDING_DIM as DATABASE_EMBEDDING_DIM,
    KnowledgeChunk,
    KnowledgeDocument,
    Organization,
)
from ...logs.exceptions import (
    ConfigurationError,
    DatabaseConnectionError,
    InternalServerError,
    ValidationError,
)
from .chunking import TextChunk
from .embeddings import EMBEDDING_DIM, EMBEDDING_MODEL, validate_embeddings


logger = logging.getLogger("trackspace.knowledge_base.vector_store")


@dataclass(frozen=True)
class KnowledgeDocumentMetadata:
    """Metadata matching the revised TRACKSPACE knowledge_documents table."""

    source_code: str
    title: str
    category: str
    module: str
    organization_id: int | None
    synthetic: bool
    version: str = "1.0"
    regulatory_basis: list[dict] = field(default_factory=list)


def _validate_metadata(metadata: KnowledgeDocumentMetadata) -> None:
    for name, max_length in (
        ("source_code", 80),
        ("title", 200),
        ("category", 40),
        ("module", 60),
        ("version", 20),
    ):
        value = getattr(metadata, name)

        if not isinstance(value, str) or not value.strip():
            raise ValidationError(f"{name} is required.")

        if value != value.strip() or len(value) > max_length:
            raise ValidationError(
                f"{name} must be trimmed and at most {max_length} characters."
            )

    if type(metadata.synthetic) is not bool:
        raise ValidationError("synthetic must be a boolean.")

    org_id = metadata.organization_id
    if org_id is not None and (type(org_id) is not int or org_id < 1):
        raise ValidationError("organization_id must be a positive integer or None.")

    if not isinstance(metadata.regulatory_basis, list) or not all(
        isinstance(item, dict) for item in metadata.regulatory_basis
    ):
        raise ValidationError("regulatory_basis must be a list of dictionaries.")

    try:
        json.dumps(metadata.regulatory_basis, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValidationError("regulatory_basis must contain valid JSON.") from exc


async def store_document(
    session_factory: async_sessionmaker[AsyncSession],
    metadata: KnowledgeDocumentMetadata,
    chunks: Sequence[TextChunk],
    embeddings: Sequence[Sequence[float]],
) -> int:
    """Insert a document and all its embedded chunks atomically.

    Return the new knowledge_documents.id after a successful commit.
    Source codes are globally unique under the current database schema.
    Existing documents are never overwritten. Use a distinct source code
    for a new version. Authorization is the caller's responsibility;
    organization_id=None represents intentionally shared reference material.
    """
    _validate_metadata(metadata)

    if EMBEDDING_DIM != DATABASE_EMBEDDING_DIM:
        raise ConfigurationError("Embedding dimension does not match the database.")

    if not chunks:
        raise ValidationError("At least one chunk is required.")

    for index, chunk in enumerate(chunks):
        if chunk.chunk_index != index:
            raise ValidationError("Chunk indexes must be consecutive from zero.")
        if chunk.page_number < 1 or not chunk.content.strip() or chunk.token_count < 1:
            raise ValidationError("Chunk page, text or token count is invalid.")

    vectors = validate_embeddings(embeddings, expected_count=len(chunks))

    try:
        async with session_factory.begin() as session:
            if metadata.organization_id is not None:
                organization = await session.get(
                    Organization, metadata.organization_id
                )
                if organization is None:
                    raise ValidationError("Organization does not exist.")

            # The unique constraint is authoritative, even if two requests
            # try to insert the same source code concurrently.
            statement = (
                insert(KnowledgeDocument)
                .values(
                    source_code=metadata.source_code,
                    title=metadata.title,
                    category=metadata.category,
                    module=metadata.module,
                    organization_id=metadata.organization_id,
                    version=metadata.version,
                    synthetic=metadata.synthetic,
                    regulatory_basis=metadata.regulatory_basis,
                    embedding_model=EMBEDDING_MODEL,
                    embedding_normalized=True,
                )
                .on_conflict_do_nothing(
                    index_elements=[KnowledgeDocument.source_code]
                )
                .returning(KnowledgeDocument.id)
            )

            result = await session.execute(statement)
            document_id = result.scalar_one_or_none()

            if document_id is None:
                raise ValidationError("A document with this source code already exists.")

            session.add_all(
                [
                    KnowledgeChunk(
                        document_id=document_id,
                        chunk_index=chunk.chunk_index,
                        # Current schema has no dedicated PDF page field.
                        section_title=f"Page {chunk.page_number}",
                        content=chunk.content,
                        embedding=vector,
                    )
                    for chunk, vector in zip(chunks, vectors, strict=True)
                ]
            )
            # Flush and commit occur inside the context; any exception rolls
            # back the new document and its chunks together.

    except IntegrityError as exc:
        logger.error("Knowledge document storage violated database constraints.")
        raise ValidationError("Knowledge document violates database constraints.") from exc
    except OperationalError as exc:
        logger.error("Knowledge database operation failed (%s).", type(exc).__name__)
        raise DatabaseConnectionError("Knowledge database is unavailable.") from exc
    except SQLAlchemyError as exc:
        logger.error("Knowledge document storage failed (%s).", type(exc).__name__)
        raise InternalServerError("Knowledge document storage failed.") from exc

    logger.info("Stored knowledge document %d with %d chunks.", document_id, len(chunks))
    return document_id
