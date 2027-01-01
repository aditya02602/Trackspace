"""Local TRACKSPACE MCP server. Run from root: python -m backend.mcp.server."""

import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from fastmcp import FastMCP
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from ..db.connection import make_engine, make_session_factory
from ..logs.exceptions import ConfigurationError, TrackSpaceError
from ..logs.logging_config import setup_logger
from .tools._shared import DocType
from .tools.generator_tool import GeneratorTool
from .tools.retriever_tool import RetrieverTool
from .tools.validator_tool import ValidatorTool

logger = logging.getLogger("trackspace.mcp.server")


@dataclass
class Services:
    retriever: RetrieverTool
    generator: GeneratorTool
    validator: ValidatorTool


def create_server() -> FastMCP:
    services: Services | None = None

    @asynccontextmanager
    async def lifespan(_server):
        nonlocal services
        load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
        setup_logger()
        try:
            organization_id = int(os.environ.get("TRACKSPACE_ORGANIZATION_ID", ""))
            if organization_id < 1:
                raise ValueError
        except ValueError as exc:
            raise ConfigurationError("Set TRACKSPACE_ORGANIZATION_ID to your local organization ID.") from exc

        engine = make_engine()
        try:
            async with engine.connect() as connection:
                await connection.execute(text("SELECT 1"))
            sessions = make_session_factory(engine)
            services = Services(
                RetrieverTool(sessions, organization_id),
                GeneratorTool(sessions, organization_id),
                ValidatorTool(sessions, organization_id),
            )
            logger.info("TRACKSPACE MCP services initialized.")
            yield {}
        finally:
            services = None
            await engine.dispose()
            logger.info("TRACKSPACE MCP services stopped.")

    mcp = FastMCP("TRACKSPACE", lifespan=lifespan)

    def get_services() -> Services:
        if services is None:
            raise ConfigurationError("MCP services are not initialized.")
        return services

    async def invoke(operation, **kwargs) -> dict:
        try:
            return await operation(**kwargs)
        except TrackSpaceError as exc:
            logger.warning("MCP operation failed: %s.", exc.error_code)
            raise ValueError(str(exc)) from None
        except SQLAlchemyError as exc:
            logger.error("MCP database operation failed (%s).", type(exc).__name__)
            raise RuntimeError("[INT_001] Knowledge database operation failed.") from None

    @mcp.tool
    async def retrieve_context(
        doc_type: DocType, project_code: str, query: str, top_k: int = 6,
        upstream_version_id: int | None = None, include_synthetic: bool = True,
        min_similarity: float | None = None,
    ) -> dict:
        """Get scoped knowledge chunks with citation IDs for URS, FRS or DSD.

        Use short focused queries (embedding token limit applies). For FRS/DSD,
        returns the approved predecessor; pass its document_version_id to
        generation and validation. Synthetic sources are examples only.
        """
        return await invoke(
            get_services().retriever.retrieve_context,
            doc_type=doc_type, project_code=project_code, query=query, top_k=top_k,
            upstream_version_id=upstream_version_id, include_synthetic=include_synthetic,
            min_similarity=min_similarity,
        )

    @mcp.tool
    async def generate_document(
        doc_type: DocType, project_code: str, title: str, target_version: int,
        project_description: str, evidence_chunk_ids: list[int],
        upstream_version_id: int | None = None, include_synthetic: bool = True,
    ) -> dict:
        """Generate structured DRAFT JSON from supplied input and retrieved chunk IDs.

        FRS/DSD must receive the pinned approved baseline ID from retrieval.
        Returns the draft and schema issues. Does not save or approve anything.
        """
        return await invoke(
            get_services().generator.generate_document,
            doc_type=doc_type, project_code=project_code, title=title,
            target_version=target_version, project_description=project_description,
            evidence_chunk_ids=evidence_chunk_ids, upstream_version_id=upstream_version_id,
            include_synthetic=include_synthetic,
        )

    @mcp.tool
    async def validate_document(
        doc_type: DocType, project_code: str, target_version: int,
        project_description: str, document: dict, evidence_chunk_ids: list[int],
        upstream_version_id: int | None = None, include_synthetic: bool = True,
    ) -> dict:
        """Check JSON Schema, IDs, approved baseline, coverage and exact citations.

        Reuse the same input, evidence IDs and pinned baseline used for generation.
        Semantic validation and human approval remain separate mandatory steps.
        """
        return await invoke(
            get_services().validator.validate_document,
            doc_type=doc_type, project_code=project_code, target_version=target_version,
            project_description=project_description, document=document,
            evidence_chunk_ids=evidence_chunk_ids, upstream_version_id=upstream_version_id,
            include_synthetic=include_synthetic,
        )

    return mcp


mcp = create_server()

if __name__ == "__main__":
    # Local single-organization development only. Do not expose this
    # unauthenticated server on a network interface.
    mcp.run(transport="http", host="127.0.0.1", port=8000, path="/mcp")
