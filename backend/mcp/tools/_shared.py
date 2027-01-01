"""Shared read-only database access and schema helpers (not MCP tools)."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from jsonschema import Draft202012Validator
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from ...db.models import (
    Approval, Document, DocumentVersion, KnowledgeChunk, KnowledgeDocument,
    Project, Requirement, User,
)
from ...knowledge_base.core.embeddings import EMBEDDING_MODEL
from ...logs.exceptions import ConfigurationError, ValidationError

DocType = Literal["URS", "FRS", "DSD"]
PARENT_STAGE = {"URS": None, "FRS": "URS", "DSD": "FRS"}
SCHEMA_DIR = Path(__file__).resolve().parents[2] / "schemas"
MAX_EVIDENCE_IDS = 32


@dataclass(frozen=True)
class ProjectScope:
    id: int
    code: str
    organization_id: int
    module: str


async def resolve_project(
    session: AsyncSession, organization_id: int, project_code: str
) -> ProjectScope:
    project = (await session.execute(
        select(Project).where(
            Project.organization_id == organization_id,
            Project.code == project_code,
        )
    )).scalar_one_or_none()
    if project is None:
        raise ValidationError("Project not found in the configured organization.")
    return ProjectScope(project.id, project.code, project.organization_id, project.qms_module)


def evidence_filters(scope: ProjectScope, doc_type: DocType, include_synthetic: bool):
    if doc_type not in PARENT_STAGE:
        raise ValidationError("Unsupported document type.")
    categories = [f"{doc_type}_REFERENCE", "SOP", "FDA_GUIDANCE", "REGULATORY_GUIDANCE"]
    if doc_type != "URS":
        categories.append("TEST_REFERENCE")
    filters = [
        or_(KnowledgeDocument.organization_id == scope.organization_id,
            KnowledgeDocument.organization_id.is_(None)),
        KnowledgeDocument.module.in_([scope.module, "General", "GLOBAL", "ALL"]),
        KnowledgeDocument.category.in_(categories),
        KnowledgeDocument.embedding_model == EMBEDDING_MODEL,
        KnowledgeDocument.embedding_normalized.is_(True),
        KnowledgeChunk.embedding.is_not(None),
    ]
    if not include_synthetic:
        filters.append(KnowledgeDocument.synthetic.is_(False))
    return filters


def evidence_record(chunk: KnowledgeChunk, doc: KnowledgeDocument) -> dict:
    return {
        "knowledge_document_id": doc.id,
        "knowledge_chunk_id": chunk.id,
        "source_code": doc.source_code,
        "title": doc.title,
        "category": doc.category,
        "module": doc.module,
        "version": doc.version,
        "synthetic": doc.synthetic,
        "section_title": chunk.section_title,
        "content": chunk.content,
        "regulatory_basis": doc.regulatory_basis,
    }


async def load_evidence(
    session: AsyncSession, scope: ProjectScope, doc_type: DocType,
    chunk_ids: list[int], include_synthetic: bool,
) -> list[dict]:
    """Reload selected evidence from the DB; do not trust agent-provided text."""
    if len(chunk_ids) > MAX_EVIDENCE_IDS or any(type(i) is not int or i < 1 for i in chunk_ids):
        raise ValidationError("Provide at most 32 positive knowledge chunk IDs.")
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValidationError("Duplicate evidence chunk IDs.")
    if not chunk_ids:
        return []
    result = await session.execute(
        select(KnowledgeChunk, KnowledgeDocument)
        .join(KnowledgeDocument, KnowledgeChunk.document_id == KnowledgeDocument.id)
        .where(KnowledgeChunk.id.in_(chunk_ids), *evidence_filters(scope, doc_type, include_synthetic))
    )
    by_id = {chunk.id: evidence_record(chunk, doc) for chunk, doc in result.all()}
    if set(by_id) != set(chunk_ids):
        raise ValidationError("One or more evidence chunks are missing or outside the permitted scope.")
    return [by_id[i] for i in chunk_ids]


def _approved_priority_map(content: str, requirements: list[Requirement]) -> dict[str, str]:
    """Older seeded versions contain plain text, so their priorities are unknown."""
    try:
        data = json.loads(content)
    except (ValueError, TypeError):
        return {}
    if not isinstance(data, dict) or not isinstance(data.get("requirements"), list):
        return {}
    actual = {req.requirement_code: req.text for req in requirements}
    return {
        item["requirement_code"]: item["priority"]
        for item in data["requirements"]
        if isinstance(item, dict)
        and isinstance(item.get("requirement_code"), str)
        and item["requirement_code"] in actual
        and item.get("text") == actual[item["requirement_code"]]
        and item.get("priority") in ("M", "D")
    }


async def load_baseline(
    session: AsyncSession, scope: ProjectScope, doc_type: DocType,
    upstream_version_id: int | None, *, require_pinned: bool,
) -> dict | None:
    """Load the pinned, approved immediate predecessor; never trust supplied text."""
    if doc_type not in PARENT_STAGE:
        raise ValidationError("Unsupported document type.")
    parent_stage = PARENT_STAGE[doc_type]
    if parent_stage is None:
        if upstream_version_id is not None:
            raise ValidationError("URS must not have an upstream document.")
        return None
    if require_pinned and upstream_version_id is None:
        raise ValidationError("Use the upstream document_version_id returned by retrieval.")
    if upstream_version_id is not None and (type(upstream_version_id) is not int or upstream_version_id < 1):
        raise ValidationError("Invalid upstream document version ID.")
    stmt = (
        select(DocumentVersion)
        .join(Document, DocumentVersion.document_id == Document.id)
        .where(Document.project_id == scope.id, Document.doc_type == parent_stage,
               DocumentVersion.status == "APPROVED")
    )
    if upstream_version_id is None:
        stmt = stmt.where(DocumentVersion.version == Document.current_version)
    else:
        stmt = stmt.where(DocumentVersion.id == upstream_version_id)
    version = (await session.execute(stmt)).scalar_one_or_none()
    if version is None:
        raise ValidationError(f"No eligible approved {parent_stage} baseline exists.")

    decision = (await session.execute(
        select(Approval.decision, User.organization_id)
        .join(User, Approval.reviewer_id == User.id)
        .where(Approval.document_version_id == version.id)
        .order_by(Approval.decided_at.desc(), Approval.id.desc()).limit(1)
    )).first()
    if decision is None or decision[0] != "APPROVED" or decision[1] != scope.organization_id:
        raise ValidationError(f"The selected {parent_stage} baseline lacks a valid latest approval.")

    requirements = list((await session.execute(
        select(Requirement).where(
            Requirement.project_id == scope.id,
            Requirement.document_version_id == version.id,
            Requirement.stage == parent_stage,
        ).order_by(Requirement.requirement_code)
    )).scalars().all())
    if not requirements or any(r.status != "APPROVED" for r in requirements):
        raise ValidationError("Approved baseline has missing or unapproved requirement records.")

    priorities = _approved_priority_map(version.content, requirements)
    return {
        "doc_type": parent_stage,
        "document_version_id": version.id,
        "version": version.version,
        "requirements": [
            {"requirement_code": r.requirement_code, "text": r.text,
             "priority": priorities.get(r.requirement_code)}
            for r in requirements
        ],
    }


def baseline_reference(baseline: dict | None) -> dict | None:
    if baseline is None:
        return None
    return {k: baseline[k] for k in ("doc_type", "document_version_id", "version")}


@lru_cache(maxsize=3)
def schema_validator(doc_type: DocType) -> Draft202012Validator:
    if doc_type not in PARENT_STAGE:
        raise ValidationError("Unsupported document type.")
    try:
        schema = json.loads((SCHEMA_DIR / f"{doc_type.lower()}.schema.json").read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
    except Exception as exc:
        raise ConfigurationError(f"Invalid or missing {doc_type} JSON Schema.") from exc
    return Draft202012Validator(schema)


def schema_issues(doc_type: DocType, document: dict) -> list[dict]:
    errors = sorted(
        schema_validator(doc_type).iter_errors(document),
        key=lambda err: (err.json_path, err.message),
    )
    return [
        {"code": "SCHEMA_INVALID", "severity": "BLOCKER", "path": err.json_path,
         "message": err.message}
        for err in errors
    ]
