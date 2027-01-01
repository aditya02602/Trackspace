"""Structural and deterministic cross-document checks, not LLM judgment."""

import logging
import re
from collections import Counter

from sqlalchemy.ext.asyncio import async_sessionmaker, AsyncSession

from ...logs.exceptions import ValidationError
from ._shared import (
    DocType, baseline_reference, load_baseline, load_evidence,
    resolve_project, schema_issues,
)

logger = logging.getLogger("trackspace.mcp.validator")


def issue(code: str, message: str, path: str = "$", severity: str = "BLOCKER") -> dict:
    return {"code": code, "message": message, "path": path, "severity": severity}


def result(schema_valid: bool, issues: list[dict], *, deterministic_checked: bool) -> dict:
    blockers = sum(item["severity"] == "BLOCKER" for item in issues)
    return {
        "schema_valid": schema_valid,
        "deterministic_checked": deterministic_checked,
        "deterministic_valid": schema_valid and deterministic_checked and blockers == 0,
        "blocking_issues": blockers,
        "warnings": sum(item["severity"] == "WARNING" for item in issues),
        "issues": issues,
        "semantic_validation_required": True,
        "human_approval_required": True,
    }


def validate_payload(
    doc_type: DocType, project_code: str, target_version: int,
    project_description: str, document: dict,
    baseline: dict | None, evidence: list[dict],
) -> dict:
    """Validate against server-resolved context without mutating or storing the draft."""
    structural = schema_issues(doc_type, document)
    if structural:
        return result(False, structural, deterministic_checked=False)

    issues: list[dict] = []
    for field, expected in (
        ("project_code", project_code), ("version", target_version),
        ("doc_type", doc_type), ("status", "DRAFT"),
    ):
        if document[field] != expected:
            issues.append(issue("METADATA_MISMATCH", f"{field} does not match the requested draft.", f"$.{field}"))

    if document.get("upstream_document") != baseline_reference(baseline):
        issues.append(issue("BASELINE_MISMATCH", "Upstream document is not the pinned approved baseline.", "$.upstream_document"))

    upstream = {r["requirement_code"]: r for r in baseline["requirements"]} if baseline else {}
    sources = {entry["knowledge_chunk_id"]: entry for entry in evidence}
    requirements = document["requirements"]
    codes = [r["requirement_code"] for r in requirements]
    duplicate_codes = sorted(code for code, count in Counter(codes).items() if count > 1)
    for code in duplicate_codes:
        issues.append(issue("DUPLICATE_REQUIREMENT", f"Duplicate requirement code: {code}.", "$.requirements"))

    prefix = f"{doc_type}-{project_code}-"
    covered = set()

    for index, req in enumerate(requirements):
        path = f"$.requirements[{index}]"
        code = req["requirement_code"]
        suffix = code[len(prefix):]
        if not code.startswith(prefix) or not re.fullmatch(r"[0-9]{3,}", suffix) or not any(c != "0" for c in suffix):
            issues.append(issue("INVALID_PROJECT_CODE", "Requirement code must use this project and a positive sequence number.", path + ".requirement_code"))

        for parent_index, parent in enumerate(req["parent_ids"]):
            parent_path = f"{path}.parent_ids[{parent_index}]"
            if parent not in upstream:
                issues.append(issue("UNKNOWN_PARENT", f"{parent} does not exist in the pinned approved baseline.", parent_path))
            else:
                covered.add(parent)
                if upstream[parent].get("priority") == "M" and req["priority"] != "M":
                    issues.append(issue("PRIORITY_DOWNGRADE", f"Mandatory parent {parent} cannot be downgraded.", path + ".priority"))

        for source_index, source in enumerate(req["sources"]):
            source_path = f"{path}.sources[{source_index}]"
            if source["source_type"] == "PROJECT_INPUT":
                if source["excerpt"] not in project_description:
                    issues.append(issue("INPUT_EXCERPT_MISMATCH", "The excerpt is not present in the supplied project input.", source_path))
                continue

            retrieved = sources.get(source["knowledge_chunk_id"])
            if retrieved is None or retrieved["knowledge_document_id"] != source["knowledge_document_id"]:
                issues.append(issue("INVALID_CITATION", "Citation is absent from the permitted evidence set or uses a mismatched document ID.", source_path))
                continue
            if source["excerpt"] not in retrieved["content"]:
                issues.append(issue("EVIDENCE_EXCERPT_MISMATCH", "The cited excerpt is not present in the stored chunk.", source_path))
            if retrieved["synthetic"]:
                issues.append(issue("SYNTHETIC_EVIDENCE", "Synthetic evidence is an example, not proof of regulatory compliance.", source_path, "WARNING"))

        if req["assumptions"]:
            issues.append(issue("UNVERIFIED_ASSUMPTIONS", "Requirement assumptions need human review.", path + ".assumptions", "WARNING"))

    for code in sorted(set(upstream) - covered):
        issues.append(issue("MISSING_UPSTREAM_COVERAGE", f"No requirement maps to upstream requirement {code}.", "$.requirements"))

    if upstream and any(r.get("priority") is None for r in upstream.values()):
        issues.append(issue("UPSTREAM_PRIORITY_UNKNOWN", "One or more baseline priorities were not available in stored structured content.", "$.upstream_document", "WARNING"))

    valid_related_codes = set(codes) | set(upstream)
    for index, gap in enumerate(document["gaps"]):
        path = f"$.gaps[{index}]"
        for code in gap["related_requirement_codes"]:
            if code not in valid_related_codes:
                issues.append(issue("UNKNOWN_GAP_REFERENCE", f"Gap references unknown requirement {code}.", path))
        issues.append(issue("REPORTED_" + gap["category"], gap["issue"], path, gap["severity"]))

    return result(True, issues, deterministic_checked=True)


class ValidatorTool:
    def __init__(self, sessions: async_sessionmaker[AsyncSession], organization_id: int):
        self.sessions = sessions
        self.organization_id = organization_id

    async def validate_document(
        self, doc_type: DocType, project_code: str, target_version: int,
        project_description: str, document: dict, evidence_chunk_ids: list[int],
        upstream_version_id: int | None = None, include_synthetic: bool = True,
    ) -> dict:
        """Validate a draft with real approved parent rows and stored evidence."""
        if type(target_version) is not int or target_version < 1 or not project_description.strip():
            raise ValidationError("A positive target version and project description are required.")

        structural = schema_issues(doc_type, document)
        if structural:
            return result(False, structural, deterministic_checked=False)

        async with self.sessions() as session:
            scope = await resolve_project(session, self.organization_id, project_code)
            try:
                baseline = await load_baseline(
                    session, scope, doc_type, upstream_version_id, require_pinned=True,
                )
                evidence = await load_evidence(
                    session, scope, doc_type, evidence_chunk_ids, include_synthetic,
                )
            except ValidationError as exc:
                return result(True, [issue("CONTEXT_INVALID", exc.message)], deterministic_checked=False)

        checked = validate_payload(
            doc_type, scope.code, target_version, project_description,
            document, baseline, evidence,
        )
        logger.info("Validated %s; blocking issues=%d.", doc_type, checked["blocking_issues"])
        return checked
