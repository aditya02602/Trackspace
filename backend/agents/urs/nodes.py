"""State contracts and explicit LangGraph nodes for the URS pipeline."""

import hashlib
import json
import logging
from datetime import datetime, timezone

from typing import Annotated, Literal
from typing_extensions import NotRequired, TypedDict

from pydantic import BaseModel, ConfigDict, Field, ValidationError as PydanticValidationError, model_validator

from ...logs.exceptions import TrackSpaceError, ValidationError

DocType = Literal["URS"]
WorkflowStatus = Literal[
    "RUNNING", "CHANGES_REQUIRED", "READY_FOR_HUMAN_REVIEW",
    "HUMAN_ACCEPTED", "REJECTED", "FAILED",
]
ReviewAction = Literal["ACCEPT", "REVISE", "REJECT"]
MAX_REVISIONS = 3
REPORTED_GAP_CODES = {
    "REPORTED_MISSING", "REPORTED_AMBIGUOUS", "REPORTED_CONFLICT", "REPORTED_UNSUPPORTED",
}
Query = Annotated[str, Field(min_length=1, max_length=160)]
NonEmptyText = Annotated[str, Field(min_length=1, max_length=2000)]


class URSRequest(BaseModel):
    """Application-owned input. Never let an LLM choose project/version IDs."""

    model_config = ConfigDict(extra="forbid", strict=True)

    doc_type: DocType = "URS"
    project_code: str = Field(min_length=1, max_length=30, pattern=r"^[A-Z0-9]+(?:-[A-Z0-9]+)*$")
    title: str = Field(min_length=1, max_length=200)
    target_version: int = Field(ge=1)
    project_description: str = Field(min_length=1, max_length=20_000)
    upstream_version_id: int | None = Field(default=None, ge=1)
    retrieval_queries: list[Query] = Field(default_factory=list, max_length=4)
    top_k: int = Field(default=6, ge=1, le=8)
    include_synthetic: bool = True

    @model_validator(mode="after")
    def check_request(self):
        if not self.title.strip() or not self.project_description.strip():
            raise ValueError("Title and project description cannot be blank.")
        if self.project_code != self.project_code.strip():
            raise ValueError("Project code cannot contain leading or trailing whitespace.")
        if self.upstream_version_id is not None:
            raise ValueError("URS has no upstream document.")
        if any(not query.strip() for query in self.retrieval_queries):
            raise ValueError("Retrieval queries cannot be blank.")
        if len(self.retrieval_queries) != len(set(self.retrieval_queries)):
            raise ValueError("Retrieval queries must be unique.")
        return self


class URSInput(TypedDict):
    doc_type: DocType
    project_code: str
    title: str
    target_version: int
    project_description: str
    upstream_version_id: NotRequired[int | None]
    retrieval_queries: NotRequired[list[str]]
    top_k: NotRequired[int]
    include_synthetic: NotRequired[bool]


class URSState(URSInput, total=False):
    """Structured workflow state, not an accumulated chat transcript."""

    status: WorkflowStatus
    upstream_document: dict | None
    retrieved_chunks: list[dict]
    evidence_chunk_ids: list[int]
    document: dict
    generation_result: dict
    deterministic_validation: dict
    semantic_review: dict | None
    original_project_description: str
    revision_count: int
    review_request: dict | None
    review_history: list[dict]
    human_decision: dict | None
    error: dict | None


class QueryPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    queries: list[Query] = Field(min_length=1, max_length=4)

    @model_validator(mode="after")
    def check_queries(self):
        if any(not query.strip() for query in self.queries):
            raise ValueError("Query cannot be blank.")
        if len(set(self.queries)) != len(self.queries):
            raise ValueError("Queries must be distinct.")
        return self


class SemanticIssue(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    category: Literal[
        "MISSING", "AMBIGUOUS", "CONFLICT", "UNSUPPORTED",
        "UNTESTABLE", "GRANULARITY", "STAGE_MISMATCH", "OUT_OF_SCOPE",
    ]
    severity: Literal["BLOCKER", "WARNING"]
    related_requirement_codes: list[str]
    detail: NonEmptyText
    recommended_action: NonEmptyText

    @model_validator(mode="after")
    def check_issue(self):
        if not self.detail.strip() or not self.recommended_action.strip():
            raise ValueError("Semantic issue text must be nonblank.")
        if len(set(self.related_requirement_codes)) != len(self.related_requirement_codes):
            raise ValueError("Duplicate issue references.")
        return self


class SemanticReview(BaseModel):
    """Advisory review, not approval or proof of regulatory compliance."""

    model_config = ConfigDict(extra="forbid", strict=True)
    summary: NonEmptyText
    reviewed_requirement_codes: list[str]
    reviewed_upstream_codes: list[str]
    issues: list[SemanticIssue]

    @model_validator(mode="after")
    def check_review(self):
        if not self.summary.strip():
            raise ValueError("Review summary cannot be blank.")
        for codes in (self.reviewed_requirement_codes, self.reviewed_upstream_codes):
            if len(codes) != len(set(codes)):
                raise ValueError("Review coverage contains duplicate codes.")
        return self


class HumanResponse(BaseModel):
    """Local demonstration response, not an authenticated electronic signature."""

    model_config = ConfigDict(extra="forbid", strict=True)
    review_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    action: ReviewAction
    reviewer: str = Field(min_length=1, max_length=120)
    notes: str = Field(default="", max_length=4000)

    @model_validator(mode="after")
    def check_response(self):
        if not self.reviewer.strip():
            raise ValueError("Reviewer name cannot be blank.")
        if self.action in {"REVISE", "REJECT"} and not self.notes.strip():
            raise ValueError("Clarification or rejection notes are required.")
        return self


def semantic_eligible(validation: dict) -> bool:
    """An advisory semantic review may inspect reported gaps, not integrity failures."""
    return (
        validation["schema_valid"] is True
        and validation["deterministic_checked"] is True
        and all(
            item["severity"] != "BLOCKER" or item.get("code") in REPORTED_GAP_CODES
            for item in validation["issues"]
        )
    )


def acceptance_eligible(state: URSState) -> bool:
    deterministic = state.get("deterministic_validation") or {}
    semantic = state.get("semantic_review") or {}
    return (
        state.get("status") == "READY_FOR_HUMAN_REVIEW"
        and deterministic.get("deterministic_valid") is True
        and deterministic.get("blocking_issues") == 0
        and semantic.get("performed") is True
        and semantic.get("blocking_issues") == 0
        and state.get("document", {}).get("status") == "DRAFT"
    )


def build_review_request(state: URSState) -> dict:
    """Stable, draft-bound request. Nothing here has external side effects."""
    deterministic = state["deterministic_validation"]
    semantic = state.get("semantic_review") or {}
    allowed = ["REJECT"]
    if acceptance_eligible(state):
        allowed.insert(0, "ACCEPT")
    if state["revision_count"] < MAX_REVISIONS:
        allowed.insert(len(allowed)-1, "REVISE")
    # Include the complete reviewed context in the digest; no random IDs
    # are generated inside the replayed interrupt node.
    version = {
        "document": state["document"],
        "project_description": state["project_description"],
        "upstream_version_id": state.get("upstream_version_id"),
        "evidence_chunk_ids": state["evidence_chunk_ids"],
        "deterministic_validation": deterministic,
        "semantic_review": semantic,
        "revision_count": state["revision_count"],
    }
    review_id = hashlib.sha256(
        json.dumps(version, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    deterministic_findings = []
    for item in deterministic["issues"]:
        finding = dict(item)
        if item.get("code") in REPORTED_GAP_CODES:
            for index, gap in enumerate(state["document"].get("gaps", [])):
                if item.get("path") == f"$.gaps[{index}]":
                    finding["recommended_action"] = gap["recommended_action"]
                    break
        deterministic_findings.append(finding)
    return {
        "review_id": review_id,
        "doc_type": state["doc_type"],
        "project_code": state["project_code"],
        "target_version": state["target_version"],
        "revision_count": state["revision_count"],
        "max_revisions": MAX_REVISIONS,
        "allowed_actions": allowed,
        "deterministic_findings": deterministic_findings,
        "semantic_findings": semantic.get("issues", []),
        "semantic_performed": semantic.get("performed") is True,
        "question": (
            "Review the draft and findings. Accept the draft for this local demonstration, request changes, or reject."
            if acceptance_eligible(state)
            else "Review the blockers. Supply project-specific clarification in REVISE or reject; acceptance is blocked."
        ),
        "authenticated_approval": False,
        "document_persisted": False,
    }


def validate_human_response(state: URSState, response: HumanResponse) -> None:
    request = state.get("review_request")
    if not request or response.review_id != request["review_id"]:
        raise ValidationError("Stale or unknown review_id. Use the current review request.")
    if response.action not in request["allowed_actions"]:
        raise ValidationError("That action is not allowed for the current review.")
    if response.action == "ACCEPT" and not acceptance_eligible(state):
        raise ValidationError("Acceptance is blocked until all validation gates pass.")
    if response.action == "REVISE":
        revised = revised_description(state, response)
        if len(revised) > 20_000:
            raise ValidationError("Combined project description exceeds 20,000 characters. Start a new run with consolidated input.")


def revised_description(state: URSState, response: HumanResponse) -> str:
    # Notes supplied through REVISE are human project clarifications, not
    # authorization to bypass application-owned validation or approval gates.
    return state["project_description"] + "\n\nHuman clarification " + str(state["revision_count"] + 1) + ":\n" + response.notes.strip()


def apply_human_response(state: URSState, response: HumanResponse) -> dict:
    validate_human_response(state, response)
    event = {
        **response.model_dump(mode="json"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "revision_count": state["revision_count"],
        "authenticated": False,
        "electronic_signature": False,
    }
    history = [*state["review_history"], event]
    if response.action == "REVISE":
        return {
            "status": "RUNNING",
            "project_description": revised_description(state, response),
            "revision_count": state["revision_count"] + 1,
            "review_history": history,
            "review_request": None,
            "human_decision": None,
            "retrieval_queries": [],
            "retrieved_chunks": [],
            "evidence_chunk_ids": [],
            "document": {},
            "generation_result": {},
            "deterministic_validation": {},
            "semantic_review": None,
            "error": None,
        }
    return {
        "status": "HUMAN_ACCEPTED" if response.action == "ACCEPT" else "REJECTED",
        "review_history": history,
        "human_decision": event,
        "review_request": None,
    }


logger = logging.getLogger("trackspace.agents.urs.nodes")


def failure(node: str, exc: Exception) -> dict:
    """Stop on failure; do not pass an invalid draft to a later node."""
    if isinstance(exc, TrackSpaceError):
        code, message = exc.error_code, exc.message
    elif isinstance(exc, PydanticValidationError):
        code, message = "SYS_003", "Invalid workflow input or model response; check its structured contract."
    else:
        code, message = "AGENT_001", f"{node} failed ({type(exc).__name__})."
    logger.warning("Workflow stopped at %s (%s).", node, code)
    return {"status": "FAILED", "error": {"node": node, "code": code, "message": message}}


class URSNodes:
    """Bind worker operations as explicit LangGraph nodes."""

    def __init__(self, worker):
        self.worker = worker

    async def orchestrator(self, state: URSState) -> dict:
        try:
            input_data = {key: state[key] for key in URSRequest.model_fields if key in state}
            request = URSRequest.model_validate(input_data)
            logger.info("Starting URS workflow.")
            return {
                **request.model_dump(mode="json"), "status": "RUNNING",
                "original_project_description": request.project_description,
                "revision_count": 0, "review_history": [],
                "review_request": None, "human_decision": None, "semantic_review": None,
            }
        except Exception as exc:
            return failure("orchestrator", exc)

    async def retriever_agent(self, state: URSState) -> dict:
        return await self.worker.retriever_agent(state)

    async def generator_agent(self, state: URSState) -> dict:
        return await self.worker.generator_agent(state)

    async def validator_agent(self, state: URSState) -> dict:
        return await self.worker.validator_agent(state)

    async def semantic_validator_agent(self, state: URSState) -> dict:
        return await self.worker.semantic_validator_agent(state)


    async def prepare_review(self, state: URSState) -> dict:
        return {"review_request": build_review_request(state)}

    async def human_review(self, state: URSState) -> dict:
        from langgraph.types import interrupt

        # Do not wrap interrupt in a broad try/except: its control-flow
        # exception must reach LangGraph. No external writes before replay.
        raw = interrupt(state["review_request"])
        return apply_human_response(state, HumanResponse.model_validate(raw))


def route(state: URSState) -> Literal["continue", "stop"]:
    """The graph advances only while the workflow is RUNNING."""
    return "continue" if state.get("status") == "RUNNING" else "stop"


def route_after_validator(state: URSState) -> Literal["semantic", "review", "stop"]:
    if state.get("status") == "FAILED":
        return "stop"
    if semantic_eligible(state["deterministic_validation"]):
        return "semantic"
    return "review"


def route_after_semantic(state: URSState) -> Literal["review", "stop"]:
    return "stop" if state.get("status") == "FAILED" else "review"


def route_after_review(state: URSState) -> Literal["revise", "stop"]:
    return "revise" if state.get("status") == "RUNNING" else "stop"
