"""DSD master: invoke or resume an independent, checkpointed LangGraph."""

import argparse
import asyncio
import json
import logging
import os
from pathlib import Path
from uuid import UUID, uuid4

from dotenv import load_dotenv
from pydantic import ValidationError as PydanticValidationError

from ...logs.exceptions import TrackSpaceError, ValidationError, WorkflowExecutionError
from ...logs.logging_config import setup_logger
# Set the recommended strict checkpoint deserialization flag before importing LangGraph.
os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")
from .graphs import build_graph
from .nodes import DSDRequest, HumanResponse, validate_human_response

logger = logging.getLogger("trackspace.agents.dsd.master")
MCP_URL = "http://127.0.0.1:8000/mcp"
BACKEND_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = BACKEND_DIR / ".trackspace" / "checkpoints" / "dsd.sqlite3"


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 30}


def _thread_id(value: str) -> str:
    try:
        return UUID(value).hex
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValidationError("Invalid workflow thread ID.") from exc


class DSDMaster:
    """Local durable run/response API, ready for a future FastAPI wrapper.

    A human acceptance here is only a local workflow decision. The document
    remains DRAFT; database persistence, authorized identity and electronic
    signatures must be implemented in the application service.
    """

    def __init__(self, mcp_url: str = MCP_URL, *, checkpoint_path: Path = DEFAULT_CHECKPOINT):
        self.mcp_url = mcp_url
        self.checkpoint_path = Path(checkpoint_path)

    async def run(self, request: DSDRequest | dict) -> dict:
        validated = request if isinstance(request, DSDRequest) else DSDRequest.model_validate(request)
        return await self._invoke(uuid4().hex, initial=validated.model_dump(mode="json"))

    async def resume(self, thread_id: str, response: HumanResponse | dict) -> dict:
        validated = response if isinstance(response, HumanResponse) else HumanResponse.model_validate(response)
        return await self._invoke(_thread_id(thread_id), response=validated)

    async def _invoke(self, thread_id: str, *, initial: dict | None = None,
                      response: HumanResponse | None = None) -> dict:
        # Lazy imports permit CLI --help without connecting to external services.
        from langchain.mcp import MCPAdapter
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
        from langgraph.types import Command

        load_dotenv(BACKEND_DIR / ".env", override=False)
        setup_logger()
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        config = _config(thread_id)

        try:
            async with AsyncSqliteSaver.from_conn_string(str(self.checkpoint_path)) as checkpointer:
                async with MCPAdapter(self.mcp_url) as adapter:
                    tools = await adapter.list_tools()
                    logger.info("Discovered %d MCP tools for DSD.", len(tools))
                    graph = build_graph(tools, checkpointer=checkpointer)
                    if response is not None:
                        # Validate before submitting a Command so a stale or
                        # disallowed response cannot consume a pending interrupt.
                        snapshot = await graph.aget_state(config)
                        if (
                            not snapshot.values
                            or snapshot.values.get("doc_type") != "DSD"
                            or snapshot.next != ("human_review",)
                            or not any(task.interrupts for task in snapshot.tasks)
                        ):
                            raise ValidationError("No pending DSD human review for this thread.")
                        validate_human_response(snapshot.values, response)
                        await graph.ainvoke(Command(resume=response.model_dump(mode="json")), config=config)
                    else:
                        if initial is None:
                            raise ValidationError("Provide a workflow request.")
                        await graph.ainvoke(initial, config=config)

                    snapshot = await graph.aget_state(config)
                    state = dict(snapshot.values)
                    state["thread_id"] = thread_id
                    state["waiting_for_human"] = (
                        snapshot.next == ("human_review",)
                        and any(task.interrupts for task in snapshot.tasks)
                    )
                    state["document_persisted"] = False
                    state["authenticated_approval"] = False
                    return state
        except TrackSpaceError:
            raise
        except Exception as exc:
            logger.error("DSD workflow failed (%s), thread=%s.", type(exc).__name__, thread_id)
            raise WorkflowExecutionError(
                f"DSD workflow could not complete ({type(exc).__name__})."
            ) from exc


async def run_workflow(request: DSDRequest | dict, *, mcp_url: str = MCP_URL) -> dict:
    return await DSDMaster(mcp_url).run(request)


async def resume_workflow(thread_id: str, response: HumanResponse | dict, *, mcp_url: str = MCP_URL) -> dict:
    return await DSDMaster(mcp_url).resume(thread_id, response)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate, validate and review a DSD draft.")
    parser.add_argument("--project-code")
    parser.add_argument("--title")
    parser.add_argument("--target-version", type=int)
    parser.add_argument("--description")
    parser.add_argument("--query", action="append", default=[], help="Up to 4 focused retrieval queries.")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--real-only", action="store_true")
    parser.add_argument("--upstream-version-id", type=int)
    parser.add_argument("--mcp-url", default=MCP_URL)
    parser.add_argument("--resume", metavar="THREAD_ID")
    parser.add_argument("--review-id")
    parser.add_argument("--decision", choices=("ACCEPT", "REVISE", "REJECT"))
    parser.add_argument("--reviewer")
    parser.add_argument("--notes", default="")
    args = parser.parse_args()

    try:
        if args.resume:
            if not (args.review_id and args.decision and args.reviewer):
                parser.error("--resume requires --review-id, --decision and --reviewer.")
            if any(x is not None for x in (args.project_code, args.title, args.target_version, args.description)):
                parser.error("Do not supply a new project request with --resume.")
            response = HumanResponse(
                review_id=args.review_id, action=args.decision, reviewer=args.reviewer, notes=args.notes,
            )
            state = asyncio.run(resume_workflow(args.resume, response, mcp_url=args.mcp_url))
        else:
            if args.review_id or args.decision or args.reviewer or args.notes:
                parser.error("Review responses require --resume.")
            if any(x is None for x in (args.project_code, args.title, args.target_version, args.description)):
                parser.error("New runs require --project-code, --title, --target-version and --description.")
            request = DSDRequest(
                project_code=args.project_code, title=args.title, target_version=args.target_version,
                project_description=args.description, upstream_version_id=args.upstream_version_id,
                retrieval_queries=args.query, top_k=args.top_k, include_synthetic=not args.real_only,
            )
            state = asyncio.run(run_workflow(request, mcp_url=args.mcp_url))
    except (TrackSpaceError, PydanticValidationError) as exc:
        print(f"Workflow failed: {exc}")
        return 1
    except ImportError:
        print("Workflow failed: check installed LangChain MCP and langgraph-checkpoint-sqlite dependencies.")
        return 1

    output = {key: state[key] for key in (
        "thread_id", "waiting_for_human", "status", "doc_type", "project_code", "target_version",
        "upstream_version_id", "revision_count", "evidence_chunk_ids", "document",
        "generation_result", "deterministic_validation", "semantic_review", "review_request",
        "review_history", "human_decision", "document_persisted", "authenticated_approval", "error",
    ) if key in state}
    print(json.dumps(output, ensure_ascii=False, indent=2))
    status = state.get("status")
    return 0 if state.get("waiting_for_human") or status in {"HUMAN_ACCEPTED", "REJECTED"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
