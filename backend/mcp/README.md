# TRACKSPACE local MCP service

Extract the package into the project root. It assumes the revised seeded
PostgreSQL models, the four knowledge-base core modules and the three JSON
Schemas are already in place. No migrations or reseeding are needed.

## Dependencies

Add the following to your existing requirements.txt (retain the DB, embedding,
PDF and dotenv dependencies):

    langchain[mcp]>=1.4,<2
    langchain-groq>=1,<2
    langgraph>=1,<2
    jsonschema>=4.18,<5

The LangChain MCP extra installs the compatible FastMCP dependency. The
`langchain.mcp.MCPAdapter` API is currently beta; pin a working environment
after verifying it locally. Avoid independently upgrading FastMCP and
LangChain to incompatible versions.

The existing provider should be importable as `backend.llm.provider` when you
start the MCP server from the repository root. In the original project
`backend/llm/provider.py` used top-level `logs` imports; if that is still the
case, change only these two lines:

    from ..logs.exceptions import ConfigurationError
    from ..logs.logging_config import setup_logger

Keep your existing Groq configuration and model selection.

## Server configuration

Set this in backend/.env, along with your existing DATABASE_URL and
GROQ_URS_API_KEY, GROQ_FRS_API_KEY and GROQ_DSD_API_KEY:

    TRACKSPACE_ORGANIZATION_ID=1

Use the actual organization ID from the organizations table, not necessarily
1. The local server is bound to 127.0.0.1 and scopes database queries to this
organization (plus intentionally shared KB documents with organization_id NULL).
It is for single-organization trusted local development only. It has no client
authentication or user-level authorization. Do not expose it to other hosts.
Add authentication, authorization and request limits before deploying it.
The model provider receives the supplied project and reference text when
generation is invoked; don't use confidential or personal documents without
permission and suitable data handling arrangements.

From the repository root:

    python -m backend.mcp.server

Default endpoint: http://127.0.0.1:8000/mcp. Keep this terminal running.

## Discover the tools in a second terminal

Run this from the project root (Git Bash):

    python - <<'PY'
    import asyncio
    from langchain.mcp import MCPAdapter

    async def main():
        async with MCPAdapter("http://127.0.0.1:8000/mcp") as adapter:
            tools = await adapter.list_tools()
            print([tool.name for tool in tools])

    asyncio.run(main())
    PY

Expected names: retrieve_context, generate_document, validate_document.
Use the same adapter context when constructing and invoking the later
LangGraph graph; pass the tools to its nodes or ToolNode. No custom client
module is required. Please do not start another MCP subprocess in each node.

## Contracts

1. retrieve_context accepts doc_type, project_code, query, top_k, optional
   upstream_version_id, include_synthetic, optional min_similarity. It returns
   chunks with knowledge_document_id, knowledge_chunk_id, content, category,
   source_code, synthetic, cosine_distance and similarity, plus the approved
   predecessor and its requirement records for FRS/DSD.
2. generate_document accepts doc_type, project_code, title, target_version,
   project_description, evidence_chunk_ids, optional upstream_version_id and
   include_synthetic. It reads the evidence and approved baseline again, invokes
   the configured stage LLM in JSON mode and attaches application-controlled
   metadata. Returns a document, schema_valid and schema_issues. It never
   declares a generated document approved or writes it to the database.
3. validate_document accepts doc_type, project_code, target_version,
   project_description, document, evidence_chunk_ids, optional upstream_version_id
   and include_synthetic. It returns schema_valid, deterministic_checked,
   deterministic_valid, blocking_issues, warnings and issues, along with
   semantic_validation_required and human_approval_required. A TRUE deterministic
   result is not a complete validation or authorization to approve the draft.

Use the same project, input, target version, evidence IDs and upstream version ID
throughout a graph run. The application—not the LLM—chooses these parameters.
For URS the upstream version ID must be None. For FRS/DSD, retrieval returns
the current approved immediate predecessor or validates an explicitly pinned
approved predecessor. Pass its document_version_id to generation and validation.
No synthetic expected-validation labels are exposed. Existing seed content is
plain text, so its upstream priority may be unavailable (warning).
Retrieval is exact cosine search with scope and category filters; use focused
short queries to avoid the embedding model's input sequence limit.
The default include_synthetic=True is for the current seed dataset. For real
regulatory work set it to False; synthetic references are not authority.
Reference excerpts must be exact substrings of the project input or actual
included KB chunks. Generation is bounded and does not silently truncate context;
large documents will need batched generation (the existing Groq max_tokens
setting may also need to be increased).

## Suggested local smoke test

After discovery, call retrieve_context on QMS-01 (the seeded Deviation project)
with URS and a query such as "QA review before deviation closure". Check its
chunks and IDs before running generation. Use FRS/DSD with the approved baseline
returned by retrieval to test the version pin. Do not treat retrieval similarity
as evidence of compliance. Semantic review and version persistence/approval are
not implemented in this package.
