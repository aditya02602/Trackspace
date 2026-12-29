ERROR_CODES = {
    # System Errors
    "SYS_001": {
        "message": "Internal server error",
        "category": "SYSTEM",
        "http_status": 500,
    },
    "SYS_002": {
        "message": "Application configuration error",
        "category": "CONFIGURATION",
        "http_status": 500,
    },
    "SYS_003": {
        "message": "Invalid input provided",
        "category": "VALIDATION",
        "http_status": 400,
    },
    # Agent Errors
    "AGENT_001": {
        "message": "Agent execution failed",
        "category": "AGENT",
        "http_status": 500,
    },
    "AGENT_002": {
        "message": "LangGraph execution failed",
        "category": "WORKFLOW",
        "http_status": 500,
    },
    # Integration Errors
    "INT_001": {
        "message": "Database connection failed",
        "category": "DATABASE",
        "http_status": 503,
    },
    "INT_002": {
        "message": "MCP tool execution failed",
        "category": "MCP",
        "http_status": 502,
    },
    "INT_003": {
        "message": "LLM invocation failed",
        "category": "LLM",
        "http_status": 502,
    },
    "INT_004": {
        "message": "Vector retrieval failed",
        "category": "RAG",
        "http_status": 503,
    },
}

