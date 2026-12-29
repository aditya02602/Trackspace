from .error_codes import ERROR_CODES


class TrackSpaceError(Exception):
    def __init__(
        self,
        error_code: str,
        message: str | None = None,
    ):
        error_details = ERROR_CODES.get(error_code)

        if error_details is None:
            raise ValueError(f"Unknown error code: {error_code}")

        self.error_code = error_code
        self.message = message or error_details["message"]
        self.category = error_details["category"]
        self.http_status = error_details["http_status"]

        super().__init__(self.message)

    def __str__(self):
        return f"[{self.error_code}] {self.message}"


# ---------------- SYSTEM ERRORS ----------------

class SystemError(TrackSpaceError):
    pass


class InternalServerError(SystemError):
    def __init__(self, message: str | None = None):
        super().__init__("SYS_001", message=message)


class ConfigurationError(SystemError):
    def __init__(self, message: str | None = None):
        super().__init__("SYS_002", message=message)


class ValidationError(SystemError):
    def __init__(self, message: str | None = None):
        super().__init__("SYS_003", message=message)


# ---------------- AGENT ERRORS ----------------

class AgentError(TrackSpaceError):
    pass


class AgentExecutionError(AgentError):
    def __init__(self, message: str | None = None):
        super().__init__("AGENT_001", message=message)


class WorkflowExecutionError(AgentError):
    def __init__(self, message: str | None = None):
        super().__init__("AGENT_002", message=message)


# ---------------- INTEGRATION ERRORS ----------------

class IntegrationError(TrackSpaceError):
    pass


class DatabaseConnectionError(IntegrationError):
    def __init__(self, message: str | None = None):
        super().__init__("INT_001", message=message)


class MCPToolExecutionError(IntegrationError):
    def __init__(self, message: str | None = None):
        super().__init__("INT_002", message=message)


class LLMInvocationError(IntegrationError):
    def __init__(self, message: str | None = None):
        super().__init__("INT_003", message=message)


class VectorRetrievalError(IntegrationError):
    def __init__(self, message: str | None = None):
        super().__init__("INT_004", message=message)
