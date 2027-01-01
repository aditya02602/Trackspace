from langchain_groq import ChatGroq

from .config import get_llm_config
from ..logs.exceptions import ConfigurationError
from ..logs.logging_config import setup_logger

logger = setup_logger()


def get_llm(doc_type: str) -> ChatGroq:
    try:
        config = get_llm_config(doc_type)

        llm = ChatGroq(
            model=config.model,
            api_key=config.api_key,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
        )

        logger.info(
            "LLM initialized | Document: %s | Model: %s",
            doc_type.upper(),
            config.model,
        )

        return llm

    except Exception as exc:
        logger.exception(
            "LLM initialization failed | Document: %s",
            doc_type,
        )

        raise ConfigurationError(
            f"Unable to initialize {doc_type} LLM"
        ) from exc