import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    model: str
    temperature: float = 0.0
    max_tokens: int = 16384


def get_llm_config(doc_type: str) -> LLMConfig:
    doc_type = doc_type.upper()

    if doc_type not in {"URS", "FRS", "DSD"}:
        raise ValueError(f"Invalid document type: {doc_type}")

    api_key = os.getenv(f"GROQ_{doc_type}_API_KEY")
    model = os.getenv(
        f"GROQ_{doc_type}_MODEL",
        "openai/gpt-oss-120b",
    )

    if not api_key:
        raise ValueError(f"GROQ_{doc_type}_API_KEY is missing")

    return LLMConfig(
        api_key=api_key,
        model=model,
    )
