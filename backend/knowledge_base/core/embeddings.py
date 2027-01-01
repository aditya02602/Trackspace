"""Generate normalized embeddings compatible with the seeded knowledge base."""

import logging
import math
from collections.abc import Sequence

from ...logs.exceptions import (
    ConfigurationError,
    InternalServerError,
    ValidationError,
)


logger = logging.getLogger("trackspace.knowledge_base.embeddings")

# These must match backend/db/seed_data.py and backend/db/models.py.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384


def validate_embeddings(
    vectors: Sequence[Sequence[float]],
    expected_count: int,
) -> list[list[float]]:
    """Return plain Python floats after shape, finite-value and norm checks."""
    if len(vectors) != expected_count:
        raise ValidationError("Embedding count does not match the text count.")

    validated: list[list[float]] = []

    for vector in vectors:
        try:
            values = [float(value) for value in vector]
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValidationError("Embedding contains invalid values.") from exc

        if len(values) != EMBEDDING_DIM:
            raise ValidationError(
                f"Expected {EMBEDDING_DIM}-dimensional embeddings."
            )

        if not all(math.isfinite(value) for value in values):
            raise ValidationError("Embedding contains non-finite values.")

        if not math.isclose(
            math.hypot(*values), 1.0, rel_tol=0.0, abs_tol=1e-4
        ):
            raise ValidationError("Expected L2-normalized embeddings.")

        validated.append(values)

    return validated


class EmbeddingService:
    """Load one model instance and reuse it for encoding operations.

    Loading and encoding are synchronous; asynchronous callers can offload
    them to a worker thread. Instantiate once per service/process.
    """

    def __init__(self, *, device: str | None = None) -> None:
        # Delayed import keeps model loading out of module import time.
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(EMBEDDING_MODEL, device=device)
        except Exception as exc:
            logger.error("Embedding model loading failed (%s).", type(exc).__name__)
            raise ConfigurationError("Could not load the embedding model.") from exc

        if self._model.get_sentence_embedding_dimension() != EMBEDDING_DIM:
            raise ConfigurationError("Embedding model dimension mismatch.")

        if not getattr(self._model.tokenizer, "is_fast", False):
            raise ConfigurationError("Embedding model must use a fast tokenizer.")

        logger.info("Embedding model loaded: %s.", EMBEDDING_MODEL)

    @property
    def tokenizer(self):
        """Use the exact tokenizer that will encode the chunks."""
        return self._model.tokenizer

    @property
    def max_seq_length(self) -> int:
        """Maximum input sequence length, including special tokens."""
        return self._model.max_seq_length

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
    ) -> list[list[float]]:
        """Encode a batch of texts into normalized 384-dimensional vectors."""
        if isinstance(texts, (str, bytes)):
            raise ValidationError("Pass a sequence of texts, not one string.")

        if type(batch_size) is not int or batch_size < 1:
            raise ValidationError("Batch size must be a positive integer.")

        batch = list(texts)
        if not batch:
            raise ValidationError("At least one text is required.")

        for text in batch:
            if not isinstance(text, str) or not text.strip():
                raise ValidationError("Embedding input must be non-empty text.")

            token_count = len(
                self.tokenizer.encode(
                    text,
                    add_special_tokens=True,
                    truncation=False,
                    verbose=False,
                )
            )
            if token_count > self.max_seq_length:
                raise ValidationError(
                    "Embedding input exceeds the model sequence limit; chunk it first."
                )

        try:
            vectors = self._model.encode(
                batch,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            logger.error("Embedding generation failed (%s).", type(exc).__name__)
            raise InternalServerError("Embedding generation failed.") from exc

        validated = validate_embeddings(vectors, expected_count=len(batch))
        logger.info("Generated %d normalized embeddings.", len(validated))
        return validated
