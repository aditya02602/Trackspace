"""Create overlapping, page-aware chunks using the embedding tokenizer."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from ...logs.exceptions import ConfigurationError, ValidationError
from .ingestion import ExtractedPage


logger = logging.getLogger("trackspace.knowledge_base.chunking")

DEFAULT_CHUNK_SIZE = 224
DEFAULT_OVERLAP = 32


@dataclass(frozen=True)
class TextChunk:
    """One chunk of source text from a physical PDF page."""

    chunk_index: int
    page_number: int
    content: str
    token_count: int


def chunk_pages(
    pages: Sequence[ExtractedPage],
    tokenizer,
    *,
    max_seq_length: int = 256,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[TextChunk]:
    """Split each page independently; preserve source text and page numbers.

    chunk_size and overlap count content tokens, excluding special tokens.
    chunk_index is zero-based and unique within the document.
    Pass the tokenizer and max_seq_length from EmbeddingService.
    """
    if not all(type(n) is int for n in (max_seq_length, chunk_size, overlap)):
        raise ValidationError("Chunk settings must be integers.")

    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValidationError("Require 0 <= overlap < chunk_size.")

    if not getattr(tokenizer, "is_fast", False):
        raise ConfigurationError("Chunking requires a fast tokenizer.")

    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    if chunk_size + special_tokens > max_seq_length:
        raise ValidationError(
            "Chunk size plus special tokens exceeds the model sequence limit."
        )

    chunks: list[TextChunk] = []

    for page in pages:
        if type(page.page_number) is not int or page.page_number < 1:
            raise ValidationError("Page numbers must be positive integers.")

        if not page.text.strip():
            continue

        encoded = tokenizer(
            page.text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
            verbose=False,
        )
        offsets = encoded["offset_mapping"]
        start = 0

        while start < len(offsets):
            end = min(start + chunk_size, len(offsets))

            # Slice the original text using offsets instead of decoding token IDs,
            # which can change punctuation, casing or whitespace in the source.
            # Re-tokenize each slice: a cut within a word can change its token count.
            while end > start:
                char_start = offsets[start][0]
                char_end = offsets[end - 1][1]
                content = page.text[char_start:char_end].strip()
                token_count = len(
                    tokenizer.encode(
                        content,
                        add_special_tokens=False,
                        truncation=False,
                        verbose=False,
                    )
                )

                if 0 < token_count <= chunk_size:
                    break

                end -= 1

            if end == start:
                raise ValidationError(
                    "Could not produce a non-empty chunk within the token limit."
                )

            chunks.append(
                TextChunk(
                    chunk_index=len(chunks),
                    page_number=page.page_number,
                    content=content,
                    token_count=token_count,
                )
            )

            if end == len(offsets):
                break

            # Always move forward, even when a slice had to be shortened.
            start = max(start + 1, end - overlap)

    if not chunks:
        raise ValidationError("No non-empty chunks could be created.")

    logger.info(
        "Chunking completed: %d chunks (size=%d, overlap=%d tokens).",
        len(chunks),
        chunk_size,
        overlap,
    )
    return chunks
