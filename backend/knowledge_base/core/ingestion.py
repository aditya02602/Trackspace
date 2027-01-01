"""Extract page-level text from text-based PDF documents."""

import logging
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from ...logs.exceptions import ValidationError


logger = logging.getLogger("trackspace.knowledge_base.ingestion")


@dataclass(frozen=True)
class ExtractedPage:
    """Text from one physical PDF page (one-based page number)."""

    page_number: int
    text: str


def extract_pdf(file_path: str | Path) -> list[ExtractedPage]:
    """Extract non-empty pages, preserving the original page numbers."""
    path = Path(file_path)

    if path.suffix.lower() != ".pdf":
        raise ValidationError("Only PDF files are supported.")

    if not path.is_file():
        raise ValidationError("PDF file does not exist or is not a file.")

    pages: list[ExtractedPage] = []

    try:
        with path.open("rb") as file:
            reader = PdfReader(file)

            if reader.is_encrypted:
                raise ValidationError("Encrypted PDFs are not supported.")

            for page_number, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()

                if not text:
                    logger.warning(
                        "No extractable text on PDF page %d.", page_number
                    )
                    continue

                pages.append(
                    ExtractedPage(page_number=page_number, text=text)
                )

            total_pages = len(reader.pages)

    except ValidationError:
        raise
    except Exception as exc:
        logger.error("PDF extraction failed (%s).", type(exc).__name__)
        raise ValidationError("Unable to read or extract text from PDF.") from exc

    if not pages:
        raise ValidationError(
            "PDF contains no extractable text. Scanned PDFs require OCR."
        )

    logger.info(
        "PDF extraction completed: %d/%d pages extracted.",
        len(pages),
        total_pages,
    )

    return pages
