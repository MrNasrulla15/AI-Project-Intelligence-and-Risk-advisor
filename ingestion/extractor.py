"""
ingestion/extractor.py
----------------------
Extracts clean plain text from validated files:
- .txt  -> Built-in UTF-8 reading
- .pdf  -> PyMuPDF (pymupdf) page-by-page extraction
- .docx -> python-docx paragraph extraction
- .csv  -> pandas tabular row-to-sentence formatting
"""

from pathlib import Path
import pymupdf  # PyMuPDF library for PDF parsing
from docx import Document  # python-docx for DOCX parsing
import pandas as pd  # pandas for tabular data

from ingestion.validator import validate_file


def _extract_txt(path: Path) -> str:
    """Extracts text from a plain text file."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        # Fallback for files saved with Windows-1252 / latin-1 encoding
        with open(path, "r", encoding="latin-1") as f:
            return f.read()


def _extract_pdf(path: Path) -> str:
    """Extracts text from all pages of a PDF document using PyMuPDF."""
    text_parts = []
    with pymupdf.open(path) as doc:
        for page_num in range(len(doc)):
            page = doc[page_num]
            page_text = page.get_text()
            if page_text.strip():
                text_parts.append(page_text.strip())
    return "\n\n".join(text_parts)


def _extract_docx(path: Path) -> str:
    """Extracts text from all paragraphs of a Word (.docx) document."""
    doc = Document(path)
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    return "\n".join(paragraphs)


def _extract_csv(path: Path) -> str:
    """
    Extracts text from a CSV file.
    Formats each row as 'Column_Name: Value | Column_Name: Value'
    so the embedding model preserves semantic relationships between cells.
    """
    df = pd.read_csv(path)
    # Fill empty/NaN cells with empty string
    df = df.fillna("")

    rows_as_text = []
    for _, row in df.iterrows():
        # Pair each column header with its row value
        row_str = " | ".join(
            f"{col}: {str(val).strip()}"
            for col, val in row.items()
            if str(val).strip()
        )
        if row_str:
            rows_as_text.append(row_str)

    return "\n".join(rows_as_text)


def extract_text(file_path: str) -> str:
    """
    Validates the given file path and extracts clean text based on format.

    Args:
        file_path (str): Path to the target document (.txt, .pdf, .docx, .csv).

    Returns:
        str: Extracted text content.

    Raises:
        FileNotFoundError: If file does not exist.
        ValueError: If file is invalid, unsupported, or contains no extractable text.
    """
    # 1. First validate the file
    path = validate_file(file_path)

    # 2. Dispatch to the appropriate extractor based on extension
    ext = path.suffix.lower()
    if ext == ".txt":
        raw_text = _extract_txt(path)
    elif ext == ".pdf":
        raw_text = _extract_pdf(path)
    elif ext == ".docx":
        raw_text = _extract_docx(path)
    elif ext == ".csv":
        raw_text = _extract_csv(path)
    else:
        # Caught by validator, but defensive programming principle
        raise ValueError(f"No extractor implemented for {ext}")

    # 3. Guard against files that had bytes on disk but zero extractable text (e.g. blank pages)
    cleaned_text = raw_text.strip()
    if not cleaned_text:
        raise ValueError(f"No readable text could be extracted from '{file_path}'.")

    return cleaned_text
