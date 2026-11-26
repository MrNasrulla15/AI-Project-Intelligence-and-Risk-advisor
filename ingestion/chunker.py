"""
ingestion/chunker.py
--------------------
Splits extracted document text into overlapping chunks using a sliding window.
Attaches metadata (chunk_id, source_file, chunk_index, char_count) to each chunk
to satisfy Document Data Model 3 and enable precise retrieval citations.
"""

from typing import List, Dict, Any


def chunk_text(
    text: str,
    source_file: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50
) -> List[Dict[str, Any]]:
    """
    Splits text into overlapping chunks using a sliding window.

    Args:
        text (str): The raw extracted document text.
        source_file (str): The name/path of the source file for citation.
        chunk_size (int): Maximum character length of each chunk (default: 500).
        chunk_overlap (int): Number of characters shared between adjacent chunks (default: 50).

    Returns:
        List[Dict[str, Any]]: A list of chunk dictionaries containing:
            - chunk_id (str): Unique identifier ({source_file}_chunk_{index})
            - text (str): The chunk text content
            - source_file (str): Provenance file name
            - chunk_index (int): Sequential index of chunk in document
            - char_count (int): Character length of the chunk text

    Raises:
        ValueError: If chunk_size <= 0 or chunk_overlap >= chunk_size.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap cannot be negative, got {chunk_overlap}")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be strictly less than "
            f"chunk_size ({chunk_size}) to avoid infinite loops."
        )

    cleaned_text = text.strip()
    if not cleaned_text:
        return []

    # If document is shorter than one chunk, return it as a single chunk
    if len(cleaned_text) <= chunk_size:
        return [
            {
                "chunk_id": f"{source_file}_chunk_0",
                "text": cleaned_text,
                "source_file": source_file,
                "chunk_index": 0,
                "char_count": len(cleaned_text),
            }
        ]

    chunks = []
    step = chunk_size - chunk_overlap
    start = 0
    chunk_index = 0
    text_len = len(cleaned_text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        slice_text = cleaned_text[start:end].strip()

        if slice_text:
            chunks.append(
                {
                    "chunk_id": f"{source_file}_chunk_{chunk_index}",
                    "text": slice_text,
                    "source_file": source_file,
                    "chunk_index": chunk_index,
                    "char_count": len(slice_text),
                }
            )
            chunk_index += 1

        # Break early if the current window reached the end of the text
        if end >= text_len:
            break

        start += step

    return chunks
