"""
ingestion/validator.py
----------------------
Validates uploaded documents before they enter the extraction and chunking pipeline.
Guards against:
- Non-existent files (FileNotFoundError)
- Folders passed as files (ValueError)
- Unsupported file formats (ValueError)
- Empty / 0-byte files (ValueError)
"""

from pathlib import Path

# Supported file extensions for Milestone 1
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".csv", ".txt"}


def validate_file(file_path: str) -> Path:
    """
    Validates a file for existence, file type, and non-empty content.

    Args:
        file_path (str): Relative or absolute path to the document.

    Returns:
        Path: A validated pathlib.Path object.

    Raises:
        FileNotFoundError: If the path does not exist on disk.
        ValueError: If the path is a folder, has an unsupported extension,
                    or is an empty (0-byte) file.
    """
    path = Path(file_path)

    # 1. Existence check
    if not path.exists():
        raise FileNotFoundError(f"File not found: '{file_path}'")

    # 2. Regular file check (prevents folders from being passed)
    if not path.is_file():
        raise ValueError(f"Expected a file, but found a directory: '{file_path}'")

    # 3. Extension check (case-insensitive via .lower())
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file format '{path.suffix}'. Supported formats are: {allowed}"
        )

    # 4. Non-empty check (guards against 0-byte files)
    if path.stat().st_size == 0:
        raise ValueError(f"File is empty (0 bytes): '{file_path}'")

    return path
