"""
Validates uploaded documents before they enter the extraction and chunking pipeline.
Guards against:
- Non-existent files (FileNotFoundError)
- Folders passed as files (ValueError)
- Unsupported file formats (ValueError)
- Empty / 0-byte or oversized files (ValueError)
- Spoofed extensions via magic-byte header verification (ValueError)
"""

from pathlib import Path

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".csv", ".txt"}
MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB upper bound per document
_MAGIC_HEADERS = {
    ".pdf": (b"%PDF-",),
    ".docx": (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"),
}
_DISALLOWED_BINARY_SIGNATURES = (b"MZ", b"\x7fELF", b"\x89PNG", b"\xff\xd8\xff")


def validate_file(file_path: str) -> Path:
    """
    Validates a file for existence, type, size limits, and header magic bytes.

    Args:
        file_path (str): Relative or absolute path to the document.

    Returns:
        Path: A validated pathlib.Path object.

    Raises:
        FileNotFoundError: If the path does not exist on disk.
        ValueError: If the path fails directory, extension, size, or header checks.
    """
    path = Path(file_path)

    # 1. Existence check
    if not path.exists():
        raise FileNotFoundError(f"File not found: '{file_path}'")

    # 2. Regular file check (prevents folders from being passed)
    if not path.is_file():
        raise ValueError(f"Expected a file, but found a directory: '{file_path}'")

    # 3. Extension check (case-insensitive via .lower())
    ext = path.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file format '{path.suffix}'. Supported formats are: {allowed}"
        )

    # 4. Size bounds (reject 0-byte and oversized uploads)
    file_size = path.stat().st_size
    if file_size == 0:
        raise ValueError(f"File is empty (0 bytes): '{file_path}'")
    if file_size > MAX_FILE_SIZE_BYTES:
        max_mb = MAX_FILE_SIZE_BYTES // (1024 * 1024)
        raise ValueError(f"File exceeds {max_mb} MB limit: '{path.name}'")

    # 5. Magic-byte / binary spoofing check
    with open(path, "rb") as f:
        header = f.read(512)

    expected_magic = _MAGIC_HEADERS.get(ext)
    if expected_magic and not header.startswith(expected_magic):
        raise ValueError(f"Invalid file header for '{ext}' document: '{path.name}'")
    if ext in {".txt", ".csv"} and (
        header.startswith(_DISALLOWED_BINARY_SIGNATURES) or b"\x00" in header
    ):
        raise ValueError(f"Binary content rejected for text document: '{path.name}'")

    return path
