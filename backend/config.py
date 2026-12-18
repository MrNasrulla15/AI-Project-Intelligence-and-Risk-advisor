"""Centralized path resolution for backend, frontend, and data layers."""

import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
load_dotenv(ENV_PATH)

FRONTEND_DIR = PROJECT_ROOT / "frontend"
TEMPLATES_DIR = FRONTEND_DIR / "templates"
STATIC_DIR = FRONTEND_DIR / "static"

DATA_DIR = PROJECT_ROOT / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
CHROMA_DIR = DATA_DIR / "chroma_db"
HISTORY_DIR = DATA_DIR / ".history"
SYNC_STATE_PATH = HISTORY_DIR / "sync_state.json"


def get_reports_dir(override: Optional[str] = None) -> Path:
    """Resolves the configured reports directory relative to PROJECT_ROOT."""
    raw = override or os.getenv("REPORTS_DIR", "data/reports")
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path.mkdir(parents=True, exist_ok=True)
    return path
