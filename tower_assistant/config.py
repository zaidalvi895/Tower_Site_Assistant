"""Central configuration. All values can be overridden with environment variables
(or Streamlit secrets, which app.py copies into the environment)."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Supplied resources (read-only). The evaluation folder is deliberately NOT here:
# it is never indexed or used as runtime context.
KB_DIR = PROJECT_ROOT / "knowledge_base"
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = PROJECT_ROOT / "images"
EVAL_DIR = PROJECT_ROOT / "evaluation"

KB_FILES = {
    "EM": KB_DIR / "equipment_manual.txt",
    "TG": KB_DIR / "troubleshooting_guide.txt",
    "SOP": KB_DIR / "safety_escalation_sop.txt",
}
SITE_REGISTER = DATA_DIR / "site_register.csv"
INCIDENT_HISTORY = DATA_DIR / "incident_history.csv"
ARTIFACT_CATALOGUE = DATA_DIR / "artifact_catalogue.json"


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def google_api_key() -> str | None:
    """Gemini key from GOOGLE_API_KEY or GEMINI_API_KEY. Never hardcoded."""
    return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or None


# ---- Model / backend selection -------------------------------------------
# LLM_BACKEND: "auto" (Gemini if a key is set, else offline planner),
#              "gemini", or "offline".
LLM_BACKEND = _env("LLM_BACKEND", "auto")
GEMINI_MODEL = _env("GEMINI_MODEL", "gemini-flash-latest")  # auto-updating alias; pin e.g. gemini-3.5-flash if preferred
GEMINI_EMBED_MODEL = _env("GEMINI_EMBED_MODEL", "models/gemini-embedding-001")

# EMBEDDING_BACKEND: "auto" (fastembed -> local), "fastembed", "gemini", "local"
EMBEDDING_BACKEND = _env("EMBEDDING_BACKEND", "auto")
FASTEMBED_MODEL = _env("FASTEMBED_MODEL", "BAAI/bge-small-en-v1.5")

# RERANKER_BACKEND: "auto" (fastembed cross-encoder -> local), "fastembed", "local"
RERANKER_BACKEND = _env("RERANKER_BACKEND", "auto")
RERANKER_MODEL = _env("RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")

# VISION_BACKEND: "ocr" (Tesseract only), "auto" (OCR, Gemini vision fallback
# when OCR cannot read the warning code), "gemini" (Gemini vision cross-check)
VISION_BACKEND = _env("VISION_BACKEND", "auto")

# ---- Chunking / retrieval ----------------------------------------------------
CHUNK_SIZE = int(_env("CHUNK_SIZE", "320"))
CHUNK_OVERLAP = int(_env("CHUNK_OVERLAP", "60"))
DEFAULT_K = int(_env("RETRIEVAL_K", "4"))

# ---- Agent execution bounds --------------------------------------------------
MAX_MODEL_CALLS = int(_env("MAX_MODEL_CALLS", "6"))
MAX_TOOL_CALLS = int(_env("MAX_TOOL_CALLS", "10"))
RECURSION_LIMIT = int(_env("RECURSION_LIMIT", "16"))
