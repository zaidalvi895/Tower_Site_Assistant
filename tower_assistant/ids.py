"""Identifier parsing, normalisation and validation helpers.

Exact model and warning identifiers matter (EM-01, EM-09): A-17 vs A-71,
NS-200 vs NS-220. Everything is validated against strict patterns before
being used to touch data or files.
"""
from __future__ import annotations

import re

MODEL_RE = re.compile(r"\b(NS|GL)[\s\-]?(\d{3})\b", re.IGNORECASE)
CODE_RE = re.compile(r"\b([AHP])[\-\u2013]?(\d{2})\b", re.IGNORECASE)
SITE_RE = re.compile(r"\b([A-Z]{3})[\s\-]?([0-9O]{3})\b")
INCIDENT_RE = re.compile(r"\bINC-\d{4}\b")
ARTIFACT_RE = re.compile(r"\b(PANEL|DIAG|UPLOAD)-\d{3}\b")
SECTION_RE = re.compile(r"\b(EM|TG|SOP)-\d{2}\b")
CHUNK_ID_RE = re.compile(r"\b(?:EM|TG|SOP)-\d{2}#c\d+\b")

KNOWN_MODELS = {"NS-200", "NS-220", "GL-100"}

STRICT_SITE_RE = re.compile(r"^[A-Z]{3}-\d{3}$")
STRICT_CODE_RE = re.compile(r"^[AHP]-\d{2}$")
STRICT_MODEL_RE = re.compile(r"^(NS|GL)-\d{3}$")
STRICT_ARTIFACT_RE = re.compile(r"^(PANEL|DIAG|UPLOAD)-\d{3}$")


def norm_model(text: str | None) -> str | None:
    if not text:
        return None
    m = MODEL_RE.search(text)
    return f"{m.group(1).upper()}-{m.group(2)}" if m else None


def norm_code(text: str | None) -> str | None:
    if not text:
        return None
    m = CODE_RE.search(text)
    return f"{m.group(1).upper()}-{m.group(2)}" if m else None


def norm_site(text: str | None) -> str | None:
    if not text:
        return None
    m = SITE_RE.search(text.upper())
    if not m:
        return None
    digits = m.group(2).replace("O", "0")  # OCR often reads 0 as O
    return f"{m.group(1)}-{digits}"


def find_models(text: str) -> list[str]:
    out = []
    for m in MODEL_RE.finditer(text or ""):
        v = f"{m.group(1).upper()}-{m.group(2)}"
        if v not in out:
            out.append(v)
    return out


def find_codes(text: str) -> list[str]:
    out = []
    for m in CODE_RE.finditer(text or ""):
        v = f"{m.group(1).upper()}-{m.group(2)}"
        if v not in out:
            out.append(v)
    return out


def find_sites(text: str) -> list[str]:
    out = []
    for m in SITE_RE.finditer((text or "").upper()):
        prefix = m.group(1)
        if prefix in {"INC", "SOP", "PAN", "DIA"}:
            continue
        v = f"{prefix}-{m.group(2).replace('O', '0')}"
        if v not in out:
            out.append(v)
    return out


def validate_site_id(site_id: str | None) -> str:
    raw = (site_id or "").strip().upper()
    if not re.fullmatch(r"[A-Z]{3}[\s\-]?[0-9O]{3}", raw):
        raise ValueError(f"Invalid site ID format: {site_id!r}. Expected e.g. LHR-045.")
    s = norm_site(raw)
    if not s or not STRICT_SITE_RE.match(s):
        raise ValueError(f"Invalid site ID format: {site_id!r}. Expected e.g. LHR-045.")
    return s


def validate_code(code: str | None) -> str | None:
    if code in (None, ""):
        return None
    if not re.fullmatch(r"[AHPahp][\-\u2013]?\d{2}", code.strip()):
        raise ValueError(f"Invalid warning code: {code!r}. Expected e.g. A-17.")
    c = norm_code(code)
    if not c or not STRICT_CODE_RE.match(c):
        raise ValueError(f"Invalid warning code: {code!r}. Expected e.g. A-17.")
    return c


def validate_model(model: str | None) -> str | None:
    if model in (None, ""):
        return None
    if not re.fullmatch(r"(?i)(NS|GL)[\s\-]?\d{3}", model.strip()):
        raise ValueError(f"Invalid equipment model: {model!r}. Expected e.g. NS-200.")
    m = norm_model(model)
    if not m or not STRICT_MODEL_RE.match(m):
        raise ValueError(f"Invalid equipment model: {model!r}. Expected e.g. NS-200.")
    return m
