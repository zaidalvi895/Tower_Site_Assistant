"""Read-only access to the synthetic site register, incident history and
artifact catalogue. All inputs are validated; file access is restricted to the
catalogued artifacts (plus images uploaded in the current app session, which
are registered explicitly under an UPLOAD-xxx ID)."""
from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

from . import config
from .ids import (STRICT_ARTIFACT_RE, find_models, validate_code, validate_model,
                  validate_site_id)
from .retrieval import lexical_tokens


@lru_cache(maxsize=1)
def site_register() -> dict[str, dict]:
    with open(config.SITE_REGISTER, newline="", encoding="utf-8") as f:
        return {r["site_id"]: r for r in csv.DictReader(f)}


@lru_cache(maxsize=1)
def incidents() -> tuple[dict, ...]:
    with open(config.INCIDENT_HISTORY, newline="", encoding="utf-8") as f:
        return tuple(csv.DictReader(f))


@lru_cache(maxsize=1)
def catalogue() -> tuple[dict, ...]:
    return tuple(json.loads(config.ARTIFACT_CATALOGUE.read_text(encoding="utf-8")))


# Session uploads (Streamlit): artifact_id -> metadata with absolute path.
_UPLOADS: dict[str, dict] = {}


def register_upload(path: Path, site_id: str | None = None) -> str:
    aid = f"UPLOAD-{len(_UPLOADS) + 1:03d}"
    _UPLOADS[aid] = {
        "artifact_id": aid, "category": "field_panel", "equipment_model": None,
        "description": "Image uploaded by the user in this session (unverified)",
        "tags": ["user upload"], "file_path": str(path), "site_id": site_id,
        "source_type": "user_upload",
    }
    return aid


# --------------------------------------------------------------------------
def lookup_site(site_id: str) -> dict:
    sid = validate_site_id(site_id)
    rec = site_register().get(sid)
    if not rec:
        return {"site_id": sid, "found": False,
                "message": f"Site {sid} is not in the supplied site register "
                           f"({len(site_register())} fictional sites)."}
    return {"found": True, **rec,
            "note": "Recorded installation from the site register; it does not prove "
                    "what is currently installed or shown on a submitted photo (EM-01)."}


def search_incidents(site_id: str, warning_code: str | None = None,
                     equipment_model: str | None = None) -> dict:
    sid = validate_site_id(site_id)
    code = validate_code(warning_code)
    model = validate_model(equipment_model)
    at_site = [r for r in incidents() if r["site_id"] == sid]
    matches = [r for r in at_site
               if (code is None or r["warning_code"] == code)
               and (model is None or r["equipment_model"] == model)]
    others = [r for r in at_site if r not in matches]
    filt = {"site_id": sid, "warning_code": code, "equipment_model": model}
    out = {
        "filters": filt,
        "site_in_register": sid in site_register(),
        "match_count": len(matches),
        "matches": sorted(matches, key=lambda r: r["observed_date"]),
        "other_records_at_site": [
            {k: r[k] for k in ("incident_id", "warning_code", "equipment_model",
                               "observed_date", "status")} for r in others],
        "note": ("Historical synthetic records only - not live telemetry. A historical "
                 "finding is not a confirmed explanation of a new incident (TG-06)."),
    }
    if not matches:
        out["message"] = ("No matching record exists in the supplied dataset for these "
                          "filters. This does not prove the event never occurred.")
    return out


def search_artifacts(query: str = "", equipment_model: str | None = None,
                     category: str | None = None, site_id: str | None = None) -> list[dict]:
    model = validate_model(equipment_model) if equipment_model else None
    if model is None:
        found = find_models(query or "")
        model = found[0] if found else None
    sid = validate_site_id(site_id) if site_id else None
    if category and category not in {"reference_diagram", "field_panel"}:
        raise ValueError("category must be 'reference_diagram' or 'field_panel'")
    q_tokens = set(lexical_tokens(query or ""))
    scored = []
    for a in catalogue():
        if model and a["equipment_model"] != model:
            continue
        if category and a["category"] != category:
            continue
        if sid and a["site_id"] != sid:
            continue
        text = " ".join([a["artifact_id"], a["category"], a["description"], *a["tags"]])
        score = len(q_tokens & set(lexical_tokens(text)))
        scored.append((score, a))
    scored.sort(key=lambda x: (-x[0], x[1]["artifact_id"]))
    return [{**a, "match_score": s} for s, a in scored]


def resolve_artifact(artifact_id: str | None = None, image_path: str | None = None) -> tuple[dict, Path]:
    """Return (catalogue entry, absolute path) for an allowed artifact.

    Only catalogued files (or registered session uploads) can be opened. Paths
    are resolved and checked to stay inside the images/ directory, so traversal
    such as ``../../etc/passwd`` is rejected.
    """
    if artifact_id:
        aid = artifact_id.strip().upper()
        if not STRICT_ARTIFACT_RE.match(aid):
            raise ValueError(f"Invalid artifact ID {artifact_id!r}. Expected PANEL-001 or DIAG-002.")
        if aid in _UPLOADS:
            entry = _UPLOADS[aid]
            return entry, Path(entry["file_path"])
        entry = next((a for a in catalogue() if a["artifact_id"] == aid), None)
        if not entry:
            raise ValueError(f"Artifact {aid} is not in the artifact catalogue.")
    elif image_path:
        rel = image_path.strip().replace("\\", "/").lstrip("./")
        entry = next((a for a in catalogue() if a["file_path"] == rel), None)
        if not entry:
            raise ValueError(f"Path {image_path!r} is not a catalogued artifact. "
                             f"File access is limited to the supplied artifacts.")
    else:
        raise ValueError("Provide an artifact_id or a catalogued image_path.")
    path = (config.PROJECT_ROOT / entry["file_path"]).resolve()
    if config.IMAGES_DIR.resolve() not in path.parents or not path.is_file():
        raise ValueError("Resolved path is outside the supplied artifacts.")
    return entry, path
