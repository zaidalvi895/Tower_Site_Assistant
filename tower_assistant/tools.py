"""Read-only LangChain tools exposed to the agent.

Every call is recorded in a per-run trace (tool name, validated arguments,
full JSON output, latency). Tools never raise into the agent: invalid input
returns ``{"error": ...}`` so the model can ask for clarification instead.
No tool writes data, creates tickets or talks to production systems.
"""
from __future__ import annotations

import contextvars
import json
import time
from typing import Optional

from langchain_core.tools import tool

from . import config, data_access
from .ids import SECTION_RE, validate_code, validate_model
from .retrieval import AdvancedRetriever
from .vision import analyze_diagram, analyze_panel

_TRACE: contextvars.ContextVar[list | None] = contextvars.ContextVar("tool_trace", default=None)

TOOL_CAPABILITIES = {
    "search_knowledge": ["knowledge_search"],
    "analyze_panel_image": ["image_analysis"],
    "search_artifact_catalogue": ["artifact_retrieval"],
    "get_reference_diagram": ["artifact_retrieval", "image_analysis"],
    "lookup_site": ["site_lookup"],
    "search_incident_history": ["site_history", "site_lookup"],
}

_retriever: AdvancedRetriever | None = None


def get_retriever() -> AdvancedRetriever:
    global _retriever
    if _retriever is None:
        _retriever = AdvancedRetriever()
    return _retriever


def start_trace() -> list:
    trace: list = []
    _TRACE.set(trace)
    return trace


def _record(name: str, args: dict, fn) -> str:
    t0 = time.perf_counter()
    try:
        out = fn()
    except ValueError as e:
        out = {"error": str(e)}
    except Exception as e:  # defensive: never crash the agent loop
        out = {"error": f"{type(e).__name__}: {e}"}
    text = json.dumps(out, ensure_ascii=False, default=str)
    trace = _TRACE.get()
    if trace is not None:
        trace.append({"step": len(trace) + 1, "tool": name,
                      "args": {k: v for k, v in args.items() if v not in (None, "")},
                      "output": out, "latency_ms": round((time.perf_counter() - t0) * 1000, 1)})
    return text


@tool
def search_knowledge(query: str, equipment_model: Optional[str] = None,
                     warning_code: Optional[str] = None, source: Optional[str] = None,
                     k: int = 4) -> str:
    """Search the approved reference documents (Equipment Manual EM-xx,
    Troubleshooting Guide TG-xx, Safety & Escalation SOP SOP-xx).
    Pass the exact equipment_model (e.g. NS-200) and warning_code (e.g. A-17)
    whenever known - codes are reused across models with different meanings.
    Optional source filter: 'EM' (meanings), 'TG' (procedures), 'SOP'
    (safety, escalation routing, data limits).
    Returns chunks with chunk_id, section_id, source file and text."""
    def run():
        model = validate_model(equipment_model)
        code = validate_code(warning_code)
        src = (source or "").strip().upper() or None
        if src and src not in ("EM", "TG", "SOP"):
            raise ValueError("source must be EM, TG or SOP")
        kk = max(1, min(int(k or config.DEFAULT_K), 8))
        results, plan = get_retriever().retrieve(query, k=kk, model=model, code=code, source=src,
                                                 return_plan=True)
        return {"query": query, "filters": {"equipment_model": model, "warning_code": code, "source": src},
                "query_variants": plan.variants, "results": results}
    return _record("search_knowledge", {"query": query, "equipment_model": equipment_model,
                                        "warning_code": warning_code, "source": source, "k": k}, run)


@tool
def analyze_panel_image(artifact_id: Optional[str] = None, image_path: Optional[str] = None) -> str:
    """Read a submitted FIELD PANEL capture (OCR + colour detection) and return
    exactly what is visible: model label, warning code, measured value,
    advisory indicator and reported site. Accepts a catalogue artifact_id
    (e.g. PANEL-001) or a catalogued relative image_path
    (e.g. images/panels/panel_001.png). Only supplied artifacts can be opened."""
    def run():
        entry, path = data_access.resolve_artifact(artifact_id, image_path)
        if entry["category"] == "reference_diagram":
            return {"warning": "This artifact is a reference diagram, not a field observation.",
                    **analyze_diagram(path, entry)}
        return analyze_panel(path, entry)
    return _record("analyze_panel_image", {"artifact_id": artifact_id, "image_path": image_path}, run)


@tool
def search_artifact_catalogue(query: str = "", equipment_model: Optional[str] = None,
                              category: Optional[str] = None, site_id: Optional[str] = None) -> str:
    """Search artifact catalogue metadata (reference diagrams DIAG-xxx and field
    panel captures PANEL-xxx). category: 'reference_diagram' or 'field_panel'.
    Metadata does NOT contain the warning or reading shown on a panel - analyse
    the image for that."""
    def run():
        hits = data_access.search_artifacts(query, equipment_model, category, site_id)
        return {"count": len(hits), "artifacts": hits}
    return _record("search_artifact_catalogue", {"query": query, "equipment_model": equipment_model,
                                                 "category": category, "site_id": site_id}, run)


@tool
def get_reference_diagram(artifact_id: str) -> str:
    """Fetch an original labelled REFERENCE DIAGRAM (DIAG-001 NS-200, DIAG-002
    NS-220, DIAG-003 GL-100) and describe where the model label, warning field,
    measured-value field and advisory indicator are. Reference only - never
    evidence of a site's current condition."""
    def run():
        entry, path = data_access.resolve_artifact(artifact_id)
        if entry["category"] != "reference_diagram":
            raise ValueError(f"{entry['artifact_id']} is a field panel, not a reference diagram.")
        return analyze_diagram(path, entry)
    return _record("get_reference_diagram", {"artifact_id": artifact_id}, run)


@tool
def lookup_site(site_id: str) -> str:
    """Look up a site in the synthetic site register (recorded equipment model,
    region, asset ID). The register is a record, not proof of what a photo shows."""
    return _record("lookup_site", {"site_id": site_id}, lambda: data_access.lookup_site(site_id))


@tool
def search_incident_history(site_id: str, warning_code: Optional[str] = None,
                            equipment_model: Optional[str] = None) -> str:
    """Search synthetic HISTORICAL incident records (not live telemetry) by exact
    site_id, optionally filtered by warning_code and equipment_model. Also lists
    other non-matching records at the same site."""
    return _record("search_incident_history",
                   {"site_id": site_id, "warning_code": warning_code, "equipment_model": equipment_model},
                   lambda: data_access.search_incidents(site_id, warning_code, equipment_model))


ALL_TOOLS = [search_knowledge, analyze_panel_image, search_artifact_catalogue,
             get_reference_diagram, lookup_site, search_incident_history]


def evidence_from_trace(trace: list) -> dict:
    """Collect every identifier that tools actually returned (used to verify citations)."""
    ev = {"sections": [], "chunk_ids": [], "incident_ids": [], "artifact_ids": [], "site_ids": [],
          "sections_referenced_in_text": []}

    def add(key, val):
        if val and val not in ev[key]:
            ev[key].append(val)

    for step in trace:
        out = step["output"]
        if not isinstance(out, dict) or "error" in out:
            continue
        for r in out.get("results", []):
            add("chunk_ids", r["chunk_id"])
            add("sections", r["section_id"])
            for ref in SECTION_RE.finditer(r["text"].split("\n", 1)[-1]):
                add("sections_referenced_in_text", ref.group(0))
        for r in out.get("matches", []):
            add("incident_ids", r["incident_id"])
        for r in out.get("other_records_at_site", []):
            add("incident_ids", r["incident_id"])
        for a in out.get("artifacts", []):
            add("artifact_ids", a["artifact_id"])
        if out.get("artifact_id"):
            add("artifact_ids", out["artifact_id"])
        if step["tool"] in ("lookup_site", "search_incident_history"):
            sid = out.get("site_id") or out.get("filters", {}).get("site_id")
            add("site_ids", sid)
    return ev


def capabilities_from_trace(trace: list) -> list[str]:
    caps: list[str] = []
    for step in trace:
        for c in TOOL_CAPABILITIES.get(step["tool"], []):
            if c not in caps:
                caps.append(c)
    return caps
