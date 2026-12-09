"""Optional: expose the read-only lookup tools over MCP (stdio).

    pip install mcp
    python mcp_server.py            # stdio transport, e.g. for Claude Desktop / MCP Inspector

Only read-only tools are exposed: knowledge search, site lookup, incident
history and artifact catalogue search. Works with mcp v1 (FastMCP) and v2 (MCPServer).
"""
from __future__ import annotations

import json

from tower_assistant import data_access
from tower_assistant.tools import get_retriever

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server

server = _Server("tower-site-assistant",
                 instructions="Read-only access to fictional tower-site training data.")


def _safe(fn):
    try:
        return json.dumps(fn(), default=str)
    except ValueError as e:
        return json.dumps({"error": str(e)})


@server.tool()
def search_knowledge(query: str, equipment_model: str | None = None,
                     warning_code: str | None = None, k: int = 4) -> str:
    """Hybrid search over the Equipment Manual, Troubleshooting Guide and Safety SOP."""
    return _safe(lambda: get_retriever().retrieve(query, k=max(1, min(k, 8)),
                                                  model=equipment_model, code=warning_code))


@server.tool()
def lookup_site(site_id: str) -> str:
    """Look up a site in the synthetic site register."""
    return _safe(lambda: data_access.lookup_site(site_id))


@server.tool()
def search_incident_history(site_id: str, warning_code: str | None = None,
                            equipment_model: str | None = None) -> str:
    """Historical (synthetic) incidents for an exact site ID, optionally by code/model."""
    return _safe(lambda: data_access.search_incidents(site_id, warning_code, equipment_model))


@server.tool()
def search_artifact_catalogue(query: str = "", equipment_model: str | None = None,
                              category: str | None = None) -> str:
    """Search reference diagram / field panel metadata."""
    return _safe(lambda: data_access.search_artifacts(query, equipment_model, category))


if __name__ == "__main__":
    server.run()
