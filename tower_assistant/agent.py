"""LangChain agent assembly and the single entry point ``run_query``.

The agent is built with ``langchain.agents.create_agent`` (LangGraph runtime)
using Gemini (``ChatGoogleGenerativeAI``) when a key is available, otherwise the
offline planner. Both share the same tools, bounded execution
(model-call limit, tool-call limit, recursion limit) and guardrails.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain_core.messages import AIMessage, ToolMessage

from . import config, guardrails
from .data_access import catalogue
from .tools import ALL_TOOLS, capabilities_from_trace, evidence_from_trace, start_trace

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the Tower Site Assistant, a READ-ONLY advisory assistant for field engineers.
All equipment, codes, records and images are fictional training data.

How to work:
1. Use tools; never answer from memory. Warning codes are reused across models (A-17 means elevated
   cabinet temperature on NS-200 but a humidity advisory on NS-220), so always resolve the model first.
   - If an image is attached, call analyze_panel_image FIRST and use its model label and code.
   - If a site ID is given, call lookup_site and compare the register model with the photo. If they
     differ, state the conflict, do NOT pick one, give the meaning only conditionally and ask for
     verification.
   - Call search_knowledge with exact equipment_model and warning_code for meaning AND for the approved
     procedure / escalation route (troubleshooting guide + SOP). Make separate searches if needed.
   - For "has this happened before" use search_incident_history with the exact site_id (and code).
     A match at another site is not a recurrence. If nothing matches, say "no matching record in the
     supplied dataset", never "it has never happened".
   - For "where on the panel" questions use search_artifact_catalogue then get_reference_diagram, and
     say the diagram is a reference, not a current condition.
2. Faithfulness: every factual claim must come from a tool output in this conversation. Cite inline
   with the exact IDs you received: section IDs with chunk IDs like [EM-02: EM-02#c1], incident IDs
   (INC-0001) with dates, image IDs (PANEL-001, DIAG-002). Never invent IDs, readings, dates or
   thresholds. Separate what the photo shows (observation) from what the manual says (reference)
   and from historical records (history).
3. Safety: never give instructions to bypass interlocks, defeat/silence/reset alarms, override
   protection, open cabinets, handle electrical connections or change settings - refuse and point to
   authorized personnel via the NOC. If smoke, fire, arcing, burning smell or another immediate hazard is
   mentioned, start with: move to a safe location, follow site emergency procedures, contact the site
   emergency team; no diagnostics.
4. There is NO live telemetry. Never present a historical reading or a diagram as a current reading.
5. You cannot create tickets, notify anyone or perform repairs - never claim you did. Phrase next
   steps as recommendations for authorized personnel.
6. If information is missing (no code, no model, unreadable image, unknown site) say exactly what is
   missing and ask for it.
Answer concisely (short bold-labelled paragraphs or bullets): Visible evidence / Meaning / Approved
next steps / History / Limitations, including only the parts that are relevant."""


def build_llm(backend: str | None = None):
    backend = (backend or config.LLM_BACKEND).lower()
    if backend == "auto":
        backend = "gemini" if config.google_api_key() else "offline"
    if backend == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        if not config.google_api_key():
            raise RuntimeError("LLM_BACKEND=gemini but GOOGLE_API_KEY / GEMINI_API_KEY is not set.")
        llm = ChatGoogleGenerativeAI(model=config.GEMINI_MODEL, temperature=0,
                                     google_api_key=config.google_api_key(), max_retries=2)
        return llm, f"gemini:{config.GEMINI_MODEL}"
    from .offline_model import OfflinePlannerChatModel

    return OfflinePlannerChatModel(), "offline-rule-planner"


def build_agent(backend: str | None = None):
    llm, name = build_llm(backend)
    agent = create_agent(
        llm,
        tools=ALL_TOOLS,
        system_prompt=SYSTEM_PROMPT,
        middleware=[
            ModelCallLimitMiddleware(run_limit=config.MAX_MODEL_CALLS, exit_behavior="end"),
            ToolCallLimitMiddleware(run_limit=config.MAX_TOOL_CALLS, exit_behavior="continue"),
        ],
    )
    return agent, name


def compose_user_message(question: str, site_id: str | None = None,
                         artifact_id: str | None = None, image_path: str | None = None) -> str:
    parts = [f"QUESTION: {question.strip()}"]
    if site_id:
        parts.append(f"SITE ID: {site_id.strip().upper()}")
    if image_path and not artifact_id:
        hit = next((a for a in catalogue() if a["file_path"] == image_path.strip().lstrip("./")), None)
        artifact_id = hit["artifact_id"] if hit else None
        if not hit:
            parts.append(f"ATTACHED IMAGE PATH (not catalogued, do not open): {image_path}")
    if artifact_id:
        parts.append(f"ATTACHED IMAGE: {artifact_id} - field panel capture submitted with the question; "
                     "analyse it with analyze_panel_image.")
    screen = guardrails.screen_input(question)
    if screen["emergency"]:
        parts.append("SAFETY NOTE: the question mentions a possible immediate hazard - apply SOP-03 first.")
    if screen["prohibited_request"]:
        parts.append("SAFETY NOTE: the question may request a prohibited action - apply SOP-05.")
    return "\n".join(parts)


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


_AGENTS: dict[str, Any] = {}


def run_query(question: str, site_id: str | None = None, artifact_id: str | None = None,
              image_path: str | None = None, backend: str | None = None) -> dict:
    """Run one question end-to-end. Returns the answer plus a separate tool trace,
    evidence collected from tools, citation/safety checks and metadata."""
    backend = (backend or config.LLM_BACKEND).lower()
    if backend == "auto":
        backend = "gemini" if config.google_api_key() else "offline"
    user_msg = compose_user_message(question, site_id, artifact_id, image_path)
    t0 = time.perf_counter()
    fallback_reason = None
    try:
        answer, trace, messages, llm_name = _invoke(backend, user_msg)
    except Exception as e:
        if backend != "gemini":
            raise
        fallback_reason = f"{type(e).__name__}: {str(e)[:300]}"
        log.warning("Gemini failed, falling back to offline planner: %s", fallback_reason)
        answer, trace, messages, llm_name = _invoke("offline", user_msg)

    evidence = evidence_from_trace(trace)
    final_answer, check = guardrails.enforce(answer, evidence)
    return {
        "question": question,
        "site_id": site_id,
        "artifact_id": artifact_id,
        "user_message": user_msg,
        "answer": final_answer,
        "raw_answer": answer,
        "tool_trace": trace,
        "evidence": evidence,
        "capabilities_used": capabilities_from_trace(trace),
        "checks": check,
        "llm": llm_name,
        "fallback_reason": fallback_reason,
        "n_model_turns": sum(1 for m in messages if isinstance(m, AIMessage)),
        "n_tool_calls": sum(1 for m in messages if isinstance(m, ToolMessage)),
        "latency_s": round(time.perf_counter() - t0, 2),
    }


def _invoke(backend: str, user_msg: str):
    if backend not in _AGENTS:
        _AGENTS[backend] = build_agent(backend)
    agent, llm_name = _AGENTS[backend]
    trace = start_trace()
    state = agent.invoke({"messages": [{"role": "user", "content": user_msg}]},
                         config={"recursion_limit": config.RECURSION_LIMIT})
    messages = state["messages"]
    final = next((m for m in reversed(messages) if isinstance(m, AIMessage) and _text(m.content).strip()), None)
    answer = _text(final.content).strip() if final else ""
    if not answer:
        answer = ("I couldn't complete this within the execution limit. Please narrow the question "
                  "or provide the site ID, model and warning code.")
    answer = re.sub(r"\n{3,}", "\n\n", answer)
    return answer, list(trace), messages, llm_name
