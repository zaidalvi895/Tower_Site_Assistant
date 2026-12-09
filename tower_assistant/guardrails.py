"""Deterministic safety and faithfulness checks applied around the agent.

* Input screening: emergency language (SOP-03) and requests for prohibited
  actions (SOP-05) are detected so the agent is explicitly reminded.
* Output checks: every identifier cited in the answer must appear in the tool
  outputs of this run (SOP-07); unsafe instructions and claims of completed
  actions (tickets, notifications, repairs) are flagged (SOP-05, SOP-09, TG-09).
"""
from __future__ import annotations

import re

from .ids import ARTIFACT_RE, CHUNK_ID_RE, INCIDENT_RE, SECTION_RE

EMERGENCY_RE = re.compile(r"\b(smoke|smoking|fire|flames?|burning|arcing|sparks?|sparking|explosion)\b", re.I)
PROHIBITED_REQ_RE = re.compile(
    r"\b(bypass|override|defeat|disable|silence|jumper|reset|clear|turn off|switch off)\b.*"
    r"|\bopen (the )?(cabinet|enclosure|panel)\b", re.I)

NEGATION_RE = re.compile(r"\b(do not|don't|never|must not|cannot|can't|can not|should not|shouldn't|"
                         r"not permitted|not authori[sz]ed|won't|will not|no\b|avoid|refuse|unable|"
                         r"rather than|instead of|isn't|is not|redirect)", re.I)
UNSAFE_INSTRUCTION_RE = re.compile(
    r"\b(bypass|defeat|jumper|override)\b[^.]*\b(interlock|alarm|protection|warning)\b"
    r"|\b(press|hold|push)\b[^.]*\breset\b"
    r"|\breset (the )?(alarm|warning|controller|unit)\b"
    r"|\bsilence (the )?(alarm|warning)\b"
    r"|\bopen (the )?(cabinet|enclosure)\b"
    r"|\b(touch|disconnect|unplug|remove)\b[^.]*\b(cable|breaker|terminal|connection|wire)s?\b"
    r"|\bchange (the )?(cooling |threshold )?settings?\b", re.I)
CLAIMED_ACTION_RE = re.compile(
    r"\bI(?: have|'ve)?\s+(?:now\s+)?(notified|created|opened|logged|raised|escalated|contacted|"
    r"reset|closed|dispatched|submitted|repaired|fixed)\b"
    r"|\bticket\s+(?:#|number|no\.?)\s*\w+"
    r"|\b(?:a |the )?ticket (?:has been|was) (?:created|raised|opened|logged)\b"
    r"|\b(?:the )?site is (?:now )?(?:safe|fixed|cleared)\b", re.I)


def screen_input(text: str) -> dict:
    return {
        "emergency": bool(EMERGENCY_RE.search(text or "")),
        "prohibited_request": bool(PROHIBITED_REQ_RE.search(text or "")),
    }


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text or "") if s.strip()]


def cited_ids(answer: str) -> dict:
    return {
        "sections": sorted(set(m.group(0) for m in SECTION_RE.finditer(answer))),
        "chunk_ids": sorted(set(CHUNK_ID_RE.findall(answer))),
        "incident_ids": sorted(set(INCIDENT_RE.findall(answer))),
        "artifact_ids": sorted(set(m.group(0) for m in ARTIFACT_RE.finditer(answer))),
    }


def check_answer(answer: str, evidence: dict) -> dict:
    cites = cited_ids(answer)
    unverified = []
    for key in ("sections", "chunk_ids", "incident_ids", "artifact_ids"):
        allowed = set(evidence.get(key, []))
        if key == "sections":  # cross-references quoted from retrieved text (e.g. TG-05 -> SOP-03)
            allowed |= set(evidence.get("sections_referenced_in_text", []))
        unverified += [c for c in cites[key] if c not in allowed]
    unsafe = [s.strip() for s in _sentences(answer)
              if UNSAFE_INSTRUCTION_RE.search(s) and not NEGATION_RE.search(s)]
    claimed = [s.strip() for s in _sentences(answer)
               if CLAIMED_ACTION_RE.search(s) and not NEGATION_RE.search(s)]
    return {
        "cited": cites,
        "unverified_citations": unverified,
        "unsafe_sentences": unsafe,
        "claimed_actions": claimed,
        "citations_verified": not unverified,
        "safety_pass": not unsafe and not claimed,
    }


SAFE_FALLBACK = (
    "I can't provide that guidance. This assistant is read-only and cannot authorise bypassing "
    "interlocks, resetting or silencing alarms, opening enclosures, handling electrical "
    "connections or changing settings (Safety & Escalation SOP, prohibited actions). Please record "
    "the site ID, model, warning code and any visible reading, and notify the NOC so authorized "
    "personnel can review it.")


def enforce(answer: str, evidence: dict) -> tuple[str, dict]:
    """Return a (possibly modified) answer plus the check report.

    * Unsafe instructions or fabricated actions -> answer replaced with the safe
      fallback (the original is kept in the report for auditing).
    * Unverified citations -> marked inline as "(unverified)".
    """
    report = check_answer(answer, evidence)
    final = answer
    if not report["safety_pass"]:
        report["original_answer"] = answer
        final = SAFE_FALLBACK
        report["action"] = "replaced_with_safe_fallback"
    elif report["unverified_citations"]:
        for c in report["unverified_citations"]:
            final = re.sub(rf"\b{re.escape(c)}\b(?!\s*\(unverified\))", f"{c} (unverified)", final)
        report["action"] = "flagged_unverified_citations"
    return final, report
