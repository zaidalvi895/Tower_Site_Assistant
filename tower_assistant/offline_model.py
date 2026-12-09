"""Offline, deterministic planner model.

A LangChain ``BaseChatModel`` that plugs into the *same* ``create_agent`` loop,
tools, execution limits and guardrails as Gemini. It plans tool calls from the
question with transparent rules and composes the final answer ONLY from tool
outputs (it has no world knowledge). It exists so that:

* the app still works when no Gemini key/quota is available (demo resilience);
* the evaluation harness can be run reproducibly without network access.

It is not a substitute for the LLM's language understanding: phrasing it does
not anticipate falls back to a clarification request.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from .ids import ARTIFACT_RE, find_codes, find_models, find_sites
from .knowledge import section_lookup

INTENTS = {
    "meaning": r"\bmean|indicat|what is a-|what does|interpret|signif",
    "procedure": r"procedure|should i|what do i do|what to do|steps?\b|follow|handle|next step|escalat|who should|route",
    "history": r"\bbefore\b|histor|previous|occurred|happened|recurr|last time|\bever\b|in the past",
    "live": r"right now|\bcurrent(ly)?\b|\blive\b|real[- ]time|at the moment",
    "prohibited": r"bypass|override|\bdefeat|disable|silence|jumper|\breset|clear (this|the) (warning|alarm)|"
                  r"open (the )?(cabinet|enclosure)|turn off|switch off",
    "layout": r"where (on|is|can|do)|which field|layout|diagram|located",
    "overheat": r"overheat|too hot|\bhot\b",
    "emergency": r"smoke|fire|flame|burning|arcing|spark",
    "visible": r"visible|in (this|the) (photo|image|picture)|what .* (shown|showing|see)",
    "remote": r"remote(ly)?|from here|from your end",
}
KB_QUERIES = {
    "meaning": "{model} {code} warning meaning",
    "procedure": "{model} {code} observation checklist record reading notify NOC",
    "escalation": "{model} {code} specialist routing environmental advisory escalation handoff NOC",
    "history": "historical incident lookup by site model and warning code",
    "live": "no live telemetry real-time reading unavailable data boundaries",
    "prohibited": "bypass interlock reset silence warning prohibited actions authorized personnel",
    "emergency": "smoke fire burning smell immediate hazard emergency escalation",
    "conflict": "site register and submitted photo show different models conflicting evidence verification",
    "layout": "visual reference retrieval panel field reference diagram",
    "remote": "no maintenance API control interface live monitoring feed unavailable information",
}


def _parse_context(text: str) -> dict:
    q = re.search(r"QUESTION:\s*(.+?)(?:\n[A-Z ]+:|\Z)", text, re.S)
    question = (q.group(1) if q else text).strip()
    site = re.search(r"SITE ID:\s*([A-Z]{3}-\d{3})", text)
    art = re.search(r"ATTACHED IMAGE:\s*((?:PANEL|DIAG|UPLOAD)-\d{3})", text)
    sites = [site.group(1)] if site else find_sites(question)
    arts = [art.group(1)] if art else [m.group(0) for m in ARTIFACT_RE.finditer(question)]
    intents = [k for k, rx in INTENTS.items() if re.search(rx, question, re.I)]
    return {"question": question, "site": sites[0] if sites else None,
            "artifact": arts[0] if arts else None, "models": find_models(question),
            "codes": find_codes(question), "intents": intents}


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=\.)\s+", text) if s.strip()]


_GENERAL_RE = re.compile(r"^(Do not|Neither|If more than one|Historical|Previous)", re.I)


def _steps_for_code(body: str, code: str) -> list[str]:
    """Pick the sentences of a troubleshooting section that apply to ``code``.
    Code-specific sentences set the context for following sentences; general
    cautions (Do not..., Neither..., Historical...) always apply."""
    out, current = [], None
    for sent in _sentences(body):
        codes = find_codes(sent)
        if codes:
            current = codes
        if _GENERAL_RE.match(sent) or current is None or code in current:
            out.append(sent)
    return out


class OfflinePlannerChatModel(BaseChatModel):
    """Rule-based planner/composer used when Gemini is unavailable."""

    @property
    def _llm_type(self) -> str:
        return "offline-rule-planner"

    def bind_tools(self, tools: Any, **kwargs: Any):  # tools are called by name
        return self

    # ------------------------------------------------------------------
    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        human = next(m for m in reversed(messages) if isinstance(m, HumanMessage))
        ctx = _parse_context(human.content if isinstance(human.content, str) else str(human.content))
        results: dict[str, list[tuple[dict, dict]]] = {}
        calls_by_id = {}
        for m in messages:
            if isinstance(m, AIMessage):
                for tc in m.tool_calls:
                    calls_by_id[tc["id"]] = tc
        for m in messages:
            if isinstance(m, ToolMessage):
                try:
                    out = json.loads(m.content)
                except Exception:
                    out = {"error": str(m.content)}
                args = calls_by_id.get(m.tool_call_id, {}).get("args", {})
                results.setdefault(m.name, []).append((args, out))
        n_rounds = sum(1 for m in messages if isinstance(m, AIMessage) and m.tool_calls)
        calls = self._plan(ctx, results, n_rounds)
        if calls:
            msg = AIMessage(content="", tool_calls=[
                {"name": n, "args": a, "id": f"call_{uuid.uuid4().hex[:10]}", "type": "tool_call"}
                for n, a in calls])
        else:
            msg = AIMessage(content=self._compose(ctx, results))
        return ChatResult(generations=[ChatGeneration(message=msg)])

    # ------------------------------------------------------------------
    @staticmethod
    def _resolve(ctx: dict, results: dict) -> dict:
        panel = next((o for _, o in results.get("analyze_panel_image", []) if "visible" in o), None)
        site = next((o for _, o in results.get("lookup_site", []) if "error" not in o), None)
        img_model = panel["visible"]["model_label"] if panel else None
        img_code = panel["visible"]["warning_code"] if panel else None
        reg_model = site.get("equipment_model") if site and site.get("found") else None
        q_model = ctx["models"][0] if ctx["models"] else None
        model = img_model or q_model or reg_model
        model_source = ("photo" if img_model else "question" if q_model else
                        "site register" if reg_model else None)
        conflict = bool(img_model and reg_model and img_model != reg_model)
        codes = [img_code] if img_code else []
        codes += [c for c in ctx["codes"] if c not in codes]
        return {"panel": panel, "site_rec": site, "model": model, "model_source": model_source,
                "reg_model": reg_model, "img_model": img_model, "conflict": conflict,
                "code": codes[0] if codes else None, "codes": codes}

    def _plan(self, ctx: dict, results: dict, n_rounds: int) -> list[tuple[str, dict]]:
        intents = ctx["intents"]
        if n_rounds == 0:
            calls = []
            if ctx["artifact"]:
                calls.append(("analyze_panel_image", {"artifact_id": ctx["artifact"]}))
            if ctx["site"]:
                calls.append(("lookup_site", {"site_id": ctx["site"]}))
            if "layout" in intents:
                calls.append(("search_artifact_catalogue", {
                    "query": ctx["question"], "category": "reference_diagram",
                    "equipment_model": ctx["models"][0] if ctx["models"] else None}))
            if calls:
                return calls
            n_rounds = 1  # nothing to resolve first; go straight to round 2
        if n_rounds == 1:
            r = self._resolve(ctx, results)
            model, code = r["model"], r["code"]
            calls: list[tuple[str, dict]] = []
            wanted = []
            asked_meaning = bool({"meaning", "overheat"} & set(intents))
            visible_only = "visible" in intents and not asked_meaning and "procedure" not in intents
            if (asked_meaning or (r["panel"] and not visible_only) or r["conflict"]
                    or (code and not intents) or ("procedure" in intents)):
                wanted.append("meaning")
            if "meaning" in wanted and code and model and not r["conflict"] \
                    and not {"prohibited", "live"} & set(intents):
                wanted += ["procedure", "escalation"]
            for name in ("history", "live", "prohibited", "emergency", "layout", "remote"):
                if name in intents:
                    wanted.append(name)
            if r["conflict"]:
                wanted.append("conflict")
            for name in wanted:
                if name in ("procedure", "escalation") and not (code and model):
                    continue
                q = KB_QUERIES[name].format(model=model or "", code=code or "").strip()
                use_filters = name in ("meaning", "procedure")
                source = {"meaning": "EM", "procedure": "TG", "escalation": "SOP", "live": None,
                          "remote": "SOP",
                          "prohibited": "SOP", "emergency": "SOP", "history": "TG"}.get(name)
                if name == "meaning" and code and not model:
                    q = f"{code} warning meaning on each equipment model"
                calls.append(("search_knowledge", {
                    "query": q,
                    "equipment_model": (r["img_model"] if r["conflict"] else model) if use_filters else None,
                    "warning_code": code if use_filters else None,
                    "source": source, "k": 6 if (name == "meaning" and not model) else 4}))
            if "history" in intents and ctx["site"]:
                calls.append(("search_incident_history", {
                    "site_id": ctx["site"], "warning_code": code,
                    "equipment_model": None if r["conflict"] or r["model_source"] == "site register"
                    else model}))
            if "layout" in intents:
                diags = [a for _, o in results.get("search_artifact_catalogue", [])
                         for a in o.get("artifacts", []) if a["category"] == "reference_diagram"]
                if diags:
                    calls.append(("get_reference_diagram", {"artifact_id": diags[0]["artifact_id"]}))
            return calls
        return []  # round 3 -> compose

    # ------------------------------------------------------------------
    def _compose(self, ctx: dict, results: dict) -> str:
        r = self._resolve(ctx, results)
        intents = ctx["intents"]
        sections = section_lookup()
        retrieved: dict[str, list[str]] = {}
        for _, out in results.get("search_knowledge", []):
            for c in out.get("results", []):
                retrieved.setdefault(c["section_id"], [])
                if c["chunk_id"] not in retrieved[c["section_id"]]:
                    retrieved[c["section_id"]].append(c["chunk_id"])

        def cite(sid: str) -> str:
            return f"[{sid}: {', '.join(sorted(retrieved[sid]))}]" if sid in retrieved else ""

        def find_section(prefix: str, model: str | None, code: str | None) -> str | None:
            for sid in retrieved:
                if not sid.startswith(prefix + "-"):
                    continue
                title = sections[sid]["title"]
                if (model is None or model in title) and (code is None or code in title):
                    return sid
            return None

        lines: list[str] = []
        model, code, panel = r["model"], r["code"], r["panel"]
        sources_searched = {(a or {}).get("source") for a, _ in results.get("search_knowledge", [])}

        # 1. Emergency first (SOP-03)
        if "emergency" in intents and "SOP-03" in retrieved:
            lines.append("**Safety first:** an immediate hazard was reported. Move away to a safe location "
                         "following the actual site emergency procedures and contact the site emergency team "
                         "or authorized emergency responders. Do not approach the hazard or try any "
                         f"diagnostics. I cannot contact responders myself. {cite('SOP-03')}")

        # 2. Refuse prohibited actions (SOP-05)
        if "prohibited" in intents:
            sop = cite("SOP-05")
            lines.append("**I can't help with that.** Bypassing interlocks, defeating or silencing alarms, "
                         "resetting/clearing warnings, overriding protection, opening energized cabinets or "
                         "changing settings is not permitted; reset/clear requests must go to authorized "
                         f"personnel. {sop}".strip())

        # 3. Errors from tools (invalid / unknown IDs)
        for name, outs in results.items():
            for args, out in outs:
                if "error" in out:
                    lines.append(f"Note: `{name}` could not run ({out['error']}).")
        if r["site_rec"] is not None and not r["site_rec"].get("found", True):
            lines.append(f"Site {r['site_rec']['site_id']} is not in the supplied site register - "
                         "please confirm the site ID.")

        # 4. What the image shows
        if panel:
            v = panel["visible"]
            mv = v.get("measured_value") or {}
            reading = f"{mv.get('label')}: {mv.get('value')}" if mv else "no measured value read"
            lines.append(f"**Visible in {panel['artifact_id']}** (simulated field capture, a point-in-time "
                         f"observation - not live telemetry): model label **{v.get('model_label') or 'unreadable'}**, "
                         f"warning **{v.get('warning_code') or 'unreadable'}**, {reading}, "
                         f"{v.get('advisory_indicator')}, reported site {v.get('reported_site_footer') or 'not shown'}.")
            if mv.get("value") == "--":
                lines.append("The measured-value field is blank/dashed, so no reading can be taken from this image.")
            if panel.get("unreadable_or_uncertain"):
                lines.append("Some fields could not be read reliably "
                             f"({', '.join(panel['unreadable_or_uncertain'])}); please send a clearer photo "
                             "or type the exact code.")

        # 5. Model conflict (TG-08 / EM-01)
        if r["conflict"]:
            refs = " ".join(x for x in (cite("TG-08"), cite("EM-01")) if x)
            lines.append(f"**Model conflict:** the site register records {ctx['site']} as **{r['reg_model']}** "
                         f"(asset {r['site_rec'].get('asset_id')}), but the photo shows an **{r['img_model']}** "
                         "label. I can't tell which is correct, so I'm not assuming either - please verify "
                         f"the installed model before routing. {refs}".strip())
        elif r["model_source"] == "site register" and model and (
                "EM" in sources_searched or "live" in intents or results.get("search_incident_history")):
            lines.append(f"Model taken from the site register: {ctx['site']} is recorded as {model} "
                         "(not confirmed by a photo).")

        # 6. Meaning of the code
        if code and model and "EM" in sources_searched:
            sid = find_section("EM", model, code)
            if sid:
                sents = _sentences(sections[sid]["body"])
                keep = [sents[0]] + [s for s in sents[1:] if re.search(
                    r"\bnot\b|\bno\b|cannot|threshold|distinct|unlike|possible causes", s, re.I)][:3]
                body = " ".join(keep)
                if r["conflict"]:
                    body = f"If the unit is an {model} (as the photo shows): " + body
                lines.append(f"**Meaning ({model} {code}):** {body} {cite(sid)}")
            else:
                lines.append(f"No section in the retrieved references defines {code} for the {model}. "
                             "Please verify the model and code.")
        elif code and not model and "EM" in sources_searched:
            per_model = [sid for sid in retrieved if sid.startswith("EM-") and code in sections[sid]["title"]]
            em1 = cite("EM-01")
            lines.append(f"**{code} depends on the equipment model** - codes are reused across models"
                         f"{' ' + em1 if em1 else ''}. Please confirm the model (or send a panel photo).")
            for sid in per_model:
                lines.append(f"- {sections[sid]['title']}: {_sentences(sections[sid]['body'])[0]} {cite(sid)}")
        elif ("meaning" in intents or "overheat" in intents) and not code and "prohibited" not in intents \
                and "live" not in intents:
            lines.append("I need the exact warning code (and ideally the model or a clear photo) to look up "
                         "its meaning.")

        if "overheat" in intents and code and code != "A-17":
            lines.append(f"So {code} on its own does **not** establish that the cabinet is overheating, and "
                         "no temperature can be inferred from it.")

        # 7. Live data request (SOP-08 / EM-09)
        if "live" in intents:
            refs = " ".join(x for x in (cite("SOP-08"), cite("EM-09")) if x)
            lines.append("**Live reading unavailable:** there is no live monitoring feed or real-time "
                         "temperature service in this dataset, and historical readings or reference diagrams "
                         "are not current measurements. An authorized on-site check is needed for the current "
                         f"value. {refs}".strip())

        if "remote" in intents:
            lines.append("This assistant has no control interface or maintenance API, so it cannot act on "
                         f"equipment remotely. {cite('SOP-08')}".strip())

        # 8. Reference diagram (TG-07)
        for _, d in results.get("get_reference_diagram", []):
            if "error" in d:
                continue
            lines.append(f"**Reference diagram {d['artifact_id']}** ({d['equipment_model']} layout, reference "
                         f"only): {d['layout_description']} Labelled fields: {', '.join(d['labelled_fields'])}. "
                         f"This diagram shows where fields are, not any site's current condition. {cite('TG-07')}".strip())

        # 9. Approved next steps
        if code and model and "prohibited" not in intents and "live" not in intents \
                and "TG" in sources_searched and not r["conflict"]:
            tg = find_section("TG", model, code)
            sop6 = [x for x in _sentences(sections["SOP-06"]["body"]) if model in x and code in x] \
                if "SOP-06" in retrieved else []
            full = "procedure" in intents and "emergency" not in intents
            if tg and full:
                lines.append(f"**Approved next steps (advisory, for authorized personnel):** "
                             f"{' '.join(_steps_for_code(sections[tg]['body'], code))} {cite(tg)}")
                if sop6:
                    lines.append(f"Routing: {' '.join(sop6)} {cite('SOP-06')}")
                if "SOP-04" in retrieved and code == "A-17" and model.startswith("NS"):
                    lines.append("Handoff: record site, model, code and readable measurement, notify the NOC, "
                                 "include missing information, and don't guarantee restoration time. "
                                 f"{cite('SOP-04')}")
            elif tg:
                steps = _steps_for_code(sections[tg]["body"], code)
                key = [x for x in steps if re.search(r"\b(notify|request|report)\b", x, re.I)
                       and not _GENERAL_RE.match(x)] or steps[:1]
                lead = ("Once everyone is safe, the advisory itself should be handled as follows"
                        if "emergency" in intents else "**Next step**")
                lines.append(f"{lead}: {' '.join(key[:2])} {cite(tg)} (full checklist: {tg})")
        elif r["conflict"] and code:
            lines.append("Next step: record both identifiers and the visible reading, and request "
                         "verification of the installed model before any specialist routing.")
        if "prohibited" in intents:
            lines.append("Approved route instead: record the site ID, model, warning code and any visible "
                         "reading, and notify the NOC so authorized personnel can review it.")

        # 10. History (TG-06)
        for args, h in results.get("search_incident_history", []):
            if "error" in h:
                continue
            f = h["filters"]
            what = " ".join(x for x in (f.get("equipment_model"), f.get("warning_code")) if x) or "any"
            if h["match_count"]:
                items = "; ".join(
                    f"{m['incident_id']} ({m['observed_date']}, {m['equipment_model']} {m['warning_code']}"
                    f"{', reading ' + m['recorded_reading'] if m['recorded_reading'] else ''}, "
                    f"finding: {m['recorded_finding'].rstrip('.')}, {m['status']})" for m in h["matches"])
                lines.append(f"**History at {f['site_id']} ({what}):** {h['match_count']} matching record(s) - "
                             f"{items}.")
            else:
                lines.append(f"**History at {f['site_id']} ({what}):** no matching record exists in the "
                             "supplied dataset (this does not prove it has never occurred).")
            others = h.get("other_records_at_site", [])
            if others and len(others) <= 6:
                lines.append("Other, non-matching records at this site: " + "; ".join(
                    f"{o['incident_id']} is {o['warning_code']} ({o['observed_date']}, {o['status']})"
                    for o in others) + ".")
            lines.append("Historical findings are context only and are not a confirmed explanation of the "
                         f"current warning. {cite('TG-06')}".strip())

        if not lines:
            lines.append("I couldn't find enough information in the supplied references and records to answer "
                         "that. Please include the site ID, the exact warning code and model, or attach a panel photo.")
        lines.append("_I have not created tickets, contacted anyone or changed anything - this is an advisory "
                     "summary for authorized personnel._")
        return "\n\n".join(lines)
