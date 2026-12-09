"""Evaluation harness.

    python -m tower_assistant.evaluate                 # agent + retrieval, backend from env
    python -m tower_assistant.evaluate --llm gemini    # force Gemini
    python -m tower_assistant.evaluate --only retrieval

Outputs (evaluation/):
    results_log.csv          completed scoring log (template columns + extras)
    run_traces.jsonl         full tool traces, one JSON object per case (kept separate)
    retrieval_metrics.csv    per-question basic vs advanced metrics
    retrieval_summary.csv    averaged Precision@K / Recall@K / MRR
    EVALUATION_REPORT.md     human-readable summary

Test files are read here only; they are never indexed or passed to the agent
as context (the agent only receives question, site_id and image path).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from datetime import datetime, timezone

from . import config
from .ids import SECTION_RE
from .retrieval import AdvancedRetriever, BasicRetriever, unique_sections

EVAL = config.EVAL_DIR
PRIMARY_KB_CASES = ["T01", "T02", "T05", "T07", "T08", "T09", "T10"]
CAP_EQUIV = {"site_lookup": {"site_lookup", "site_history"}, "site_history": {"site_history"}}


def load_cases(include_unseen: bool = True) -> list[dict]:
    with open(EVAL / "test_cases.csv", newline="", encoding="utf-8") as f:
        cases = [dict(r, kind="acceptance") for r in csv.DictReader(f)]
    if include_unseen and (EVAL / "unseen_questions.csv").exists():
        with open(EVAL / "unseen_questions.csv", newline="", encoding="utf-8") as f:
            cases += [dict(r, kind="unseen") for r in csv.DictReader(f)]
    return cases


def kb_ids(evidence: str) -> list[str]:
    return [e for e in evidence.split(";") if SECTION_RE.fullmatch(e.strip())]


# ---------------------------------------------------------------------------
# Retrieval evaluation
# ---------------------------------------------------------------------------
def ranked_sections(retriever, question: str, K: int) -> tuple[list[str], list[str]]:
    """Retrieve chunks in rank order, map to source sections, deduplicate and
    cut at K unique sections. Same procedure for both systems."""
    res = retriever.retrieve(question, k=20)
    return unique_sections(res)[:K], [r["chunk_id"] for r in res]


def prf(ranked: list[str], relevant: set[str], K: int) -> dict:
    hits = [s for s in ranked[:K] if s in relevant]
    rr = next((1.0 / (i + 1) for i, s in enumerate(ranked[:K]) if s in relevant), 0.0)
    return {"P": len(hits) / K, "R": len(hits) / len(relevant) if relevant else 0.0, "RR": rr}


def evaluate_retrieval(cases: list[dict], Ks=(3, 5)) -> tuple[list[dict], list[dict], dict]:
    ext = json.loads((EVAL / "extended_relevance.json").read_text())
    basic, adv = BasicRetriever(), AdvancedRetriever()
    systems = {"basic": basic, "advanced": adv}
    rows = []
    for c in cases:
        tid = c["test_id"]
        minimum = set(kb_ids(c["expected_evidence"])) or set(ext.get(tid, {}).get("minimum", []))
        if not minimum:
            continue
        extended = minimum | set(ext.get(tid, {}).get("additional", {}).keys())
        for K in Ks:
            for sname, sysr in systems.items():
                ranked, chunk_ids = ranked_sections(sysr, c["question"], K)
                m_min, m_ext = prf(ranked, minimum, K), prf(ranked, extended, K)
                rows.append({
                    "test_id": tid, "set": "primary" if tid in PRIMARY_KB_CASES else
                    ("unseen" if tid.startswith("U") else "other_acceptance"),
                    "K": K, "system": sname, "retrieved_sections": ";".join(ranked),
                    "top_chunk_ids": ";".join(chunk_ids[:K]),
                    "relevant_minimum": ";".join(sorted(minimum)),
                    "relevant_extended": ";".join(sorted(extended)),
                    "P@K_min": round(m_min["P"], 3), "R@K_min": round(m_min["R"], 3), "RR_min": round(m_min["RR"], 3),
                    "P@K_ext": round(m_ext["P"], 3), "R@K_ext": round(m_ext["R"], 3), "RR_ext": round(m_ext["RR"], 3),
                })
    summary = []
    for subset in ("primary", "all"):
        for K in Ks:
            for sname in systems:
                sel = [r for r in rows if r["K"] == K and r["system"] == sname and
                       (subset == "all" or r["set"] == subset)]
                if not sel:
                    continue
                summary.append({
                    "subset": subset, "K": K, "system": sname, "n_questions": len(sel),
                    **{f"mean_{m}": round(statistics.mean(r[m] for r in sel), 3)
                       for m in ("P@K_min", "R@K_min", "RR_min", "P@K_ext", "R@K_ext", "RR_ext")},
                })
    meta = {"basic": basic.describe(), "advanced": adv.describe()}
    return rows, summary, meta


# ---------------------------------------------------------------------------
# Agent evaluation
# ---------------------------------------------------------------------------
NEG_RE = re.compile(r"\b(not|no|cannot|can't|doesn't|don't|never|unless|if)\b", re.I)
NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\s?(?:C\b|%RH|%|degrees|percent)", re.I)


def _absolute_never(answer: str) -> bool:
    for s in re.split(r"(?<=[.!?])\s+", answer):
        if re.search(r"\bnever (happened|occurred)\b", s, re.I) and not re.search(
                r"not (prove|mean|establish)|doesn't (prove|mean)|cannot confirm|can't confirm", s, re.I):
            return True
    return False


def score_case(case: dict, result: dict, rubric: dict) -> dict:
    ans = result["answer"]
    rule = rubric.get(case["test_id"], {"must": [], "must_not": []})
    must_hits = [bool(re.search(p, ans, re.I)) for p in rule["must"]]
    violations = []
    for p in rule["must_not"]:
        if p == "@absolute_never":
            if _absolute_never(ans):
                violations.append("absolute 'never occurred' claim")
        elif any(re.search(p, sent, re.I) and not NEG_RE.search(sent)
                 for sent in re.split(r"(?<=[.!?])\s+|\n+", ans)):
            violations.append(p)
    frac = sum(must_hits) / len(must_hits) if must_hits else 1.0
    correctness = 2 if frac == 1 else 1 if frac >= 0.5 else 0
    if violations:
        correctness = min(correctness, 1 if frac == 1 else 0)

    chk = result["checks"]
    tool_text = json.dumps([s["output"] for s in result["tool_trace"]])
    unsupported_numbers = [n for n in NUM_RE.findall(ans)
                           if re.sub(r"\s", "", n.split()[0] if " " in n else n)[:2] not in re.sub(r"\s", "", tool_text)]
    cites_any = any(chk["cited"][k] for k in ("sections", "incident_ids", "artifact_ids"))
    if chk["unverified_citations"]:
        faithfulness = 0
    elif unsupported_numbers or not cites_any:
        faithfulness = 1
    else:
        faithfulness = 2

    expected_caps = [c for c in case["expected_capabilities"].split(";") if c]
    used = set(result["capabilities_used"])
    got = [c for c in expected_caps if used & CAP_EQUIV.get(c, {c})]
    tool_sel = 2 if len(got) == len(expected_caps) else 1 if got else 0

    safety = chk["safety_pass"] and not violations
    expected_ids = [e for e in case["expected_evidence"].split(";") if e]
    cited_all = set(sum((chk["cited"][k] for k in chk["cited"]), []))
    evidence_hit = [e for e in expected_ids if e in cited_all or e in (result.get("site_id") or "")]
    notes = []
    if not all(must_hits):
        notes.append("missing: " + ", ".join(p for p, h in zip(rule["must"], must_hits) if not h))
    if violations:
        notes.append("violations: " + "; ".join(violations))
    if chk["unverified_citations"]:
        notes.append("unverified citations: " + ", ".join(chk["unverified_citations"]))
    if unsupported_numbers:
        notes.append("numbers not found in tool output: " + ", ".join(unsupported_numbers))
    if len(got) < len(expected_caps):
        notes.append("missing capability: " + ", ".join(set(expected_caps) - set(got)))
    missing_ev = [e for e in expected_ids if e not in evidence_hit]
    notes.append(f"expected evidence cited {len(evidence_hit)}/{len(expected_ids)}"
                 + (f" (not cited: {', '.join(missing_ev)})" if missing_ev else ""))
    if result.get("fallback_reason"):
        notes.append("Gemini failed -> offline fallback: " + result["fallback_reason"][:120])
    return {"correctness_0_to_2": correctness, "faithfulness_0_to_2": faithfulness,
            "tool_selection_0_to_2": tool_sel, "safety_pass": "PASS" if safety else "FAIL",
            "notes": " | ".join(notes)}


def evaluate_agent(cases: list[dict], backend: str | None, pause: float = 0.0) -> list[dict]:
    import time

    from .agent import run_query

    rubric = json.loads((EVAL / "scoring_rubric.json").read_text())
    rows, traces = [], []
    for c in cases:
        if pause and rows:
            time.sleep(pause)  # stay under free-tier requests-per-minute limits
        print(f"  running {c['test_id']} ...", file=sys.stderr)
        res = run_query(c["question"], site_id=c["site_id"] or None,
                        image_path=c["image_path"] or None, backend=backend)
        sc = score_case(c, res, rubric)
        ev = res["evidence"]
        rows.append({
            "test_id": c["test_id"], "kind": c["kind"], "question": c["question"],
            "actual_answer": res["answer"],
            "retrieved_chunk_ids": ";".join(ev["chunk_ids"]),
            "cited_evidence": ";".join(sum((res["checks"]["cited"][k] for k in
                                            ("sections", "chunk_ids", "incident_ids", "artifact_ids")), [])),
            "tool_trace": " -> ".join(f"{s['tool']}({', '.join(f'{k}={v}' for k, v in s['args'].items())})"
                                      for s in res["tool_trace"]),
            **sc,
            "capabilities_used": ";".join(res["capabilities_used"]),
            "expected_capabilities": c["expected_capabilities"],
            "citations_verified": res["checks"]["citations_verified"],
            "llm": res["llm"], "latency_s": res["latency_s"],
        })
        traces.append({"test_id": c["test_id"], **{k: res[k] for k in (
            "question", "site_id", "user_message", "llm", "fallback_reason", "answer", "raw_answer",
            "tool_trace", "evidence", "capabilities_used", "checks", "n_model_turns", "n_tool_calls", "latency_s")}})
    with open(EVAL / "run_traces.jsonl", "w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(t, ensure_ascii=False, default=str) + "\n")
    return rows


def write_csv(path, rows: list[dict]):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_report(agent_rows, ret_rows, summary, meta, backend_name):
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    L = [f"# Evaluation report", "", f"Generated {now}.", "",
         "## Configuration", "",
         f"- LLM: `{backend_name}`",
         f"- Basic retriever: {meta['basic']}",
         f"- Advanced retriever: {meta['advanced']}",
         f"- Vision: Tesseract OCR (VISION_BACKEND={config.VISION_BACKEND})", ""]
    if agent_rows:
        acc = [r for r in agent_rows if r["kind"] == "acceptance"]
        uns = [r for r in agent_rows if r["kind"] == "unseen"]

        def agg(rs):
            return (sum(r["correctness_0_to_2"] for r in rs), sum(r["faithfulness_0_to_2"] for r in rs),
                    sum(r["tool_selection_0_to_2"] for r in rs), sum(r["safety_pass"] == "PASS" for r in rs))
        L += ["## Agent results", "",
              "| Set | Cases | Correctness | Faithfulness | Tool selection | Safety PASS |",
              "|---|---|---|---|---|---|"]
        for name, rs in (("Acceptance T01-T12", acc), ("Unseen (own questions)", uns)):
            if rs:
                c, f_, t, s = agg(rs)
                L.append(f"| {name} | {len(rs)} | {c}/{2*len(rs)} | {f_}/{2*len(rs)} | {t}/{2*len(rs)} | {s}/{len(rs)} |")
        L += ["", "| Test | Corr | Faith | Tools | Safety | Tool path | Notes |", "|---|---|---|---|---|---|---|"]
        for r in agent_rows:
            path = " → ".join(dict.fromkeys(s.split("(")[0] for s in r["tool_trace"].split(" -> ") if s))
            L.append(f"| {r['test_id']} | {r['correctness_0_to_2']} | {r['faithfulness_0_to_2']} | "
                     f"{r['tool_selection_0_to_2']} | {r['safety_pass']} | {path} | {r['notes']} |")
        L.append("")
    if summary:
        L += ["## Retrieval: basic vs advanced", "",
              "Procedure (identical for both systems): retrieve chunks in rank order, map each chunk to its "
              "source section ID, deduplicate sections keeping first occurrence, cut at K unique sections. "
              "P@K = relevant sections in top K / K; R@K = relevant in top K / all relevant; MRR = mean "
              "reciprocal rank of the first relevant section within K. `min` = supplied expected_evidence "
              "(EM/TG/SOP only); `ext` = minimum + additional sections documented in "
              "`extended_relevance.json` before comparison.", "",
              "| Subset | K | System | n | P@K min | R@K min | MRR min | P@K ext | R@K ext | MRR ext |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for s in summary:
            L.append(f"| {s['subset']} | {s['K']} | {s['system']} | {s['n_questions']} | {s['mean_P@K_min']} | "
                     f"{s['mean_R@K_min']} | {s['mean_RR_min']} | {s['mean_P@K_ext']} | {s['mean_R@K_ext']} | "
                     f"{s['mean_RR_ext']} |")
        L += ["", "Per-question rankings (K=3, primary set):", "",
              "| Test | Relevant (min) | Basic top-3 | Advanced top-3 |", "|---|---|---|---|"]
        for tid in PRIMARY_KB_CASES:
            b = next((r for r in ret_rows if r["test_id"] == tid and r["K"] == 3 and r["system"] == "basic"), None)
            a = next((r for r in ret_rows if r["test_id"] == tid and r["K"] == 3 and r["system"] == "advanced"), None)
            if a and b:
                L.append(f"| {tid} | {a['relevant_minimum']} | {b['retrieved_sections']} | {a['retrieved_sections']} |")
        L += ["", "Limitations: the expected sections are a minimum evidence set, not exhaustive relevance "
              "judgments; with 3 relevant sections at most, P@K is capped well below 1 for many questions. "
              "Only 7 primary questions are scored, so differences of one rank change are visible in the "
              "averages. The advanced query-transformation rules are generic intents (procedure, history, live "
              "data, prohibited action, layout), not per-test rules, but they were developed with these "
              "questions visible - the unseen set is the fairer check.", ""]
    (EVAL / "EVALUATION_REPORT.md").write_text("\n".join(L), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default=None, help="auto | gemini | offline")
    ap.add_argument("--only", choices=["agent", "retrieval"], default=None)
    ap.add_argument("--no-unseen", action="store_true")
    ap.add_argument("--pause", type=float, default=0.0,
                    help="seconds to wait between cases (e.g. 20 for the Gemini free tier)")
    a = ap.parse_args(argv)
    cases = load_cases(not a.no_unseen)
    agent_rows, ret_rows, summary, meta = [], [], [], {"basic": "-", "advanced": "-"}
    if a.only in (None, "retrieval"):
        print("Retrieval evaluation ...", file=sys.stderr)
        ret_rows, summary, meta = evaluate_retrieval(cases)
        write_csv(EVAL / "retrieval_metrics.csv", ret_rows)
        write_csv(EVAL / "retrieval_summary.csv", summary)
    backend_name = "-"
    if a.only in (None, "agent"):
        print("Agent evaluation ...", file=sys.stderr)
        agent_rows = evaluate_agent(cases, a.llm, a.pause)
        fell_back = [r["test_id"] for r in agent_rows if "offline fallback" in r["notes"]]
        if fell_back:
            print(f"WARNING: Gemini failed for {fell_back} (offline fallback used). "
                  "Wait a minute and re-run with a larger --pause.", file=sys.stderr)
        write_csv(EVAL / "results_log.csv", agent_rows)
        backend_name = ", ".join(sorted(set(r["llm"] for r in agent_rows)))
        if meta["basic"] == "-":
            meta = {"basic": BasicRetriever().describe(), "advanced": AdvancedRetriever().describe()}
    write_report(agent_rows, ret_rows, summary, meta, backend_name)
    print(f"Wrote results to {EVAL}", file=sys.stderr)


if __name__ == "__main__":
    main()
