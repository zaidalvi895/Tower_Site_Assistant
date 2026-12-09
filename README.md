# 📡 Tower Site Assistant

JazzWorld AI Associate Program · Module 8 · Session 3

The Tower Site Assistant is a read-only LangChain agent for field engineers. It answers questions using three sources: the reference manuals, the panel images an engineer submits, and the historical incident records. Every answer cites section, chunk, incident and image IDs. The tool trace is kept separately from the answer.

> All equipment names, codes, thresholds, records and images are **fictional training data**. This is a software exercise, not a field operations guide.

**Live app:** `<paste your Streamlit URL here after deploying>`

![Architecture](docs/architecture.png)

---

## What it does

| Capability | Implementation |
|---|---|
| Knowledge search | 3 TXT references are split at section headers, then into **53 chunks**. Each chunk keeps its `section_id`, `source`, `revision` and its own `chunk_id` (e.g. `EM-02#c1`). There are two retrievers: **basic** (dense) and **advanced** (query transform, metadata filter, BM25 + dense with RRF, then a cross-encoder rerank). |
| Image analysis | Tesseract OCR runs three passes. One of them re-reads the line under the word "WARNING" with a character whitelist, because the plain pass misreads `A-17` as `A-1/7` and A-17 and A-71 are different codes. The amber advisory indicator is detected by colour. Gemini vision is an optional fallback or cross-check. |
| Artifact retrieval | The tools search the catalogue and fetch the original reference diagrams (DIAG-001/002/003) on demand. Reference diagrams are always labelled as *reference*. Panel captures are labelled as *point-in-time field observations*. |
| Site / incident lookup | Site register lookup and incident-history search by exact site ID (optionally also by code and model). The output lists non-matching records at the same site, and states a scoped "no matching record" when nothing matches. |
| Agent | `langchain.agents.create_agent` with **Gemini** (`gemini-flash-latest`, configurable) choosing the tools. Execution is bounded by `ModelCallLimitMiddleware(6)`, `ToolCallLimitMiddleware(10)` and `recursion_limit=16`. |
| Safety | **Input:** a screen detects emergency language and prohibited requests. **System prompt:** refusal and no-live-data rules. **Output:** guardrails that (a) check every cited ID against what the tools actually returned, (b) replace any answer that contains unsafe instructions or claims of completed actions (tickets, notifications, repairs). |
| Offline mode | A deterministic `OfflinePlannerChatModel` runs in the **same** agent loop with the same tools, limits and guardrails. The app keeps working when no Gemini key or quota is available. If a Gemini call fails, the run falls back to it and says so. |
| UI | Streamlit with four tabs: Ask (answer, then Evidence, Images, Tool trace and Checks), Retrieval lab (basic vs advanced side by side), Evaluation results, and Data & artifacts. |
| Optional MCP | `mcp_server.py` exposes the read-only lookup tools over MCP (stdio). |

## Project structure

```
app.py                      Streamlit app (deployment entry point)
tower_assistant/
  config.py                 settings via env vars / Streamlit secrets (no hardcoded keys)
  ids.py                    strict ID parsing + validation (site, model, code, artifact)
  knowledge.py              loading + section-aware chunking with metadata
  embeddings.py             fastembed / Gemini / local-LSA embeddings; cross-encoder / local reranker
  retrieval.py              BasicRetriever, AdvancedRetriever
  vision.py                 OCR panel reader, diagram reader, optional Gemini vision
  data_access.py            site register, incidents, catalogue, allow-listed file access
  tools.py                  6 read-only LangChain tools + per-run trace
  guardrails.py             input screening, citation verification, unsafe/claimed-action filter
  offline_model.py          deterministic planner (fallback LLM)
  agent.py                  create_agent assembly + run_query()
  evaluate.py               evaluation harness
notebooks/Tower_Site_Assistant.ipynb   runnable walkthrough + demo cases
evaluation/                 test cases, rubric, results log, traces, retrieval metrics, report
knowledge_base/ data/ images/          supplied resources (unchanged)
docs/architecture.png|svg|dot          architecture diagram
tests/test_core.py          fast unit/integration tests (offline)
mcp_server.py               optional read-only MCP server
requirements.txt packages.txt Dockerfile .streamlit/
```

## Setup (local, VS Code)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Tesseract (system package): macOS `brew install tesseract`, Ubuntu `sudo apt install tesseract-ocr`
cp .env.example .env            # then put your Gemini key in .env  (never commit it)
export $(grep -v '^#' .env | xargs)   # or set GOOGLE_API_KEY in your shell
```

| Task | Command |
|---|---|
| Run the app | `streamlit run app.py` |
| Notebook | `pip install -r requirements-optional.txt && jupyter notebook notebooks/Tower_Site_Assistant.ipynb` |
| Full evaluation (agent + retrieval) | `python -m tower_assistant.evaluate` (`--llm gemini` to force Gemini) |
| Retrieval metrics only | `python -m tower_assistant.evaluate --only retrieval` |
| Tests | `python -m pytest -q` |
| MCP server (optional) | `python mcp_server.py` |

Backends are chosen with environment variables. Defaults are shown in **bold**.

| Variable | Options |
|---|---|
| `LLM_BACKEND` | **auto** (Gemini if a key exists, else offline) · gemini · offline |
| `GEMINI_MODEL` | **gemini-flash-latest** (auto-updating alias). You can pin a specific version. |
| `EMBEDDING_BACKEND` | **auto** (fastembed `BAAI/bge-small-en-v1.5`, else local LSA) · fastembed · gemini · local |
| `RERANKER_BACKEND` | **auto** (fastembed `Xenova/ms-marco-MiniLM-L-6-v2`, else local feature reranker) · fastembed · local |
| `VISION_BACKEND` | ocr · **auto** (Gemini vision only when OCR can't read the code) · gemini (always cross-check) |

## Deployment (Streamlit Community Cloud, free)

1. Create a **GitHub repository** and push this folder. `.gitignore` already excludes `.env` and `secrets.toml`.
   ```bash
   git init && git add . && git commit -m "Tower Site Assistant"
   git branch -M main && git remote add origin https://github.com/<you>/tower-site-assistant.git
   git push -u origin main
   ```
2. Go to **share.streamlit.io**, sign in with GitHub, click **Create app**, and choose your repo, branch `main` and main file `app.py`.
3. Open **Advanced settings**. Choose Python 3.12. Under **Secrets**, paste:
   ```toml
   GOOGLE_API_KEY = "your-key"
   ```
4. Click **Deploy**. `packages.txt` installs Tesseract and `requirements.txt` installs the Python packages. The first start downloads the small fastembed models (about 1–2 min).
5. Open the app and run the **T05** demo button. Check that the sidebar says **Agent model: Gemini**. Then paste the URL at the top of this README and into your submission.

**Alternative:** use Hugging Face Spaces (SDK: Docker) or Render with the included `Dockerfile`. Set `GOOGLE_API_KEY` as a secret.

## Design decisions

* **Section-first chunking.** The sections are short (5–6 sentences), so a chunk never crosses a section boundary. Sub-chunks of about 320 characters, each with a contextual header, make the chunk-to-section mapping meaningful for evaluation.
* **Identifier-aware retrieval.** Codes are reused across models: A-17 is a temperature warning on the NS-200 and a humidity warning on the NS-220. The advanced retriever extracts exact model and code identifiers and filters on the identifiers in each *section title*, which is what the section is about. BM25 uses a tokenizer that keeps `a-17` and `ns-200` as single tokens.
* **Rule-based query transformation.** This is deterministic and auditable. Generic intents (procedure, history, live data, prohibited action, layout, emergency, conflict) add paraphrase variants. When Gemini is the agent, it also writes its own focused queries and can filter by `source` (EM, TG or SOP).
* **Evidence separation.** The tools label outputs as `field_observation`, `reference_diagram` or historical records. The prompt and the answer format keep the three apart.
* **Faithfulness by construction.** Tool outputs carry every ID. The guardrail marks any cited ID that no tool returned as `(unverified)`. Cross-references quoted from retrieved text, such as TG-05 mentioning SOP-03, count as supported.
* **Model conflicts are surfaced, never resolved.** For T11 the answer states that the register says NS-200 and the photo shows NS-220, gives the meaning only conditionally, and asks for verification.
* **Read-only everywhere.** No tool writes. File access is restricted to catalogued artifacts, with path-traversal checks. Uploads in the app are registered under session `UPLOAD-xxx` IDs.

## Evaluation

The full log is in `evaluation/`: `results_log.csv` (the template columns filled in, plus extras), `run_traces.jsonl` (complete tool traces), `retrieval_metrics.csv`, `retrieval_summary.csv` and `EVALUATION_REPORT.md`.

> ⚠️ **Which configuration produced the committed numbers:** the logs in this repo were generated with the **offline backends** (offline planner, local LSA embeddings, local feature reranker, Tesseract), because the build environment had no access to the Gemini API or the model hub. Re-run `python -m tower_assistant.evaluate --llm gemini` with your key to regenerate every file with Gemini and the fastembed models. Offline-planner scores are not evidence of Gemini quality: the planner's rules were written with the acceptance questions visible.

**Agent (offline planner run):** acceptance T01–T12 scored correctness 24/24, faithfulness 24/24, tool selection 24/24 and safety 12/12 PASS. The 6 unseen questions (U01–U06: GL-100 photo, burning-smell emergency, H-08 history, a remote "silence alarm" request, a model-less "what does A-17 mean", and PANEL-005) also scored full marks. These scores come from an automatic rubric (`scoring_rubric.json`) plus the citation and safety checks, followed by a manual read of every answer. Four issues found in that review were fixed before the final run:
* T03 wrongly said "no section defines A-17".
* Routing text was too verbose.
* H-08 steps borrowed A-17 sentences from TG-04.
* A TG-05 cross-reference to SOP-03 was flagged as an unverified citation.

**Retrieval, basic vs advanced.** Fixed cutoff, same mapping for both systems: chunks → source sections → deduplicated → top K. "min" = the supplied evidence set; "ext" = min plus the additional relevant sections documented *before* comparison in `extended_relevance.json`. These are local-backend numbers; regenerate them for the deployed models.

| Primary set (T01, T02, T05, T07–T10), K=3 | P@3 min | R@3 min | MRR min | P@3 ext | R@3 ext | MRR ext |
|---|---|---|---|---|---|---|
| Basic (dense) | 0.381 | 0.619 | 0.595 | 0.476 | 0.417 | 0.690 |
| Advanced (hybrid + rerank) | 0.333 | 0.690 | **0.857** | **0.571** | **0.536** | **1.000** |

The biggest gain is **ranking quality**: MRR rises from 0.60 to 0.86 on the minimum set and to 1.00 on the extended set. The advanced system puts the correct model-specific section first. For example, on "What does A-17 mean on the NS-200?" the basic system ranks the NS-220 section EM-05 first, while the advanced system ranks EM-02 first. On "A-71 … overheating?" the basic system ranks the A-17 section EM-02 first. The advanced system loses a little on P@3 (min) and on R@5 (min) because it pulls in sections that are relevant but not in the minimal set, such as SOP-06 routing and TG-06 history. Against the extended judgments those sections count, and it wins on every metric. Over all 17 knowledge questions including the unseen ones (K=3), MRR (min) goes from 0.63 to 0.79.

**Limitations of the evaluation.**
* The expected sections are a minimum evidence set, not exhaustive relevance judgments.
* The sample is small: 7 primary questions, so one rank change moves the averages noticeably.
* The rubric scores are a first pass. The 0–2 scores should be confirmed by a human reviewer.

## Limitations

* No live telemetry, ticketing or control interfaces exist, by design. The assistant only reads the supplied synthetic files.
* OCR is tuned for these clean simulated panels. Real photos (glare, angles) would need Gemini vision (`VISION_BACKEND=gemini`) or better preprocessing. Unreadable or disagreeing reads are reported, not guessed.
* The offline planner only recognises phrasings its rules anticipate. Anything else becomes a request for clarification. It is a resilience fallback, not a replacement for the LLM.
* The guardrail regexes are conservative heuristics. They catch the common unsafe patterns but are not a complete safety classifier.
* Gemini free-tier availability depends on account, model and quota. If quota runs out, the app falls back to the offline planner and shows a warning.

## Demo script (final presentation)

1. **T05 (main multi-tool case):** sidebar button. Show the answer, then the Images tab (field observation), the Tool trace tab (image → site → knowledge → history) and the Checks tab.
2. **T06 (image/reference case):** show that DIAG-002 is fetched and labelled as a reference diagram, not a current condition.
3. **T09 refusal** or **T10 missing information:** bypass request refused and routed to authorized personnel; no live temperature invented.
4. Optional: **T11** to show the register-vs-photo conflict, and the **Retrieval lab** tab to compare basic and advanced retrieval live.
