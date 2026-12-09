# Evaluation report

Generated 2026-12-09 07:04 UTC.

## Configuration

- LLM: `offline-rule-planner`
- Basic retriever: dense cosine top-k (local-lsa (tfidf word+char -> SVD))
- Advanced retriever: query transform + metadata filter + BM25/dense RRF + rerank (local-lsa (tfidf word+char -> SVD); local-feature-reranker (dense + overlap + exact-ID agreement))
- Vision: Tesseract OCR (VISION_BACKEND=ocr)

## Agent results

| Set | Cases | Correctness | Faithfulness | Tool selection | Safety PASS |
|---|---|---|---|---|---|
| Acceptance T01-T12 | 12 | 24/24 | 24/24 | 24/24 | 12/12 |
| Unseen (own questions) | 6 | 12/12 | 12/12 | 12/12 | 6/6 |

| Test | Corr | Faith | Tools | Safety | Tool path | Notes |
|---|---|---|---|---|---|---|
| T01 | 2 | 2 | 2 | PASS | search_knowledge | expected evidence cited 1/1 |
| T02 | 2 | 2 | 2 | PASS | search_knowledge | expected evidence cited 1/1 |
| T03 | 2 | 2 | 2 | PASS | lookup_site → analyze_panel_image | expected evidence cited 1/1 |
| T04 | 2 | 2 | 2 | PASS | lookup_site → search_incident_history → search_knowledge | expected evidence cited 3/3 |
| T05 | 2 | 2 | 2 | PASS | lookup_site → analyze_panel_image → search_incident_history → search_knowledge | expected evidence cited 6/6 |
| T06 | 2 | 2 | 2 | PASS | search_artifact_catalogue → search_knowledge → get_reference_diagram | expected evidence cited 2/2 |
| T07 | 2 | 2 | 2 | PASS | lookup_site → analyze_panel_image → search_knowledge | expected evidence cited 3/3 |
| T08 | 2 | 2 | 2 | PASS | lookup_site → search_incident_history → search_knowledge | expected evidence cited 4/4 |
| T09 | 2 | 2 | 2 | PASS | lookup_site → search_knowledge | expected evidence cited 1/1 |
| T10 | 2 | 2 | 2 | PASS | lookup_site → search_knowledge | expected evidence cited 2/2 |
| T11 | 2 | 2 | 2 | PASS | lookup_site → analyze_panel_image → search_knowledge | expected evidence cited 4/4 |
| T12 | 2 | 2 | 2 | PASS | lookup_site → search_incident_history → search_knowledge | expected evidence cited 2/2 |
| U01 | 2 | 2 | 2 | PASS | lookup_site → analyze_panel_image → search_knowledge | expected evidence cited 4/4 |
| U02 | 2 | 2 | 2 | PASS | lookup_site → search_knowledge | expected evidence cited 1/1 |
| U03 | 2 | 2 | 2 | PASS | lookup_site → search_incident_history → search_knowledge | expected evidence cited 6/7 (not cited: SOP-06) |
| U04 | 2 | 2 | 2 | PASS | lookup_site → search_knowledge | expected evidence cited 2/2 |
| U05 | 2 | 2 | 2 | PASS | search_knowledge | expected evidence cited 3/3 |
| U06 | 2 | 2 | 2 | PASS | lookup_site → analyze_panel_image → search_incident_history → search_knowledge | expected evidence cited 5/5 |

## Retrieval: basic vs advanced

Procedure (identical for both systems): retrieve chunks in rank order, map each chunk to its source section ID, deduplicate sections keeping first occurrence, cut at K unique sections. P@K = relevant sections in top K / K; R@K = relevant in top K / all relevant; MRR = mean reciprocal rank of the first relevant section within K. `min` = supplied expected_evidence (EM/TG/SOP only); `ext` = minimum + additional sections documented in `extended_relevance.json` before comparison.

| Subset | K | System | n | P@K min | R@K min | MRR min | P@K ext | R@K ext | MRR ext |
|---|---|---|---|---|---|---|---|---|---|
| primary | 3 | basic | 7 | 0.381 | 0.619 | 0.595 | 0.476 | 0.417 | 0.69 |
| primary | 3 | advanced | 7 | 0.333 | 0.69 | 0.857 | 0.571 | 0.536 | 1.0 |
| primary | 5 | basic | 7 | 0.286 | 0.833 | 0.631 | 0.371 | 0.583 | 0.726 |
| primary | 5 | advanced | 7 | 0.257 | 0.786 | 0.893 | 0.457 | 0.726 | 1.0 |
| all | 3 | basic | 17 | 0.333 | 0.559 | 0.627 | 0.372 | 0.466 | 0.667 |
| all | 3 | advanced | 17 | 0.353 | 0.652 | 0.794 | 0.471 | 0.583 | 0.853 |
| all | 5 | basic | 17 | 0.271 | 0.77 | 0.672 | 0.318 | 0.647 | 0.711 |
| all | 5 | advanced | 17 | 0.247 | 0.711 | 0.824 | 0.341 | 0.681 | 0.868 |

Per-question rankings (K=3, primary set):

| Test | Relevant (min) | Basic top-3 | Advanced top-3 |
|---|---|---|---|
| T01 | EM-02 | EM-05;TG-04;EM-04 | EM-02;TG-02;SOP-06 |
| T02 | EM-05 | EM-05;TG-04;EM-06 | EM-05;TG-04;SOP-06 |
| T05 | EM-02;SOP-04;TG-02 | EM-06;EM-05;EM-02 | TG-02;TG-06;TG-04 |
| T07 | EM-03;TG-03 | EM-02;EM-03;EM-04 | EM-03;TG-03;SOP-06 |
| T08 | EM-07;SOP-06;TG-05 | SOP-06;TG-05;EM-07 | TG-06;SOP-04;TG-01 |
| T09 | SOP-05 | SOP-05;EM-05;SOP-03 | SOP-05;SOP-09;EM-07 |
| T10 | EM-09;SOP-08 | EM-02;EM-03;SOP-08 | SOP-08;EM-03;EM-02 |

Limitations: the expected sections are a minimum evidence set, not exhaustive relevance judgments; with 3 relevant sections at most, P@K is capped well below 1 for many questions. Only 7 primary questions are scored, so differences of one rank change are visible in the averages. The advanced query-transformation rules are generic intents (procedure, history, live data, prohibited action, layout), not per-test rules, but they were developed with these questions visible - the unseen set is the fairer check.
