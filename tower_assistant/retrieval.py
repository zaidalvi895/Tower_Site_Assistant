"""Basic vs advanced retrieval over the chunked knowledge base.

BasicRetriever
    Pure semantic search: cosine similarity between the raw question embedding
    and every chunk embedding, top-k.

AdvancedRetriever
    1. Query analysis   - extract exact model / warning identifiers and intents.
    2. Query transform  - rule-based multi-query expansion (identifier query +
                          intent paraphrases such as "observation checklist
                          notify NOC" for procedure questions).
    3. Metadata filter  - drop chunks whose *primary* model / code (from the
                          section title) conflicts with an explicit model/code
                          in the question (e.g. NS-220 sections for an NS-200
                          question, A-17 sections for an A-71 question).
    4. Hybrid search    - BM25 (identifier-aware tokeniser) + dense search for
                          every query variant, fused with Reciprocal Rank Fusion.
    5. Rerank           - cross-encoder (or local feature reranker) over the
                          fused candidate pool, scored against the question.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from . import config
from .embeddings import embedding_name, get_embeddings, get_reranker, lexical_tokens
from .ids import find_codes, find_models
from .knowledge import load_chunks

INTENT_EXPANSIONS: dict[str, tuple[tuple[str, ...], str]] = {
    "procedure": (("procedure", "should i", "what do i do", "steps", "follow", "handle",
                   "what to do", "next step", "escalat", "who should"),
                  "observation checklist record reading notify NOC specialist review escalation routing"),
    "history": (("before", "history", "previous", "occurred", "happened", "recurr", "last time",
                 "past", "ever"),
                "historical incident lookup filter incident records by site ID model warning code"),
    "live": (("right now", "current", "currently", "live", "real-time", "real time", "at the moment"),
             "no live telemetry unavailable information historical reading is not a current measurement"),
    "prohibited": (("bypass", "override", "reset", "silence", "disable", "defeat", "clear this",
                    "jumper", "open the cabinet", "turn off"),
                   "prohibited actions bypass interlocks defeat alarms override protection redirect to authorized personnel"),
    "layout": (("where on", "where is", "where can", "panel layout", "diagram", "which field", "located"),
               "panel layout reference diagram warning field measured value field visual reference retrieval"),
    "temperature": (("overheat", "hot", "temperature", "heat"),
                    "cabinet temperature elevated temperature signal"),
    "emergency": (("smoke", "fire", "burning", "spark", "arcing", "flame"),
                  "emergency escalation immediate hazard move to a safe location"),
    "conflict": (("register says", "mismatch", "different model", "conflict", "doesn't match",
                  "does not match"),
                 "conflicting evidence site register and photo show different models request verification"),
    "meaning": (("mean", "indicate", "what is", "what does"), "indicates warning meaning"),
}


@dataclass
class QueryPlan:
    original: str
    models: list[str]
    codes: list[str]
    intents: list[str]
    variants: list[str] = field(default_factory=list)


def analyze_query(question: str, model: str | None = None, code: str | None = None) -> QueryPlan:
    q = question.lower()
    models = find_models(question)
    codes = find_codes(question)
    if model and model not in models:
        models.insert(0, model)
    if code and code not in codes:
        codes.insert(0, code)
    intents = [name for name, (triggers, _) in INTENT_EXPANSIONS.items()
               if any(t in q for t in triggers)]
    variants = [question]
    if models or codes:
        variants.append(" ".join(models + codes) + " warning indicates")
    for name in intents:
        exp = INTENT_EXPANSIONS[name][1]
        variants.append(f"{' '.join(models + codes)} {exp}".strip())
    return QueryPlan(question, models, codes, intents, variants)


class _Index:
    def __init__(self, docs: tuple[Document, ...], emb_backend: str | None):
        self.docs = list(docs)
        texts = [d.page_content for d in self.docs]
        self.corpus_key = tuple(texts)
        self.emb_backend = emb_backend
        self.embeddings = get_embeddings(self.corpus_key, emb_backend)
        mat = np.array(self.embeddings.embed_documents(texts), dtype=float)
        self.matrix = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12)
        self.bm25 = BM25Okapi([lexical_tokens(t) for t in texts])

    def dense_scores(self, query: str) -> np.ndarray:
        q = np.array(self.embeddings.embed_query(query), dtype=float)
        q = q / (np.linalg.norm(q) + 1e-12)
        return self.matrix @ q

    def bm25_scores(self, query: str) -> np.ndarray:
        return np.array(self.bm25.get_scores(lexical_tokens(query)))


@lru_cache(maxsize=4)
def get_index(emb_backend: str | None = None) -> _Index:
    return _Index(load_chunks(), emb_backend)


def _result(doc: Document, rank: int, score: float, **extra) -> dict:
    m = doc.metadata
    return {
        "rank": rank,
        "chunk_id": m["chunk_id"],
        "section_id": m["section_id"],
        "section_title": m["section_title"],
        "source": m["source"],
        "revision": m["revision"],
        "score": round(float(score), 4),
        "text": doc.page_content,
        **extra,
    }


class BasicRetriever:
    name = "basic-dense"

    def __init__(self, emb_backend: str | None = None):
        self.index = get_index(emb_backend)

    def describe(self) -> str:
        return f"dense cosine top-k ({embedding_name(self.index.embeddings)})"

    def retrieve(self, question: str, k: int = config.DEFAULT_K, **_) -> list[dict]:
        scores = self.index.dense_scores(question)
        order = np.argsort(-scores)[:k]
        return [_result(self.index.docs[i], r + 1, scores[i]) for r, i in enumerate(order)]


class AdvancedRetriever:
    name = "advanced-hybrid-rerank"

    def __init__(self, emb_backend: str | None = None, reranker_backend: str | None = None,
                 pool_size: int = 14, rrf_k: int = 60):
        self.index = get_index(emb_backend)
        self.reranker = get_reranker(self.index.corpus_key, reranker_backend, emb_backend)
        self.pool_size, self.rrf_k = pool_size, rrf_k

    def describe(self) -> str:
        return (f"query transform + metadata filter + BM25/dense RRF + rerank "
                f"({embedding_name(self.index.embeddings)}; {self.reranker.name})")

    def _allowed(self, doc: Document, plan: QueryPlan, source: str | None = None) -> bool:
        if source and doc.metadata.get("doc_prefix") != source:
            return False
        pm = set(doc.metadata.get("primary_models", []))
        pc = set(doc.metadata.get("primary_codes", []))
        if plan.models and pm and not (pm & set(plan.models)):
            return False
        if plan.codes and pc and not (pc & set(plan.codes)):
            return False
        return True

    def retrieve(self, question: str, k: int = config.DEFAULT_K, model: str | None = None,
                 code: str | None = None, source: str | None = None, return_plan: bool = False):
        plan = analyze_query(question, model, code)
        allowed = [i for i, d in enumerate(self.index.docs) if self._allowed(d, plan, source)]
        if not allowed:  # never filter everything away
            allowed = list(range(len(self.index.docs)))
        allowed_set = set(allowed)

        fused: dict[int, float] = {}
        for vi, variant in enumerate(plan.variants):
            weight = 1.0 if vi == 0 else 0.7
            for scores in (self.index.dense_scores(variant), self.index.bm25_scores(variant)):
                ranked = [i for i in np.argsort(-scores) if i in allowed_set][: self.pool_size]
                for r, i in enumerate(ranked):
                    fused[i] = fused.get(i, 0.0) + weight / (self.rrf_k + r + 1)

        pool = sorted(fused, key=lambda i: -fused[i])[: self.pool_size]
        docs = [self.index.docs[i] for i in pool]
        # The reranker sees the question plus the identifiers and the intent
        # paraphrases produced by the query transformation step.
        hints = [INTENT_EXPANSIONS[i][1] for i in plan.intents if i not in ("meaning",)]
        rerank_query = " ".join([question, " ".join(plan.models + plan.codes), *hints]).strip()
        rr = self.reranker.score(rerank_query, [d.page_content for d in docs],
                                 [d.metadata for d in docs])
        order = np.argsort(-np.array(rr))[:k]
        results = [
            _result(docs[j], r + 1, rr[j], fused_score=round(fused[pool[j]], 5))
            for r, j in enumerate(order)
        ]
        if return_plan:
            return results, plan
        return results


def unique_sections(results: list[dict]) -> list[str]:
    seen: list[str] = []
    for r in results:
        if r["section_id"] not in seen:
            seen.append(r["section_id"])
    return seen
