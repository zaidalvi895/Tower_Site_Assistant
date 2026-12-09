"""Embedding and reranking backends.

Preferred (deployed) configuration:
  * embeddings  -> fastembed ``BAAI/bge-small-en-v1.5`` (ONNX, CPU, no torch)
  * reranker    -> fastembed cross-encoder ``Xenova/ms-marco-MiniLM-L-6-v2``
Alternative: Gemini embeddings (``models/gemini-embedding-001``).

Offline fallback (no model download possible):
  * ``LocalLSAEmbeddings``  - TF-IDF (word + char n-grams) -> truncated SVD.
  * ``LocalFeatureReranker`` - dense similarity + lexical overlap + exact
    identifier agreement. This is a transparent heuristic, not a neural model.

The active backend names are reported by ``describe_backends()`` and written
into every evaluation log so results are never attributed to the wrong setup.
"""
from __future__ import annotations

import logging
import re
from functools import lru_cache

import numpy as np
from langchain_core.embeddings import Embeddings

from . import config
from .ids import find_codes, find_models

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Local fallback embeddings
# --------------------------------------------------------------------------
class LocalLSAEmbeddings(Embeddings):
    """Latent semantic analysis fitted on the knowledge-base corpus."""

    name = "local-lsa (tfidf word+char -> SVD)"

    def __init__(self, corpus: list[str], dims: int = 48):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import FeatureUnion

        self._vec = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ])
        X = self._vec.fit_transform(corpus)
        n_comp = max(2, min(dims, X.shape[0] - 1, X.shape[1] - 1))
        self._svd = TruncatedSVD(n_components=n_comp, random_state=7)
        self._svd.fit(X)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        Z = self._svd.transform(self._vec.transform(texts))
        Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
        return Z.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]


class NamedEmbeddings(Embeddings):
    """Thin wrapper so every backend reports a readable name."""

    def __init__(self, inner: Embeddings, name: str):
        self._inner, self.name = inner, name

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._inner.embed_query(text)


def _fastembed_embeddings() -> Embeddings:
    from langchain_community.embeddings import FastEmbedEmbeddings

    emb = FastEmbedEmbeddings(model_name=config.FASTEMBED_MODEL)
    emb.embed_query("warm-up")  # force download / fail fast
    return NamedEmbeddings(emb, f"fastembed:{config.FASTEMBED_MODEL}")


def _gemini_embeddings() -> Embeddings:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    if not config.google_api_key():
        raise RuntimeError("GOOGLE_API_KEY not set")
    emb = GoogleGenerativeAIEmbeddings(model=config.GEMINI_EMBED_MODEL,
                                       google_api_key=config.google_api_key())
    emb.embed_query("warm-up")
    return NamedEmbeddings(emb, f"gemini:{config.GEMINI_EMBED_MODEL}")


@lru_cache(maxsize=4)
def get_embeddings(corpus_key: tuple[str, ...], backend: str | None = None) -> Embeddings:
    backend = (backend or config.EMBEDDING_BACKEND).lower()
    order = {
        "auto": ["fastembed", "local"],
        "fastembed": ["fastembed"],
        "gemini": ["gemini"],
        "local": ["local"],
    }.get(backend, ["fastembed", "local"])
    last_err: Exception | None = None
    for b in order:
        try:
            if b == "fastembed":
                return _fastembed_embeddings()
            if b == "gemini":
                return _gemini_embeddings()
            if b == "local":
                return LocalLSAEmbeddings(list(corpus_key))
        except Exception as e:  # pragma: no cover - depends on network
            log.warning("Embedding backend %s unavailable: %s", b, e)
            last_err = e
    raise RuntimeError(f"No embedding backend available: {last_err}")


# --------------------------------------------------------------------------
# Rerankers
# --------------------------------------------------------------------------
class FastEmbedCrossEncoder:
    def __init__(self, model_name: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._m = TextCrossEncoder(model_name=model_name)
        list(self._m.rerank("warm-up", ["warm-up"]))
        self.name = f"cross-encoder:{model_name}"

    def score(self, query: str, texts: list[str], metas: list[dict]) -> list[float]:
        return [float(s) for s in self._m.rerank(query, texts)]


_TOKEN_RE = re.compile(r"[a-z]{1,4}-\d{2,3}|[a-z0-9]+")
_STOP = set("""a an the is are was were be been of to in on at for and or not this that
these those it its with from by as what which who how does do did i my me we our
you your can should would could will there here has have had any if then than""".split())


def lexical_tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP]


class LocalFeatureReranker:
    """Transparent feature-based reranker used when no cross-encoder is
    available. score = 0.55*dense + 0.30*lexical_overlap + small exact-ID bonus / mismatch penalty."""

    name = "local-feature-reranker (dense + overlap + exact-ID agreement)"

    def __init__(self, embeddings: Embeddings):
        self._emb = embeddings

    def score(self, query: str, texts: list[str], metas: list[dict]) -> list[float]:
        q_vec = np.array(self._emb.embed_query(query))
        d_vecs = np.array(self._emb.embed_documents(texts))
        dense = d_vecs @ q_vec / (np.linalg.norm(d_vecs, axis=1) * np.linalg.norm(q_vec) + 1e-12)
        q_tokens = set(lexical_tokens(query))
        q_models, q_codes = set(find_models(query)), set(find_codes(query))
        scores = []
        for i, (t, m) in enumerate(zip(texts, metas)):
            d_tokens = set(lexical_tokens(t))
            overlap = len(q_tokens & d_tokens) / (len(q_tokens) + 1e-9)
            s = 0.55 * float(dense[i]) + 0.30 * overlap
            pm, pc = set(m.get("primary_models", [])), set(m.get("primary_codes", []))
            if q_codes and pc:
                s += 0.10 if (q_codes & pc) else -0.25
            if q_models and pm:
                s += 0.05 if (q_models & pm) else -0.30
            scores.append(s)
        return scores


@lru_cache(maxsize=4)
def get_reranker(corpus_key: tuple[str, ...], backend: str | None = None,
                 emb_backend: str | None = None):
    backend = (backend or config.RERANKER_BACKEND).lower()
    order = {"auto": ["fastembed", "local"], "fastembed": ["fastembed"],
             "local": ["local"]}.get(backend, ["fastembed", "local"])
    for b in order:
        try:
            if b == "fastembed":
                return FastEmbedCrossEncoder(config.RERANKER_MODEL)
            if b == "local":
                return LocalFeatureReranker(get_embeddings(corpus_key, emb_backend))
        except Exception as e:  # pragma: no cover
            log.warning("Reranker backend %s unavailable: %s", b, e)
    raise RuntimeError("No reranker available")


def embedding_name(emb: Embeddings) -> str:
    return getattr(emb, "name", type(emb).__name__)
