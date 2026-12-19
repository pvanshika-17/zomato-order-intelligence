"""Retrieval over the help-centre corpus (Part D): dense (Chroma, cosine), BM25, hybrid RRF, re-ranking.

Embedding backend (env ZOMATO_EMBED):
  * "tfidf" (default) - TF-IDF character 3-5-gram vectors, L2-normalised, fitted on the 18 indexed strings.
    This is the stand-in the brief allows when the sentence-embedding download is blocked; every report
    column fed by it is labelled "dense (TF-IDF stand-in)".
  * "minilm" - sentence-transformers/all-MiniLM-L6-v2 (384-d), normalised embeddings.
Re-ranker (env ZOMATO_RERANKER, e.g. cross-encoder/ms-marco-MiniLM-L-6-v2): if unset or not loadable,
the re-ranked list is identical to the hybrid list (allowed fallback, stated in the README).
"""
import json
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_DIR = os.path.join(ROOT, "chroma_store")
COLLECTION = "help_center"
EMBED = os.environ.get("ZOMATO_EMBED", "tfidf").lower()
RERANKER = os.environ.get("ZOMATO_RERANKER", "")
RRF_K = 60
_cache = {}


def load_docs():
    with open(os.path.join(ROOT, "data", "help_center.json"), encoding="utf-8") as f:
        docs = json.load(f)
    for d in docs:
        d["indexed"] = f"{d['doc_id']}: {d['text']}"          # the identifier is part of what customers search for
        d["category"] = d["doc_id"].split("-")[1]              # two letters after ZPOL-
    return docs


def bm25_tokens(text):
    """Split on anything other than letters and digits: ZPOL-GC-04 -> zpol, gc, 04."""
    return re.findall(r"[a-z0-9]+", text.lower())


class Embedder:
    def __init__(self, corpus):
        if EMBED == "minilm":
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            self.name = "all-MiniLM-L6-v2"
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.model = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, lowercase=True)
            self.model.fit(corpus)
            self.name = "TF-IDF char 3-5-gram (stand-in)"

    def encode(self, texts):
        if EMBED == "minilm":
            return np.asarray(self.model.encode(list(texts), normalize_embeddings=True), dtype=np.float64)
        X = self.model.transform(list(texts)).toarray()
        n = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.where(n == 0, 1, n)


def get_embedder():
    if "emb" not in _cache:
        _cache["emb"] = Embedder([d["indexed"] for d in load_docs()])
    return _cache["emb"]


def chroma_client():
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(path=CHROMA_DIR, settings=Settings(anonymized_telemetry=False))


def get_collection():
    if "col" not in _cache:
        _cache["col"] = chroma_client().get_collection(COLLECTION)
    return _cache["col"]


def dense_search(query, k=10, where=None):
    """Top-k (doc_id, cosine similarity) from the cosine Chroma collection; similarity = 1 - distance."""
    q = get_embedder().encode([query])[0].tolist()
    res = get_collection().query(query_embeddings=[q], n_results=k, where=where)
    return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]


def bm25_search(query, k=10):
    from rank_bm25 import BM25Okapi
    if "bm25" not in _cache:
        docs = load_docs()
        _cache["bm25"] = (BM25Okapi([bm25_tokens(d["indexed"]) for d in docs]), [d["doc_id"] for d in docs])
    bm, ids = _cache["bm25"]
    scores = bm.get_scores(bm25_tokens(query))
    order = sorted(range(len(ids)), key=lambda j: (-scores[j], j))
    return [(ids[j], float(scores[j])) for j in order if scores[j] > 0][:k]


def hybrid_search(query, k=10):
    """Reciprocal rank fusion of the dense and BM25 top-10: 1/(60 + rank_dense) + 1/(60 + rank_bm25)."""
    fused = {}
    for ranking in (dense_search(query, 10), bm25_search(query, 10)):
        for rank, (doc_id, _) in enumerate(ranking, 1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(fused.items(), key=lambda t: (-t[1], t[0]))[:k]


def reranker_name():
    return RERANKER if _load_reranker() is not None else "none (fallback: re-ranked list = hybrid list)"


def _load_reranker():
    if "ce" not in _cache:
        _cache["ce"] = None
        if RERANKER:
            try:
                from sentence_transformers import CrossEncoder
                _cache["ce"] = CrossEncoder(RERANKER)
            except Exception:                                   # model not downloadable on this machine
                _cache["ce"] = None
    return _cache["ce"]


def rerank_search(query, k=10):
    hyb = hybrid_search(query, 10)
    ce = _load_reranker()
    if ce is None:
        return hyb[:k]
    text = {d["doc_id"]: d["indexed"] for d in load_docs()}
    scores = ce.predict([(query, text[i]) for i, _ in hyb])
    return sorted(zip([i for i, _ in hyb], map(float, scores)), key=lambda t: -t[1])[:k]


RETRIEVERS = {"dense": dense_search, "bm25": bm25_search, "hybrid": hybrid_search, "rerank": rerank_search}
