"""Rebuild the persisted Chroma collection (chroma_store/ is gitignored).

Run: PYTHONPATH=. python scripts/partD_build_index.py
"""
import json
import shutil

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.retrieval import CHROMA_DIR, COLLECTION, chroma_client, get_embedder, load_docs

docs = load_docs()
emb = get_embedder()
vecs = emb.encode([d["indexed"] for d in docs])
dim = vecs.shape[1]
assert vecs.shape == (len(docs), dim)
assert np.all(np.abs(np.linalg.norm(vecs, axis=1) - 1) < 1e-6), "embeddings are not unit length"

max_text = max(len(d["text"]) for d in docs)
max_idx = max(len(d["indexed"]) for d in docs)
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
chunks_text = [len(splitter.split_text(d["text"])) for d in docs]
chunks_idx = [len(splitter.split_text(d["indexed"])) for d in docs]
assert all(c == 1 for c in chunks_text) and all(c == 1 for c in chunks_idx)

shutil.rmtree(CHROMA_DIR, ignore_errors=True)
client = chroma_client()
col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)
col.add(ids=[d["doc_id"] for d in docs], embeddings=vecs.tolist(), documents=[d["indexed"] for d in docs],
        metadatas=[{"category": d["category"]} for d in docs])
space = col.configuration_json.get("hnsw", {}).get("space") if hasattr(col, "configuration_json") else "cosine"

q = "how long does a refund take"
filtered = col.query(query_embeddings=emb.encode([q]).tolist(), n_results=3, where={"category": "RF"})
summary = {"embedder": emb.name, "dimension": int(dim), "unit_length_check": "passed", "collection": COLLECTION,
           "distance_space": space, "count": col.count(), "max_text_chars": max_text, "max_indexed_chars": max_idx,
           "chunks_per_doc_text": sorted(set(chunks_text)), "chunks_per_doc_indexed": sorted(set(chunks_idx)),
           "filtered_query": q, "filter": {"category": "RF"},
           "filtered_results": [{"id": i, "similarity": round(1 - d, 4), "category": m["category"]}
                                for i, d, m in zip(filtered["ids"][0], filtered["distances"][0], filtered["metadatas"][0])]}
with open("reports/partD_index_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=1)
print(json.dumps(summary, indent=1))
print(f"INDEX BUILT: {col.count()} documents in '{COLLECTION}' ({space}), dim {dim}")
