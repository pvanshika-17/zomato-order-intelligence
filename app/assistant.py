"""Support assistant: ticket triage and retrieval-augmented policy answers (Part D, served in Part E)."""
import json
import os

from app.llm import LABELS, generate
from app.retrieval import RETRIEVERS, dense_search, load_docs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFUSAL = "I don't have information about that. Please contact support."
CONFIG_PATH = os.path.join(ROOT, "models", "support_config.json")
DEFAULT_CONFIG = {"retriever": "hybrid", "threshold": 0.25, "context_docs": 3}


def _read(name):
    with open(os.path.join(ROOT, "prompts", name), encoding="utf-8") as f:
        return f.read()


def load_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, encoding="utf-8") as f:
            return {**DEFAULT_CONFIG, **json.load(f)}
    return dict(DEFAULT_CONFIG)


def classify_ticket(text, prompt):
    """Run the model (greedy) on the filled prompt; return (label or None, raw_output, valid)."""
    raw = generate(prompt.replace("{ticket}", text), task="triage")
    try:
        start, end = raw.index("{"), raw.rindex("}") + 1
        label = json.loads(raw[start:end]).get("category")
    except (ValueError, json.JSONDecodeError, AttributeError):
        return None, raw, False
    if label not in LABELS:
        return None, raw, False
    return label, raw, True


def answer(question, retriever=None, threshold=None):
    """Retrieve with the best retriever, apply the similarity-threshold guard, then generate a grounded answer."""
    cfg = load_config()
    retriever = retriever or cfg["retriever"]
    threshold = cfg["threshold"] if threshold is None else threshold
    top_sim = dense_search(question, 1)[0][1]                     # top dense cosine similarity
    if top_sim < threshold:
        return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": top_sim, "threshold": threshold}
    hits = RETRIEVERS[retriever](question, cfg["context_docs"])
    text = {d["doc_id"]: d["indexed"] for d in load_docs()}
    context = "\n".join(f"[{n}] {text[i]}" for n, (i, _) in enumerate(hits, 1))
    prompt = _read("rag_answer.txt").replace("{context}", context).replace("{question}", question)
    out = generate(prompt, task="answer")
    return {"answer": out, "refused": False, "sources": [i for i, _ in hits], "top_similarity": top_sim,
            "threshold": threshold, "context": context}


def judge(question, context, answer_text):
    prompt = _read("judge_rubric.txt").replace("{question}", question).replace("{context}", context).replace("{answer}", answer_text)
    raw = generate(prompt, task="judge")
    try:
        start, end = raw.index("{"), raw.rindex("}") + 1
        return json.loads(raw[start:end])
    except (ValueError, json.JSONDecodeError):
        return None
