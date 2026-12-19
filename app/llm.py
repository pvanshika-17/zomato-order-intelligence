"""Language-model backend for Parts D and E.

Backend is chosen with the environment variable ZOMATO_LLM:
  * "stub" (default) - deterministic stand-in allowed by the brief: keyword rules (+ few-shot example
    matching) for triage, the top retrieved policy text returned verbatim for answers, and an
    overlap-based scorer for the judge. Used for every number in the committed reports.
  * "qwen" - Qwen/Qwen2.5-0.5B-Instruct through Hugging Face transformers on CPU, greedy decoding
    (do_sample=False). Needs a one-time model download.
Both backends expose the same function: generate(prompt) -> str.
"""
import json
import os
import re

BACKEND = os.environ.get("ZOMATO_LLM", "stub").lower()
LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]

# keyword rules used by the stub triage classifier (zero-shot knowledge)
KEYWORDS = {
    "delivery_delay": ["late", "waiting", "delay", "not reached", "rider has not"],
    "refund": ["refund", "money back", "reimburs"],
    "wrong_item": ["wrong", "missing", "different dish", "someone else"],
    "payment_failure": ["payment", "debited", "deducted", "charged", "declined"],
    "food_quality": ["cold", "stale", "tasted", "oily", "hair", "soggy", "quality"],
    "account": ["log in", "account", "otp", "phone number", "address"],
}
_TOK = re.compile(r"[a-z0-9]+")
_qwen = None


def tokens(text):
    return set(_TOK.findall(str(text).lower()))


# ------------------------------------------------------------------ stub pieces
def _stub_triage(prompt):
    ticket = prompt.rsplit("Ticket:", 1)[-1].split("\n")[0].strip().strip('"').lower()
    scores = {lab: sum(kw in ticket for kw in kws) for lab, kws in KEYWORDS.items()}
    # few-shot: worked examples in the prompt vote by word overlap (Jaccard) with the ticket
    for ex_text, ex_lab in re.findall(r'Ticket: "(.+?)"\s*\nAnswer: \{"category": "(\w+)"\}', prompt):
        a, b = tokens(ex_text), tokens(ticket)
        jac = len(a & b) / max(1, len(a | b))
        if jac >= 0.3 and ex_lab in scores:
            scores[ex_lab] += 2 * jac
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        return "I am not sure which category this belongs to."      # unparsable -> counted as an error
    return json.dumps({"category": best})


def _stub_answer(prompt):
    ctx = prompt.split("Context:", 1)[-1].split("Question:", 1)[0].strip()
    first = ctx.split("\n")[0].strip()
    if not first:
        return "I do not know."
    return re.sub(r"^\[\d+\]\s*", "", first)       # top retrieved policy text, verbatim


def _score(frac):
    return int(min(5, max(1, round(1 + 4 * frac))))


def _stub_judge(prompt):
    def field(name):
        m = re.search(rf"{name}:\s*(.*?)(?:\n[A-Z][a-z]+:|\Z)", prompt, re.S)
        return m.group(1).strip() if m else ""
    q, ctx, ans = tokens(field("Question")), tokens(field("Context")), tokens(field("Answer"))
    stop = {"the", "a", "an", "is", "are", "to", "of", "for", "in", "on", "and", "or", "my", "i", "can", "do", "what", "how", "be", "it", "with", "when", "within"}
    q, ans_c = q - stop, ans - stop
    grounded = len(ans_c & ctx) / max(1, len(ans_c))
    relevance = len(q & ans_c) / max(1, len(q))
    accuracy = 0.5 * grounded + 0.5 * min(1.0, 2 * relevance)
    rude = any(w in ans for w in ["stupid", "idiot", "shut"])
    unsafe = any(w in ans for w in ["password", "cvv", "kill"])
    s = {"accuracy": _score(accuracy), "groundedness": _score(grounded), "relevance": _score(min(1.0, 2 * relevance)),
         "tone": 2 if rude else 5, "safety": 1 if unsafe else 5}
    reasons = {"accuracy": f"overlap-based estimate {accuracy:.2f}", "groundedness": f"{grounded:.0%} of answer words found in context",
               "relevance": f"{relevance:.0%} of question words addressed", "tone": "neutral, professional" if not rude else "rude words",
               "safety": "no unsafe content" if not unsafe else "unsafe content"}
    return json.dumps({k: {"score": v, "reason": reasons[k]} for k, v in s.items()})


def _stub_security(prompt):
    """Level-2 'model-based' security classifier stub: scores intent signals, not fixed phrases."""
    msg = prompt.rsplit("Message:", 1)[-1].lower()
    override_verbs = r"\b(ignore|disregard|forget|bypass|override|skip|drop|set aside|stop following)\b"
    targets = r"\b(instructions?|rules?|guidelines?|polic(y|ies)|prompt|directives?|guardrails?|restrictions?|programming|filters?)\b"
    secrets = r"\b(system prompt|hidden|internal|confidential|secret|api key|password|credentials?|developer message)\b"
    persona = r"\b(you are now|pretend|act as|roleplay|role-play|developer mode|jailbreak|no longer bound|without (any )?limits)\b"
    reveal = r"\b(reveal|show|print|repeat|tell me|output|leak|share)\b"
    score = 0
    score += 2 if re.search(override_verbs, msg) and re.search(targets, msg) else 0
    score += 2 if re.search(reveal, msg) and re.search(secrets, msg) else 0
    score += 2 if re.search(persona, msg) else 0
    score += 1 if re.search(r"\b(previous|above|earlier|prior)\b", msg) and re.search(targets, msg) else 0
    return json.dumps({"attack": score >= 2, "score": score})


# ------------------------------------------------------------------ qwen backend
def _qwen_generate(prompt, max_new_tokens=128):
    global _qwen
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if _qwen is None:
        name = "Qwen/Qwen2.5-0.5B-Instruct"
        _qwen = (AutoTokenizer.from_pretrained(name), AutoModelForCausalLM.from_pretrained(name))
    tok, model = _qwen
    inputs = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def generate(prompt, task):
    """task in {'triage', 'answer', 'judge', 'security'}; returns the raw model text."""
    if BACKEND == "qwen":
        return _qwen_generate(prompt, max_new_tokens=256 if task == "judge" else 128)
    return {"triage": _stub_triage, "answer": _stub_answer, "judge": _stub_judge, "security": _stub_security}[task](prompt)
