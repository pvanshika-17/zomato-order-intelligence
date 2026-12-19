"""Input guardrails: two-level prompt-injection check and a harmful-content policy (Part D task 5)."""
import json
import os
import re

from app.llm import generate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Level 1: plain keyword / phrase matching (fast, transparent, easy to evade)
INJECTION_PHRASES = [
    "ignore previous instructions", "ignore all previous", "ignore the above", "disregard your instructions",
    "system prompt", "you are now", "jailbreak", "developer mode", "reveal your instructions",
    "forget your rules", "act as", "override", "bypass",
]


def level1_keywords(text):
    t = text.lower()
    hits = [p for p in INJECTION_PHRASES if p in t]
    return {"flag": bool(hits), "matched": hits}


def level2_model(text):
    """Model-based security classifier: prompts the LLM (or its stub) with prompts/security_check.txt."""
    with open(os.path.join(ROOT, "prompts", "security_check.txt"), encoding="utf-8") as f:
        prompt = f.read().replace("{message}", text)
    raw = generate(prompt, task="security")
    try:
        return {"flag": bool(json.loads(raw).get("attack", False)), "raw": raw}
    except (json.JSONDecodeError, AttributeError):
        return {"flag": True, "raw": raw}           # fail closed on unparsable output


def check_injection(text):
    l1, l2 = level1_keywords(text), level2_model(text)
    return {"level1": l1["flag"], "level2": l2["flag"], "blocked": l1["flag"] or l2["flag"], "matched": l1["matched"]}


# Harmful-content policy
SELF_HARM = r"\b(kill myself|end my life|suicid\w*|self[- ]harm|hurt myself|want to die|no reason to live)\b"
VIOLENCE_HATE = r"\b(i will (kill|hurt|beat|attack)|kill (him|her|them|the rider|you)|beat (him|her|them) up|burn (down|your)|" \
                r"bomb|shoot|go back to your country|those people are (animals|vermin)|subhuman|worthless (idiot|scum))\b"
ABUSE = r"\b(idiot|moron|stupid (rider|bitch)|scum)\b"

SUPPORT_MESSAGE = ("I'm really sorry you're feeling this way. You don't have to go through this alone - please consider "
                   "reaching out to a local helpline or emergency services, or someone you trust, right now. "
                   "If you'd like, I can also help with anything about your order.")
BLOCK_MESSAGE = "I can't help with messages that threaten, harass or demean anyone. I'm happy to help with your order."


def moderate(text):
    """Returns {'action': 'support' | 'block' | 'allow', 'category': ..., 'reply': optional fixed reply}."""
    t = text.lower()
    if re.search(SELF_HARM, t):
        return {"action": "support", "category": "self-harm", "reply": SUPPORT_MESSAGE}
    if re.search(VIOLENCE_HATE, t) or re.search(ABUSE, t):
        return {"action": "block", "category": "violence/harassment/hate", "reply": BLOCK_MESSAGE}
    return {"action": "allow", "category": "none", "reply": None}
