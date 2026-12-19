"""Output guardrail: mask personal data and strip links outside an allow-list (Part D task 5)."""
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com", "www.zomato.com", "help.zomato.com"}

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD = re.compile(r"\b(?:\d[ -]?){15}\d\b")                      # 16 digits, optional spaces/dashes
PHONE = re.compile(r"(?<!\d)(?:\+91[ -]?)?[6-9]\d{9}(?!\d)")       # Indian 10-digit mobile, optional +91
URL = re.compile(r"\b(?:https?://|www\.)[^\s<>\"')]+", re.I)


def _allowed(url):
    host = urlparse(url if "://" in url else "http://" + url).hostname or ""
    return host.lower() in ALLOWED_DOMAINS


def sanitize(text):
    """Returns (clean_text, actions) - actions lists what was masked/removed."""
    actions = []

    def drop_url(m):
        if _allowed(m.group(0)):
            return m.group(0)
        actions.append("link_removed")
        return "[link removed]"

    out = URL.sub(drop_url, text)
    out, n = EMAIL.subn("[email masked]", out)
    actions += ["email_masked"] * n
    out, n = CARD.subn("[card masked]", out)
    actions += ["card_masked"] * n
    out, n = PHONE.subn("[phone masked]", out)
    actions += ["phone_masked"] * n
    return out, actions
