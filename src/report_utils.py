"""Tiny helpers for writing Markdown reports without extra dependencies."""
import hashlib

import numpy as np
import pandas as pd


def fmt(v, nd=4):
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "nan"
        return f"{v:,.{nd}f}"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    return str(v)


def md_table(df, nd=4, index=False):
    """Render a DataFrame as a Markdown table."""
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in df.astype(object).itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v, nd) for v in row) + " |")
    return "\n".join(lines)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Report:
    """Collects Markdown sections and writes them to one file."""

    def __init__(self, path, title):
        self.path = path
        self.parts = [f"# {title}\n"]

    def h(self, text, level=2):
        self.parts.append(f"\n{'#' * level} {text}\n")

    def p(self, text):
        self.parts.append(text.strip() + "\n")

    def table(self, df, nd=4, index=False):
        self.parts.append(md_table(df, nd=nd, index=index) + "\n")

    def code(self, text, lang=""):
        self.parts.append(f"```{lang}\n{text.rstrip()}\n```\n")

    def save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.parts))
        print(f"report written: {self.path}")
