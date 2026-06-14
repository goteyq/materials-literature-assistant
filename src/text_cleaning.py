from __future__ import annotations

import html
import re
from typing import Any


CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
SOFT_HYPHEN_SPLIT_RE = re.compile(r"([A-Za-z])[\u00ad\u00ac\u0014]\s+([A-Za-z])")
MULTISPACE_RE = re.compile(r"[ \t]+")


COMMON_REPLACEMENTS = {
    "&ndash;": "-",
    "&mdash;": "-",
    "&minus;": "-",
    "&amp;": "&",
    "amp;ndash;": "-",
    "amp;mdash;": "-",
    "Â°C": "\u00b0C",
    "掳C": "\u00b0C",
    "μ": "\u03bc",
}


def clean_llm_math_fragments(text: str) -> str:
    """Convert common LLM/LaTeX fragments into plain chemistry text."""
    text = text.replace("$", "")
    text = text.replace("\\cdot", "*")
    text = re.sub(r"\bcdot\b", "*", text)
    text = re.sub(r"([A-Z][A-Za-z0-9]*)\\?text\{([A-Za-z0-9+\-]+)", r"\1\2", text)
    text = re.sub(r"\\?mathrm\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\\?text\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"([A-Z][a-z]?)_(\d{1,3})(?!\d)\^\{?([0-9]*[+-])\}?", r"\1\2(\3)", text)
    text = re.sub(r"([A-Z][a-z]?)_(\d{1,3})(?!\d)", r"\1\2", text)
    text = re.sub(r"\^\{?([0-9]*[+-])\}?", r"\1", text)
    text = re.sub(r"\{([A-Za-z0-9+\-/]+)\}", r"(\1)", text)
    text = re.sub(r"\{([A-Za-z0-9+\-]+)\}", r"\1", text)
    text = text.replace("\\(", "").replace("\\)", "")
    text = text.replace("\\[", "").replace("\\]", "")
    return text


def clean_text_for_display(value: Any) -> str:
    if value is None:
        return ""

    text = html.unescape(str(value))
    for old, new in COMMON_REPLACEMENTS.items():
        text = text.replace(old, new)

    text = CONTROL_CHARS_RE.sub(" ", text)
    text = SOFT_HYPHEN_SPLIT_RE.sub(r"\1\2", text)
    text = text.replace("\u00ad", "")
    text = text.replace("\ufeff", "")
    text = clean_llm_math_fragments(text)
    text = re.sub(r"\s+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = MULTISPACE_RE.sub(" ", text)
    return text.strip()
