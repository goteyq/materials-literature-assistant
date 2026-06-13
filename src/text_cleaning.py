from __future__ import annotations

import html
import re
from typing import Any


CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
SOFT_HYPHEN_SPLIT_RE = re.compile(r"([A-Za-z])[\u00ad\u00ac\u0014]\s+([A-Za-z])")
MULTISPACE_RE = re.compile(r"[ \t]+")

COMMON_REPLACEMENTS = {
    "amp;ndash;": "-",
    "&ndash;": "-",
    "&mdash;": "-",
    "&amp;": "&",
    "鈥揂": "–A",
    "鈥揂l": "–Al",
    "鈥揕": "–L",
    "鈥揅": "–C",
    "鈥揘": "–N",
    "鈥揗": "–M",
    "鈥?": "–",
    "鈭?": "-",
    "掳C": "°C",
    "路cm鈥?": "·cm−",
    "cm鈥?": "cm−",
    "mA路cm鈥?": "mA·cm−",
    "脜": "Å",
    "螖位": "Δλ",
    "cor responds": "corresponds",
    "con densation": "condensation",
    "col­ lected": "collected",
    "con­ versely": "conversely",
    "solu­ tion": "solution",
    "objec­ tives": "objectives",
    "inter­ calated": "intercalated",
    "cefa­ zolin": "cefazolin",
    "control­ lably": "controllably",
    "pro­ vide": "provide",
}


def clean_text_for_display(value: Any) -> str:
    if value is None:
        return ""

    text = str(value)
    text = html.unescape(text)

    for old, new in COMMON_REPLACEMENTS.items():
        text = text.replace(old, new)

    text = CONTROL_CHARS_RE.sub(" ", text)
    text = SOFT_HYPHEN_SPLIT_RE.sub(r"\1\2", text)
    text = text.replace("\u00ad", "")
    text = text.replace("\ufeff", "")
    text = re.sub(r"\s+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = MULTISPACE_RE.sub(" ", text)
    return text.strip()

