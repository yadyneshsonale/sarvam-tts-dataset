"""LLM-based emotion/style tagging constrained to a fixed taxonomy.

The transcript text is sent to the Sarvam chat model with a strict instruction
to return exactly one label from EMOTION_LABELS. Text-only tagging is a first
pass; notebook 05 calibrates it against manual listening and lets you override.
"""
from __future__ import annotations

import json
import time
from typing import Any

from . import config, sarvam_client

_SYSTEM = (
    "You are an expert annotator for a text-to-speech dataset. "
    "Given a short transcript of a single speaker, classify the dominant "
    "emotional delivery / speaking style. "
    "Respond with ONLY one word from this exact list:\n"
    + ", ".join(config.EMOTION_LABELS)
    + ".\nDo not explain. Output just the single label in lowercase."
)


def tag_transcript(text: str, language_code: str) -> str:
    """Return a single emotion label for `text`. Falls back to 'neutral'."""
    if not text or len(text.split()) < config.MIN_WORDS:
        return "neutral"
    messages = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": f"[language: {language_code}]\nTranscript: {text}"},
    ]
    try:
        raw = sarvam_client.chat(messages, temperature=0.0, max_tokens=8)
    except Exception:
        return "neutral"
    label = raw.strip().lower().strip(".\"' ")
    # Keep only the first token in case the model returns extra words.
    label = label.split()[0] if label else "neutral"
    return label if label in config.EMOTION_LABELS else "neutral"


def tag_batch(rows: list[dict[str, Any]], sleep: float = 0.3) -> list[dict[str, Any]]:
    """Tag a list of {clip_id, text, language} rows; adds `emotion` in place."""
    for r in rows:
        r["emotion"] = tag_transcript(r.get("text", ""), r.get("language", "en-IN"))
        time.sleep(sleep)
    return rows
