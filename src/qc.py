"""Quality-control checks applied to candidate clips before publishing.

Each clip is scored on duration, estimated SNR, silence ratio, transcript
length and ASR language confidence. `evaluate_clip` returns a dict of metrics
plus a boolean `passed` and a list of human-readable reasons for rejection.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from . import audio_utils, config


def evaluate_clip(
    wav_path: str | Path,
    transcript: str,
    language_probability: float | None,
) -> dict[str, Any]:
    samples, sr = audio_utils.load_mono(wav_path)
    dur = len(samples) / sr if sr else 0.0
    snr = audio_utils.estimate_snr_db(samples)
    sil = audio_utils.silence_ratio(samples, sr)
    n_words = len((transcript or "").split())
    lang_prob = 1.0 if language_probability is None else float(language_probability)

    reasons: list[str] = []
    if dur < config.MIN_CLIP_SEC:
        reasons.append(f"too_short({dur:.1f}s)")
    if dur > config.MAX_CLIP_SEC:
        reasons.append(f"too_long({dur:.1f}s)")
    if snr < config.MIN_SNR_DB:
        reasons.append(f"low_snr({snr:.1f}dB)")
    if sil > config.MAX_SILENCE_RATIO:
        reasons.append(f"too_silent({sil:.2f})")
    if n_words < config.MIN_WORDS:
        reasons.append(f"too_few_words({n_words})")
    if lang_prob < config.MIN_LANG_PROB:
        reasons.append(f"low_lang_prob({lang_prob:.2f})")

    return {
        "duration_sec": round(dur, 2),
        "snr_db": round(snr, 1),
        "silence_ratio": round(sil, 3),
        "n_words": n_words,
        "language_probability": round(lang_prob, 3),
        "passed": len(reasons) == 0,
        "reasons": ";".join(reasons),
    }
