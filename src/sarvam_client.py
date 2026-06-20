"""Thin wrappers around the Sarvam AI SDK / REST API.

Covers the three capabilities used by the pipeline:
  * Batch speech-to-text with diarization  (full-video, finds single-speaker spans)
  * REST speech-to-text                    (per ~30s clip transcription)
  * Chat completions (LLM)                 (emotion/style tagging)

The SDK (`sarvamai`) is preferred; if a call shape changes, the raw REST
fallbacks here document the exact endpoints used.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import requests

from . import config

SARVAM_BASE = "https://api.sarvam.ai"


# ---------------------------------------------------------------------------
# Client construction
# ---------------------------------------------------------------------------
def get_client():
    """Return an authenticated SarvamAI SDK client."""
    from sarvamai import SarvamAI

    if not config.SARVAM_API_KEY:
        raise RuntimeError("SARVAM_API_KEY is not set. Copy .env.example to .env and fill it in.")
    return SarvamAI(api_subscription_key=config.SARVAM_API_KEY)


def _headers() -> dict[str, str]:
    return {"api-subscription-key": config.SARVAM_API_KEY}


# ---------------------------------------------------------------------------
# REST speech-to-text (per clip, <30s)
# ---------------------------------------------------------------------------
def transcribe_clip(
    wav_path: str | Path,
    language_code: str,
    model: str = config.ASR_MODEL,
    mode: str = "transcribe",
) -> dict[str, Any]:
    """Transcribe a single short clip via REST /speech-to-text.

    Returns a dict with at least: transcript, language_code, language_probability.
    `mode` can be transcribe | verbatim | translit | codemix | translate.
    """
    wav_path = Path(wav_path)
    url = f"{SARVAM_BASE}/speech-to-text"
    data = {"model": model, "language_code": language_code}
    if model.startswith("saaras"):
        data["mode"] = mode
    with wav_path.open("rb") as fh:
        files = {"file": (wav_path.name, fh, "audio/wav")}
        resp = requests.post(url, headers=_headers(), data=data, files=files, timeout=120)
    resp.raise_for_status()
    return resp.json()


def transcribe_clip_with_retry(
    wav_path: str | Path,
    language_code: str,
    retries: int = 4,
    backoff: float = 2.0,
    **kwargs: Any,
) -> dict[str, Any]:
    """transcribe_clip with exponential backoff on 429/5xx."""
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            return transcribe_clip(wav_path, language_code, **kwargs)
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status in (429, 500, 502, 503, 504):
                last_exc = exc
                time.sleep(backoff * (2 ** attempt))
                continue
            raise
    assert last_exc is not None
    raise last_exc


# ---------------------------------------------------------------------------
# Batch speech-to-text with diarization (full video)
# ---------------------------------------------------------------------------
def diarize_audio(
    audio_path: str | Path,
    language_code: str,
    num_speakers: int | None = None,
    output_dir: str | Path = config.OUTPUT_DIR,
    model: str = config.ASR_MODEL,
    mode: str = "transcribe",
) -> dict[str, Any]:
    """Run the Sarvam Batch API with diarization on one audio file.

    Uploads the file, waits for completion, downloads the result JSON and
    returns the parsed diarized transcript (entries with speaker_id + times).
    """
    client = get_client()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    create_kwargs: dict[str, Any] = {
        "model": model,
        "mode": mode,
        "language_code": language_code,
        "with_diarization": True,
    }
    if num_speakers:
        create_kwargs["num_speakers"] = num_speakers

    job = client.speech_to_text_job.create_job(**create_kwargs)
    job.upload_files(file_paths=[str(audio_path)])
    job.start()
    job.wait_until_complete()

    results = job.get_file_results()
    if not results.get("successful"):
        raise RuntimeError(f"Batch job failed for {audio_path}: {results.get('failed')}")

    job.download_outputs(output_dir=str(output_dir))
    # Output JSON is named like 0.json — load the most recent json in the dir.
    jsons = sorted(output_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
    with jsons[-1].open() as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Chat completions (LLM) for emotion tagging
# ---------------------------------------------------------------------------
def chat(
    messages: list[dict[str, str]],
    model: str = config.LLM_MODEL,
    temperature: float = 0.0,
    max_tokens: int = 64,
) -> str:
    """Call Sarvam chat-completions and return the assistant text content."""
    url = f"{SARVAM_BASE}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {**_headers(), "Content-Type": "application/json"}
    resp = requests.post(url, headers=headers, json=payload, timeout=60)
    resp.raise_for_status()
    body = resp.json()
    return body["choices"][0]["message"]["content"].strip()
