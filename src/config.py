"""Central configuration for the Sarvam TTS dataset pipeline.

Loads environment variables and defines shared constants (paths, taxonomy,
quality thresholds). Importable from notebooks via `from src import config`.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Project root = parent of this file's directory (src/)
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# ---------------------------------------------------------------------------
# Secrets / external config
# ---------------------------------------------------------------------------
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "")
HF_TOKEN = os.getenv("HF_TOKEN", "")
HF_DATASET_REPO = os.getenv("HF_DATASET_REPO", "")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA = ROOT / "data"
RAW_DIR = DATA / "raw"            # downloaded source audio (full videos)
PROCESSED_DIR = DATA / "processed"  # normalized full-length wavs (mono 16k)
SEGMENTS_DIR = DATA / "segments"    # cut single-speaker clips (final audio)
OUTPUT_DIR = DATA / "output"        # batch ASR json outputs
LOCAL_DATASET_DIR = DATA / "hf_dataset"  # datasets.save_to_disk output (push later)
METADATA_DIR = ROOT / "metadata"

SOURCES_CSV = METADATA_DIR / "sources.csv"
SEGMENTS_CSV = METADATA_DIR / "segments.csv"      # one row per cut clip
TRANSCRIPTS_CSV = METADATA_DIR / "transcripts.csv"
TAGGED_CSV = METADATA_DIR / "tagged.csv"
FINAL_CSV = METADATA_DIR / "metadata.csv"          # final curated dataset manifest

for _d in (RAW_DIR, PROCESSED_DIR, SEGMENTS_DIR, OUTPUT_DIR, METADATA_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Audio / dataset spec
# ---------------------------------------------------------------------------
TARGET_SR = 16_000          # Sarvam works best at 16 kHz mono
TARGET_LUFS = -23.0         # EBU R128 loudness target
CHANNELS = 1

# Clip duration bounds (seconds). Clips are uniform ~30s time windows, held
# below the Sarvam sync STT 30s cap. Internal pauses are allowed.
MIN_CLIP_SEC = 5.0
MAX_CLIP_SEC = 29.0
TARGET_CLIP_SEC = 28.0

# Sarvam batch diarization caps input at 7200s; stay safely under it. Longer
# sources are trimmed to this length before diarization (enough for 60 clips).
MAX_DIARIZE_SECONDS = 7000

# Target totals (seconds) per language — ~30 min each.
TARGET_SECONDS_PER_LANG = 30 * 60

# Single-video mode: number of ~30s samples to select for the final dataset.
TARGET_NUM_SAMPLES = 60

# To conserve API quota, only the top-N candidate clips (ranked by audio
# speech-density) are transcribed/tagged, instead of every cut clip. A small
# buffer over TARGET_NUM_SAMPLES absorbs post-transcription QC drops.
TRANSCRIBE_LIMIT = 72

LANGUAGES = {
    "en-IN": "Indian English",
    "hi-IN": "Hindi",
}

# ---------------------------------------------------------------------------
# Emotion / style taxonomy (fixed, closed set)
# ---------------------------------------------------------------------------
EMOTION_LABELS = [
    "neutral",
    "happy",
    "sad",
    "excited",
    "angry",
    "formal",
    "calm",
    "whisper",
    "serious",
    "surprised",
]

# ---------------------------------------------------------------------------
# Quality thresholds (tuned iteratively — see notebook 06)
# ---------------------------------------------------------------------------
MIN_LANG_PROB = 0.70          # min ASR language-detection confidence
MIN_SNR_DB = 15.0             # estimated signal-to-noise floor
MAX_SILENCE_RATIO = 0.55      # clips are time windows; tolerate some internal silence
MIN_WORDS = 5                 # reject near-empty transcripts

# Sarvam models
ASR_MODEL = "saaras:v3"
LLM_MODEL = "sarvam-30b"     # chat-completions model id (sarvam-m was deprecated)
