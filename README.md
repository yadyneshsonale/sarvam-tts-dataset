# Indic TTS Dataset Pipeline (Sarvam APIs)

A reproducible pipeline that builds a **~60-minute, single-speaker TTS training dataset** —
~30 min **Indian English** + ~30 min **Hindi** — from YouTube sources, with accurate
transcripts and per-clip **emotion/style tags**, published as a **public HuggingFace dataset**.

Built for the Sarvam AI data-curation assignment. The emphasis is **data quality and
curation**, not scripting: every stage has a *listen / look / iterate* loop.

## Pipeline

| Stage | Notebook | What it does |
|------|----------|--------------|
| 1 | `01_source_curation.ipynb` | Vet YouTube sources (single speaker, clean, reusable license) → `metadata/sources.csv` |
| 2 | `02_download_preprocess.ipynb` | `yt-dlp` download → ffmpeg normalize to mono/16 kHz/loudness-normalized WAV |
| 3 | `03_diarize_segment.ipynb` | Sarvam **Batch ASR + diarization** → keep dominant speaker → pack into ~30 s clips |
| 4 | `04_transcribe.ipynb` | Sarvam **REST `saaras:v3`** per-clip transcription + language confidence |
| 5 | `05_emotion_tag.ipynb` | Sarvam **LLM** tags each clip from a fixed taxonomy, then manual listening calibration |
| 6 | `06_qc_filter.ipynb` | Score (duration, SNR, silence, lang-prob), tune thresholds, balance to ~30 min/lang |
| 7 | `07_build_push_hf.ipynb` | Build `datasets.Dataset` (Audio feature) → `push_to_hub(private=False)` |

`src/` holds the reusable logic: `config.py`, `sarvam_client.py`, `audio_utils.py`,
`segmentation.py`, `emotion_tagging.py`, `qc.py`, `build_dataset.py`.

## Emotion taxonomy (fixed, closed set)

`neutral, happy, sad, excited, angry, formal, calm, whisper, serious, surprised`

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in SARVAM_API_KEY, HF_TOKEN, HF_DATASET_REPO
```

Requires `ffmpeg` and `yt-dlp` on PATH.

Get a Sarvam key at https://dashboard.sarvam.ai/ and an HF write token at
https://huggingface.co/settings/tokens.

## Run

Edit `metadata/sources.csv` with real, vetted URLs, then run notebooks `01`→`07` in order.
Each notebook writes a CSV under `metadata/` that the next stage consumes, so stages are
restartable. Audio artifacts under `data/` are git-ignored.

## Dataset schema

| column | type | description |
|--------|------|-------------|
| `audio` | Audio(16 kHz) | mono WAV clip (~5–40 s, target 30 s) |
| `text` | string | transcript (`saaras:v3`, normalized) |
| `language` | string | `en-IN` or `hi-IN` |
| `emotion` | string | one label from the taxonomy |
| `speaker_id` | string | stable per-source speaker id |
| `source_url` | string | original YouTube URL (attribution) |
| `license` | string | source license |
| `duration_sec` | float | clip length |

## Data-quality principles

- **Source quality first** — bad sources can't be fixed downstream; vet by listening.
- **Single speaker per clip** — diarization keeps only the dominant speaker; cross-talk dropped.
- **Clean cuts** — clips break on sentence/silence boundaries, never mid-word.
- **Hybrid emotion tagging** — LLM first pass + manual acoustic calibration.
- **Listen at every stage** — segmentation, transcription, tagging and QC each have audio spot-checks.
- **Licensing** — prefer Creative Commons / reusable sources for a safe public release; attribution retained.

## Deliverables

- Public HuggingFace dataset (`HF_DATASET_REPO`)
- This repository (public)
- `reports/report.md` → exported to `reports/report.pdf`
