"""Assemble the final HuggingFace dataset and push it publicly.

Reads the curated manifest (metadata.csv) that lists, per accepted clip:
    audio_path, text, language, emotion, speaker_id, source_url, license,
    duration_sec
and produces a `datasets.Dataset` with a proper Audio() feature, then pushes
it to the Hub as a public dataset.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config


REQUIRED_COLUMNS = [
    "audio_path",
    "text",
    "language",
    "emotion",
    "speaker_id",
    "source_url",
    "license",
    "duration_sec",
]


def build_dataset(manifest_csv: str | Path = config.FINAL_CSV):
    """Build a datasets.Dataset from the curated manifest CSV."""
    from datasets import Audio, Dataset

    df = pd.read_csv(manifest_csv)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"manifest missing columns: {missing}")

    # Resolve audio paths and rename to the HF-conventional `audio` column.
    df = df.copy()
    df["audio"] = df["audio_path"].apply(lambda p: str(Path(p).resolve()))
    df = df.drop(columns=["audio_path"])

    ds = Dataset.from_pandas(df, preserve_index=False)
    ds = ds.cast_column("audio", Audio(sampling_rate=config.TARGET_SR))
    return ds


def save_local(ds, out_dir=config.LOCAL_DATASET_DIR):
    """Save the dataset to disk locally (push to the Hub later). Returns the path."""
    from pathlib import Path

    out_dir = Path(out_dir)
    if out_dir.exists():
        import shutil

        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(out_dir))
    return out_dir


def push(ds, repo_id: str | None = None, token: str | None = None) -> str:
    """Push the dataset to the Hub as a PUBLIC dataset. Returns the repo id."""
    repo_id = repo_id or config.HF_DATASET_REPO
    token = token or config.HF_TOKEN
    if not repo_id:
        raise RuntimeError("HF_DATASET_REPO not set.")
    if not token:
        raise RuntimeError("HF_TOKEN not set.")
    ds.push_to_hub(repo_id, token=token, private=False)
    return repo_id


def summary(manifest_csv: str | Path = config.FINAL_CSV) -> pd.DataFrame:
    """Return a per-language duration + count + emotion-distribution summary."""
    df = pd.read_csv(manifest_csv)
    agg = (
        df.groupby("language")
        .agg(clips=("text", "size"), total_minutes=("duration_sec", lambda s: round(s.sum() / 60, 1)))
        .reset_index()
    )
    return agg
