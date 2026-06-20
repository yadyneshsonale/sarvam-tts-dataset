"""02 · Download & Preprocess

Download bestaudio for each source with `yt-dlp`, then normalize to
mono / 16 kHz / loudness-normalized WAV (the format Sarvam ASR works best with).

Outputs:
- data/raw/<source_id>.m4a       — original audio
- data/processed/<source_id>.wav — normalized full-length audio
"""
import sys
import pathlib

sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent))
import pandas as pd
from tqdm.auto import tqdm
from src import config, audio_utils


def main() -> None:
    sources = pd.read_csv(config.SOURCES_CSV)
    sources = sources[
        ~sources["url"].str.contains("REPLACE_ME", na=False)
    ].reset_index(drop=True)
    print(f"{len(sources)} real sources to process")

    if len(sources) == 0:
        print(
            "No real sources found — replace REPLACE_ME URLs in "
            "metadata/sources.csv, then re-run."
        )
        return

    # ------------------------------------------------------------------
    # Download (skips files already present)
    # ------------------------------------------------------------------
    for _, row in tqdm(sources.iterrows(), total=len(sources)):
        raw = config.RAW_DIR / f"{row['source_id']}.m4a"
        if raw.exists():
            continue
        try:
            audio_utils.download_audio(row["url"], config.RAW_DIR / row["source_id"])
            print("downloaded", row["source_id"])
        except Exception as e:
            print("FAILED", row["source_id"], e)

    # ------------------------------------------------------------------
    # Normalize -> mono 16k loudness-normalized wav
    # ------------------------------------------------------------------
    for _, row in tqdm(sources.iterrows(), total=len(sources)):
        raw = config.RAW_DIR / f"{row['source_id']}.m4a"
        out = config.PROCESSED_DIR / f"{row['source_id']}.wav"
        if not raw.exists() or out.exists():
            continue
        try:
            audio_utils.normalize_audio(raw, out)
            print(
                "normalized",
                row["source_id"],
                round(audio_utils.duration_seconds(out) / 60, 1),
                "min",
            )
        except Exception as e:
            print("FAILED", row["source_id"], e)

    # ------------------------------------------------------------------
    # Listen-check (script mode: just report durations of normalized files)
    # ------------------------------------------------------------------
    sample = sorted(config.PROCESSED_DIR.glob("*.wav"))
    for p in sample[:2]:
        print(p.name, round(audio_utils.duration_seconds(p) / 60, 1), "min")


if __name__ == "__main__":
    main()
