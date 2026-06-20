"""01 · Source Curation

Goal: assemble a vetted list of YouTube sources for the dataset — ~30 min of
Indian English and ~30 min of Hindi.

This is the most important *judgment* step. Coding can't fix bad sources. For
each candidate, listen before adding it and check:

- Single dominant speaker (interviews are fine if one person dominates long
  spans; we'll diarize and keep only that speaker).
- Clean audio: no background music under speech, minimal reverb, no heavy
  compression artifacts, consistent mic.
- License: prefer Creative Commons / clearly reusable content so the public HF
  dataset is safe. Record the license per source.
- Emotion variety: across all sources we want a spread (neutral, happy, excited,
  sad, formal, calm, serious, ...). Pick a mix of podcast / audiobook / news /
  storytelling.

Fill in `metadata/sources.csv` with real URLs, then run this script to validate.
"""
import sys
import pathlib

sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent))
import pandas as pd
from src import config


def main() -> pd.DataFrame:
    sources = pd.read_csv(config.SOURCES_CSV)
    print("Loaded sources.csv:")
    print(sources)

    # ------------------------------------------------------------------
    # Validate the source list
    # Check required columns, language codes, and that no placeholder URLs remain.
    # ------------------------------------------------------------------
    REQUIRED = {
        "source_id",
        "url",
        "language",
        "domain",
        "speaker_name",
        "license",
        "notes",
    }
    missing = REQUIRED - set(sources.columns)
    assert not missing, f"sources.csv missing columns: {missing}"

    bad_lang = set(sources["language"]) - set(config.LANGUAGES)
    assert not bad_lang, f"unexpected language codes: {bad_lang}"

    placeholders = sources[sources["url"].str.contains("REPLACE_ME", na=False)]
    if len(placeholders):
        print("\nWARNING: replace these placeholder rows before downloading:")
        print(placeholders[["source_id", "url"]].to_string(index=False))
    else:
        print("\nAll URLs look real.")

    print("\nPer-language source counts:")
    print(sources.groupby("language").size())
    print("\nDomain mix (for emotion variety):")
    print(sources.groupby("domain").size())

    return sources


if __name__ == "__main__":
    main()
