"""05 · Emotion / Style Tagging

Assign one label per clip from a fixed taxonomy using the Sarvam LLM on the
transcript (first pass), then calibrate by listening and override where the
audio's delivery disagrees with the text-only guess.

Taxonomy: neutral, happy, sad, excited, angry, formal, calm, whisper, serious,
surprised.

Output: metadata/tagged.csv
"""
import sys
import pathlib

sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent))
import pandas as pd
from tqdm.auto import tqdm
from src import config, emotion_tagging


def main() -> pd.DataFrame:
    if not config.TRANSCRIPTS_CSV.exists():
        print(
            "metadata/transcripts.csv not found — run 04_transcribe.py first."
        )
        return pd.DataFrame()

    trans = pd.read_csv(config.TRANSCRIPTS_CSV)
    print(config.EMOTION_LABELS)

    # ------------------------------------------------------------------
    # First pass: LLM tag from transcript text.
    # ------------------------------------------------------------------
    labels = []
    for _, r in tqdm(trans.iterrows(), total=len(trans)):
        labels.append(
            emotion_tagging.tag_transcript(str(r.get("text", "")), r["language"])
        )
    trans["emotion"] = labels
    trans.to_csv(config.TAGGED_CSV, index=False)
    print("emotion distribution (text-only pass):")
    print(trans["emotion"].value_counts())

    # ------------------------------------------------------------------
    # Calibration: listen & override
    # Text-only tagging misses acoustic cues (a calm voice reading exciting
    # words, whispering, etc.). In notebook mode you'd listen to a sample per
    # label and correct the `emotion` column. Apply overrides below.
    # ------------------------------------------------------------------
    for label in trans["emotion"].unique():
        sub = trans[trans["emotion"] == label].head(2)
        print("===", label, "===")
        for _, r in sub.iterrows():
            print(" ", r["clip_id"], "|", str(r.get("text", ""))[:90])

    # Apply manual overrides here, e.g.:
    # overrides = {'en01_004':'whisper', 'hi02_011':'excited'}
    overrides: dict[str, str] = {}
    if overrides:
        trans.loc[trans["clip_id"].isin(overrides), "emotion"] = trans.loc[
            trans["clip_id"].isin(overrides), "clip_id"
        ].map(overrides)
        trans.to_csv(config.TAGGED_CSV, index=False)
        print("applied", len(overrides), "overrides")
    print(trans["emotion"].value_counts())

    return trans


if __name__ == "__main__":
    main()
