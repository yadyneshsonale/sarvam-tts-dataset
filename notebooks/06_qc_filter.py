"""06 · QC & Filter

Score every clip on duration, SNR, silence ratio, transcript length and ASR
language confidence. Inspect distributions, tune thresholds in src/config.py,
and produce the curated manifest.

This is iterative: run -> look at what's rejected -> adjust thresholds -> re-run.

Output: metadata/metadata.csv (accepted clips only)
"""
import sys
import pathlib

sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent))
import pandas as pd
from tqdm.auto import tqdm
from src import config, qc
import matplotlib

matplotlib.use("Agg")  # non-interactive backend for script mode
import matplotlib.pyplot as plt


def main() -> pd.DataFrame:
    if not config.TAGGED_CSV.exists():
        print("metadata/tagged.csv not found — run 05_emotion_tag.py first.")
        return pd.DataFrame()

    tagged = pd.read_csv(config.TAGGED_CSV)
    print(len(tagged), "clips")

    metrics = []
    for _, r in tqdm(tagged.iterrows(), total=len(tagged)):
        m = qc.evaluate_clip(
            r["audio_path"], str(r.get("text", "")), r.get("language_probability")
        )
        m["clip_id"] = r["clip_id"]
        metrics.append(m)
    qc_df = pd.DataFrame(metrics)
    # Drop columns the QC step recomputes so the merge doesn't create _x/_y
    # suffixes (qc_df values are authoritative).
    overlap = [c for c in qc_df.columns if c != "clip_id" and c in tagged.columns]
    scored = tagged.drop(columns=overlap).merge(qc_df, on="clip_id", how="left")
    if len(scored):
        print("pass rate:", round(100 * scored["passed"].mean(), 1), "%")
        print("\ntop rejection reasons:")
        print(
            scored.loc[~scored["passed"], "reasons"]
            .str.split(";")
            .explode()
            .value_counts()
        )

    # ------------------------------------------------------------------
    # Distributions to guide threshold tuning (saved to a PNG in script mode)
    # ------------------------------------------------------------------
    if len(scored):
        fig, ax = plt.subplots(1, 3, figsize=(14, 3))
        scored["duration_sec"].hist(ax=ax[0], bins=30)
        ax[0].set_title("duration (s)")
        scored["snr_db"].hist(ax=ax[1], bins=30)
        ax[1].set_title("SNR (dB)")
        scored["silence_ratio"].hist(ax=ax[2], bins=30)
        ax[2].set_title("silence ratio")
        out_png = config.METADATA_DIR / "qc_distributions.png"
        fig.savefig(out_png, bbox_inches="tight")
        plt.close(fig)
        print("saved distribution plot ->", out_png)

    # ------------------------------------------------------------------
    # Listen to borderline rejects (script mode: print reasons)
    # ------------------------------------------------------------------
    rejects = scored[~scored["passed"]].head(3) if len(scored) else scored
    for _, r in rejects.iterrows():
        print(r["clip_id"], "|", r["reasons"])

    # ------------------------------------------------------------------
    # Select up to TARGET_NUM_SAMPLES best ~30s samples (single-video mode)
    accepted = scored[scored["passed"]].copy() if len(scored) else scored
    if len(accepted):
        # "Where there is more speaking": rank by actual voiced seconds in the
        # clip (duration minus measured silence), then by SNR. This favors dense,
        # continuous-speech segments over ones padded with pauses.
        accepted["speaking_sec"] = accepted["duration_sec"] * (
            1.0 - accepted["silence_ratio"].fillna(0.0)
        )
        accepted = accepted.sort_values(
            ["speaking_sec", "snr_db"], ascending=[False, False]
        )
        final = accepted.head(config.TARGET_NUM_SAMPLES).drop(columns=["speaking_sec"])
        print(
            f"selected {len(final)} / {config.TARGET_NUM_SAMPLES} target samples "
            f"({round(final['duration_sec'].sum() / 60, 1)} min); "
            f"avg speech ratio "
            f"{round((1 - final['silence_ratio'].fillna(0).mean()) * 100)}%"
        )
        if len(final) < config.TARGET_NUM_SAMPLES:
            print(
                f"NOTE: only {len(final)} clips passed QC — provide a longer "
                "video or relax thresholds in src/config.py to reach "
                f"{config.TARGET_NUM_SAMPLES}."
            )
    else:
        final = pd.DataFrame()
    cols = [
        "clip_id",
        "audio_path",
        "text",
        "language",
        "emotion",
        "speaker_id",
        "source_url",
        "license",
        "duration_sec",
        "speech_sec",
        "speech_ratio",
        "snr_db",
        "silence_ratio",
        "language_probability",
    ]
    if len(final):
        final = final[[c for c in cols if c in final.columns]]
    final.to_csv(config.FINAL_CSV, index=False)
    print(
        "\nFINAL:",
        len(final),
        "clips,",
        round(final["duration_sec"].sum() / 60, 1) if len(final) else 0,
        "min total",
    )
    if len(final):
        print(final.groupby("language")["duration_sec"].sum() / 60)
        print("\nemotion distribution:")
        print(final["emotion"].value_counts())

    return final


if __name__ == "__main__":
    main()
