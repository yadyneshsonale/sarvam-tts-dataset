"""07 · Build & Save HuggingFace-ready Dataset (local first)

Assemble the curated manifest into a `datasets.Dataset` with a proper `Audio`
feature and SAVE IT LOCALLY (data/hf_dataset). The dataset is stored in the
HF-native format (`save_to_disk`), so pushing later is a one-liner.

Usage:
    python 07_build_push_hf.py            # build + save locally only
    python 07_build_push_hf.py --push     # also push to the Hub (needs .env creds)

Set HF_TOKEN and HF_DATASET_REPO in .env before using --push.
"""
import sys
import pathlib

sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent))
from src import config, build_dataset


def main() -> None:
    do_push = "--push" in sys.argv

    if not config.FINAL_CSV.exists():
        print("metadata/metadata.csv not found — run 06_qc_filter.py first.")
        return

    import pandas as pd

    try:
        manifest = pd.read_csv(config.FINAL_CSV)
    except pd.errors.EmptyDataError:
        manifest = pd.DataFrame()
    if manifest.empty:
        print(
            "metadata/metadata.csv has no accepted clips — nothing to build. "
            "(Stage 06 rejected every clip, e.g. low SNR.) Use a cleaner / "
            "longer video or relax thresholds in src/config.py, then re-run "
            "stages 02-06."
        )
        return

    print(build_dataset.summary())

    ds = build_dataset.build_dataset()
    print(ds)
    if len(ds):
        # Preview without the audio column (decoding audio would require torchcodec).
        preview = ds.select_columns([c for c in ds.column_names if c != "audio"])
        print(preview[0])

    # ------------------------------------------------------------------
    # Save locally first (HF-native format)
    # ------------------------------------------------------------------
    out_dir = build_dataset.save_local(ds)
    print(f"\nSaved dataset locally to: {out_dir}")
    print("Reload later with: datasets.load_from_disk(r'%s')" % out_dir)

    if not do_push:
        print(
            "\nNot pushing (no --push flag). Run "
            "`python 07_build_push_hf.py --push` to publish to the Hub."
        )
        return

    # ------------------------------------------------------------------
    # Optional: push to the Hub
    # ------------------------------------------------------------------
    if not (config.HF_TOKEN and config.HF_DATASET_REPO):
        print(
            "\n--push requested but HF_TOKEN / HF_DATASET_REPO are not set in "
            ".env — skipping push."
        )
        return
    print("repo:", config.HF_DATASET_REPO)
    repo = build_dataset.push(ds)
    print("Pushed to https://huggingface.co/datasets/" + repo)

    # Verify the published dataset
    from datasets import load_dataset

    reloaded = load_dataset(config.HF_DATASET_REPO, split="train")
    print(reloaded)
    # Read columns directly (avoids decoding the audio feature).
    print("text:", reloaded["text"][0])
    print("lang:", reloaded["language"][0], "| emotion:", reloaded["emotion"][0])


if __name__ == "__main__":
    main()
