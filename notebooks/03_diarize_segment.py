"""03 · Diarize & Segment

Run the Sarvam Batch API with diarization on each normalized full-length file,
keep only the dominant single speaker's spans, then pack them into ~30s clips on
sentence/span boundaries.

Outputs:
- data/output/<source_id>.json        — raw diarized transcript
- data/segments/<source_id>_<n>.wav   — single-speaker clips
- metadata/segments.csv               — one row per clip
"""
import sys
import pathlib
import json

sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent))
import pandas as pd
from tqdm.auto import tqdm
from src import config, audio_utils, segmentation, sarvam_client


def main() -> pd.DataFrame:
    sources = pd.read_csv(config.SOURCES_CSV)
    sources = sources[
        ~sources["url"].str.contains("REPLACE_ME", na=False)
    ].reset_index(drop=True)

    if len(sources) == 0:
        print(
            "No real sources found — replace REPLACE_ME URLs in "
            "metadata/sources.csv, then re-run stages 02 and 03."
        )
        return pd.DataFrame()

    # ------------------------------------------------------------------
    # Diarize each source (one batch job per file). Saves json per source.
    # ------------------------------------------------------------------
    for _, row in tqdm(sources.iterrows(), total=len(sources)):
        wav = config.PROCESSED_DIR / f"{row['source_id']}.wav"
        out_json = config.OUTPUT_DIR / f"{row['source_id']}.json"
        if not wav.exists() or out_json.exists():
            continue
        tmp_dir = config.OUTPUT_DIR / row["source_id"]
        tmp_dir.mkdir(exist_ok=True)
        # The batch API caps input length; trim long sources to a safe duration.
        diar_wav = wav
        trimmed = None
        if audio_utils.duration_seconds(wav) > config.MAX_DIARIZE_SECONDS:
            trimmed = config.PROCESSED_DIR / f"{row['source_id']}_diar.wav"
            audio_utils.trim_audio(wav, trimmed, config.MAX_DIARIZE_SECONDS)
            diar_wav = trimmed
            print(
                f"trimmed {row['source_id']} to {config.MAX_DIARIZE_SECONDS}s "
                "for diarization (batch API limit)"
            )
        try:
            result = sarvam_client.diarize_audio(
                diar_wav, language_code=row["language"], output_dir=tmp_dir
            )
            with open(out_json, "w") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print("diarized", row["source_id"])
        except Exception as e:
            print("FAILED", row["source_id"], e)
        finally:
            if trimmed is not None and trimmed.exists():
                trimmed.unlink()

    # ------------------------------------------------------------------
    # Segment: keep dominant speaker, merge, pack into ~30s clips, cut wavs.
    # ------------------------------------------------------------------
    rows = []
    for _, src in tqdm(sources.iterrows(), total=len(sources)):
        out_json = config.OUTPUT_DIR / f"{src['source_id']}.json"
        wav = config.PROCESSED_DIR / f"{src['source_id']}.wav"
        if not out_json.exists():
            continue
        result = json.load(open(out_json))
        spans = segmentation.parse_diarized(result)
        if not spans:
            print("no diarized spans for", src["source_id"])
            continue
        dom = segmentation.dominant_speaker(spans)
        # Sarvam returns clean sentence-level entries; pack them directly into
        # ~30s clips. (Gap-merging would chain a continuous monologue into one
        # giant span, so we skip it here.)
        dom_spans = sorted(
            [s for s in spans if s.speaker_id == dom], key=lambda s: s.start
        )
        clips = segmentation.pack_clips(dom_spans)

        samples, sr = audio_utils.load_mono(wav)
        for i, clip in enumerate(clips):
            a, b = int(clip.start * sr), int(clip.end * sr)
            seg = samples[a:b]
            clip_id = f"{src['source_id']}_{i:03d}"
            out_wav = config.SEGMENTS_DIR / f"{clip_id}.wav"
            audio_utils.write_clip(seg, sr, out_wav)
            rows.append(
                {
                    "clip_id": clip_id,
                    "source_id": src["source_id"],
                    "language": src["language"],
                    "speaker_id": f"{src['source_id']}::{dom}",
                    "speaker_name": src["speaker_name"],
                    "source_url": src["url"],
                    "license": src["license"],
                    "start": round(clip.start, 2),
                    "end": round(clip.end, 2),
                    "duration_sec": round(clip.end - clip.start, 2),
                    "speech_sec": round(clip.speech_sec, 2),
                    "speech_ratio": round(clip.speech_ratio, 3),
                    "coarse_text": clip.text,
                    "audio_path": str(out_wav),
                }
            )

    seg_df = pd.DataFrame(rows)
    seg_df.to_csv(config.SEGMENTS_CSV, index=False)
    print(len(seg_df), "clips")
    if len(seg_df):
        print(
            seg_df.groupby("language")["duration_sec"].sum() / 60,
            "minutes per language",
        )

    # ------------------------------------------------------------------
    # Listen-check segmentation (script mode: print clip summaries)
    # ------------------------------------------------------------------
    for _, r in seg_df.sample(min(3, len(seg_df))).iterrows():
        print(r["clip_id"], r["duration_sec"], "s |", str(r["coarse_text"])[:80])

    return seg_df


if __name__ == "__main__":
    main()
