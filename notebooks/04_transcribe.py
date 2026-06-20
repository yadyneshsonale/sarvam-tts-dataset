"""04 · Per-clip Transcription

The batch diarized transcript is coarse. Here we re-transcribe each clip with the
REST `saaras:v3` model for clean, normalized transcripts and a per-clip
`language_probability` (used later for QC).

To conserve API quota, only the top `TRANSCRIBE_LIMIT` candidate clips — ranked
by audio speech-density (most speaking, highest SNR) — are transcribed, rather
than every cut clip.

Output: metadata/transcripts.csv
"""
import sys
import pathlib

sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent))
import pandas as pd
from tqdm.auto import tqdm
from src import config, sarvam_client, audio_utils


def _audio_rank(seg: pd.DataFrame) -> pd.DataFrame:
    """Score clips by audio only (no API) and return them best-first.

    speaking_sec = duration x (1 - silence_ratio) prioritizes dense speech;
    SNR breaks ties. Clips outside the duration band or below the SNR floor are
    dropped so we never waste an API call on a clip QC would reject anyway.
    """
    rows = []
    for _, r in tqdm(seg.iterrows(), total=len(seg), desc="audio scoring"):
        try:
            samples, sr = audio_utils.load_mono(r["audio_path"])
            dur = len(samples) / sr if sr else 0.0
            snr = audio_utils.estimate_snr_db(samples)
            sil = audio_utils.silence_ratio(samples, sr)
        except Exception as e:
            print("audio-score FAILED", r["clip_id"], e)
            continue
        if dur < config.MIN_CLIP_SEC or dur > config.MAX_CLIP_SEC:
            continue
        if snr < config.MIN_SNR_DB:
            continue
        rows.append(
            {
                "clip_id": r["clip_id"],
                "pre_snr_db": round(snr, 1),
                "pre_silence_ratio": round(sil, 3),
                "pre_speaking_sec": round(dur * (1.0 - sil), 2),
            }
        )
    ranked = pd.DataFrame(rows)
    if len(ranked):
        ranked = ranked.sort_values(
            ["pre_speaking_sec", "pre_snr_db"], ascending=[False, False]
        )
    return ranked


def main() -> pd.DataFrame:
    if not config.SEGMENTS_CSV.exists():
        print(
            "metadata/segments.csv not found — run 03_diarize_segment.py first."
        )
        return pd.DataFrame()

    seg = pd.read_csv(config.SEGMENTS_CSV)
    print(len(seg), "cut clips; pre-ranking by audio to limit API usage")

    ranked = _audio_rank(seg)
    if not len(ranked):
        print("No clips passed the audio pre-filter (SNR / duration).")
        seg.head(0).to_csv(config.TRANSCRIPTS_CSV, index=False)
        return pd.DataFrame()

    keep_ids = ranked.head(config.TRANSCRIBE_LIMIT)["clip_id"].tolist()
    seg = seg[seg["clip_id"].isin(keep_ids)].reset_index(drop=True)
    print(
        f"transcribing {len(seg)} candidate clips "
        f"(top {config.TRANSCRIBE_LIMIT} of {len(ranked)} that passed pre-filter)"
    )

    records = []
    for _, r in tqdm(seg.iterrows(), total=len(seg)):
        try:
            resp = sarvam_client.transcribe_clip_with_retry(
                r["audio_path"], language_code=r["language"], mode="transcribe"
            )
            records.append(
                {
                    "clip_id": r["clip_id"],
                    "text": (resp.get("transcript") or "").strip(),
                    "detected_language": resp.get("language_code"),
                    "language_probability": resp.get("language_probability"),
                }
            )
        except Exception as e:
            print("FAILED", r["clip_id"], e)
            records.append(
                {
                    "clip_id": r["clip_id"],
                    "text": "",
                    "detected_language": None,
                    "language_probability": 0.0,
                }
            )

    tx = pd.DataFrame(records)
    trans = seg.merge(tx, on="clip_id", how="left") if len(tx) else seg
    trans.to_csv(config.TRANSCRIPTS_CSV, index=False)
    print("saved", config.TRANSCRIPTS_CSV)
    cols = [
        "clip_id",
        "language",
        "detected_language",
        "language_probability",
        "text",
    ]
    print(trans[[c for c in cols if c in trans.columns]].head(10))

    # Transcript sanity-check (script mode: print a sample)
    for _, r in trans.sample(min(4, len(trans))).iterrows():
        print(
            r["clip_id"],
            "| lang",
            r.get("detected_language"),
            "p=",
            r.get("language_probability"),
        )
        print("  ", str(r.get("text", ""))[:160])

    return trans


if __name__ == "__main__":
    main()
