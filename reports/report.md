# Indic TTS Dataset — Report

> Draft outline to fill in as you run the pipeline. Export to `report.pdf` for submission
> (e.g. `pandoc reports/report.md -o reports/report.pdf` or VS Code Markdown PDF).

## 1. What I built & how the pipeline works
- Goal: ~60 min single-speaker TTS dataset (~30 min Indian English + ~30 min Hindi), ~120 clips of ~30 s, with transcripts + emotion tags, published publicly on HuggingFace.
- Architecture: 7-stage notebook pipeline backed by `src/` modules. Sarvam Batch ASR + diarization for speaker separation, REST `saaras:v3` for clean per-clip transcripts, Sarvam LLM for emotion tagging.
- (Insert pipeline diagram + per-stage description.)

## 2. Sources & curation decisions
- Table of final sources: id, URL, language, domain, speaker, license.
- Why each was kept/dropped after listening (music under speech, reverb, multi-speaker overlap, license).

## 3. Iterations to improve quality
- Segmentation: `merge_spans(max_gap)` and `pack_clips(target)` tuning — before/after clip quality.
- Thresholds: how `MIN_SNR_DB`, `MAX_SILENCE_RATIO`, `MIN_LANG_PROB` were set by inspecting distributions + listening to borderline cases.
- Transcription mode: `transcribe` vs `verbatim` comparison (if explored).
- Emotion calibration: text-only LLM vs after manual override — example corrections.

## 4. What worked / what didn't
- Worked: ...
- Didn't: ... (e.g. diarization splitting a single speaker into two ids, hallucinated transcripts on silence, label collapse to `neutral`).

## 5. Quality observations & decisions
- Final stats: clips/minutes per language, emotion distribution, speaker count.
- SNR / duration distributions.
- Trade-offs made (balance vs total duration, emotion variety vs cleanliness).

## 6. What I'd improve with more time
- Word-level forced alignment for tighter cuts.
- Dedicated audio emotion classifier instead of text-only first pass.
- Larger source pool + de-duplication; loudness consistency checks across speakers.
- Human second-pass review of every clip.

## Appendix
- Final dataset URL: https://huggingface.co/datasets/<repo>
- Repo URL: <github>
