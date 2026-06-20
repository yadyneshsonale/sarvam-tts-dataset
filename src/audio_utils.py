"""Audio download, normalization and quality-metric utilities."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def download_audio(url: str, out_path: str | Path) -> Path:
    """Download bestaudio from a YouTube URL to `out_path` (extension forced to .m4a).

    Uses yt-dlp. Returns the path to the downloaded file.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    template = str(out_path.with_suffix(".%(ext)s"))
    cmd = [
        "yt-dlp",
        "-f", "bestaudio",
        "-x", "--audio-format", "m4a",
        "--no-playlist",
        "-o", template,
        url,
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    produced = out_path.with_suffix(".m4a")
    return produced


def trim_audio(in_path: str | Path, out_path: str | Path, max_seconds: float) -> Path:
    """Write the first `max_seconds` of `in_path` to `out_path` (re-encoded WAV)."""
    in_path, out_path = Path(in_path), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-i", str(in_path),
        "-t", str(max_seconds),
        "-c", "copy",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out_path


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------
def normalize_audio(
    in_path: str | Path,
    out_path: str | Path,
    sr: int = config.TARGET_SR,
    lufs: float = config.TARGET_LUFS,
) -> Path:
    """Convert to mono, resample to `sr`, and loudness-normalize via ffmpeg loudnorm.

    Writes a 16-bit PCM WAV to `out_path`.
    """
    in_path, out_path = Path(in_path), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-i", str(in_path),
        "-ac", str(config.CHANNELS),
        "-ar", str(sr),
        "-af", f"loudnorm=I={lufs}:TP=-1.5:LRA=11",
        "-c:a", "pcm_s16le",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out_path


def write_clip(samples: np.ndarray, sr: int, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), samples, sr, subtype="PCM_16")
    return out_path


# ---------------------------------------------------------------------------
# Quality metrics
# ---------------------------------------------------------------------------
def load_mono(path: str | Path) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(path), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data, sr


def duration_seconds(path: str | Path) -> float:
    info = sf.info(str(path))
    return info.frames / info.samplerate


def estimate_snr_db(samples: np.ndarray, frame: int = 2048) -> float:
    """Rough SNR estimate: ratio of speech-frame energy to noise-floor energy.

    Noise floor is taken as the 10th percentile of frame RMS; signal as the
    75th percentile. Returns dB. Not exact, but a useful relative filter.
    """
    if len(samples) < frame:
        return 0.0
    n = len(samples) // frame
    frames = samples[: n * frame].reshape(n, frame)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-10)
    noise = np.percentile(rms, 10)
    signal = np.percentile(rms, 75)
    if noise <= 0:
        return 60.0
    return float(20.0 * np.log10(signal / noise))


def silence_ratio(samples: np.ndarray, sr: int, thresh_db: float = -40.0,
                  frame_ms: int = 30) -> float:
    """Fraction of frames below `thresh_db` relative to peak (proxy for silence)."""
    frame = max(1, int(sr * frame_ms / 1000))
    n = len(samples) // frame
    if n == 0:
        return 1.0
    frames = samples[: n * frame].reshape(n, frame)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-10)
    peak = np.max(rms) + 1e-10
    db = 20.0 * np.log10(rms / peak)
    return float(np.mean(db < thresh_db))
