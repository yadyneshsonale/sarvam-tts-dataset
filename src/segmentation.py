"""Segmentation: turn diarized full-audio into clean ~30s single-speaker clips.

Strategy
--------
1. From the Sarvam batch diarized transcript, keep only spans belonging to the
   single dominant speaker (the one with the most total speaking time).
2. Merge adjacent same-speaker spans separated by short gaps.
3. Greedily pack merged spans into clips close to TARGET_CLIP_SEC, cutting on
   span/sentence boundaries so we never split mid-word.
4. Optionally refine cut points to the nearest silence using VAD.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import config


@dataclass
class Span:
    start: float
    end: float
    speaker_id: str
    text: str

    @property
    def dur(self) -> float:
        return self.end - self.start


@dataclass
class Clip:
    start: float
    end: float
    speaker_id: str
    text: str
    spans: list[Span] = field(default_factory=list)

    @property
    def dur(self) -> float:
        return self.end - self.start

    @property
    def speech_sec(self) -> float:
        """Actual voiced seconds inside the clip (sum of span durations)."""
        return sum(s.dur for s in self.spans) if self.spans else self.dur

    @property
    def speech_ratio(self) -> float:
        """Fraction of the clip that is speech (1.0 = no internal pauses)."""
        return self.speech_sec / self.dur if self.dur > 0 else 0.0


def parse_diarized(result: dict[str, Any]) -> list[Span]:
    """Extract Span list from a Sarvam batch diarized_transcript result."""
    entries = (result.get("diarized_transcript") or {}).get("entries") or []
    spans: list[Span] = []
    for e in entries:
        start = e.get("start_time_seconds")
        end = e.get("end_time_seconds")
        if start is None or end is None or end <= start:
            continue
        spans.append(
            Span(
                start=float(start),
                end=float(end),
                speaker_id=str(e.get("speaker_id", "0")),
                text=(e.get("transcript") or "").strip(),
            )
        )
    return spans


def dominant_speaker(spans: list[Span]) -> str:
    totals: dict[str, float] = {}
    for s in spans:
        totals[s.speaker_id] = totals.get(s.speaker_id, 0.0) + s.dur
    return max(totals, key=totals.get) if totals else "0"


def merge_spans(spans: list[Span], max_gap: float = 0.6) -> list[Span]:
    """Merge consecutive same-speaker spans separated by <= max_gap seconds."""
    if not spans:
        return []
    spans = sorted(spans, key=lambda s: s.start)
    merged = [Span(spans[0].start, spans[0].end, spans[0].speaker_id, spans[0].text)]
    for s in spans[1:]:
        last = merged[-1]
        if s.speaker_id == last.speaker_id and s.start - last.end <= max_gap:
            last.end = s.end
            last.text = (last.text + " " + s.text).strip()
        else:
            merged.append(Span(s.start, s.end, s.speaker_id, s.text))
    return merged


def _split_at(s: Span, t: float) -> tuple[Span, Span]:
    """Split a span at absolute time `t`, dividing text proportionally by time."""
    frac = (t - s.start) / s.dur if s.dur > 0 else 0.0
    words = s.text.split()
    k = max(0, min(len(words), round(frac * len(words))))
    head = Span(s.start, t, s.speaker_id, " ".join(words[:k]))
    tail = Span(t, s.end, s.speaker_id, " ".join(words[k:]))
    return head, tail


def pack_clips(
    spans: list[Span],
    target: float = config.TARGET_CLIP_SEC,
    min_sec: float = config.MIN_CLIP_SEC,
    max_sec: float = config.MAX_CLIP_SEC,
) -> list[Clip]:
    """Cut the dominant-speaker timeline into fixed ~`target`-second clips.

    Sweeps spans in time order and closes a clip every ~`target` seconds of
    wall-clock, splitting a span where the window boundary falls. Internal
    pauses are kept (a clip is a continuous time window, silence included), so
    clips are a uniform ~30s rather than packed purely by speech density. The
    window length is held strictly below the STT cap (`max_sec` < 30s).
    """
    from collections import deque

    window = min(target, max_sec)
    dq: deque[Span] = deque(sorted(spans, key=lambda x: x.start))
    clips: list[Clip] = []

    while dq:
        clip_start = dq[0].start
        clip_end = clip_start + window
        cur: list[Span] = []
        while dq and dq[0].start < clip_end - 1e-6:
            s = dq.popleft()
            if s.end <= clip_end + 1e-6:
                cur.append(s)
            else:
                head, tail = _split_at(s, clip_end)
                if head.dur > 1e-3:
                    cur.append(head)
                dq.appendleft(tail)
                break
        if cur and (cur[-1].end - cur[0].start) >= min_sec:
            clips.append(
                Clip(
                    start=cur[0].start,
                    end=cur[-1].end,
                    speaker_id=cur[0].speaker_id,
                    text=" ".join(s.text for s in cur).strip(),
                    spans=list(cur),
                )
            )
    return clips



