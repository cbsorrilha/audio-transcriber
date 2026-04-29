from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass(slots=True)
class SpeakerSegment:
    start: float
    end: float
    speaker: str


@dataclass(slots=True)
class AttributedSegment:
    start: float
    end: float
    speaker: str
    text: str
