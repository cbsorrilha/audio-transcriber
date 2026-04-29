from __future__ import annotations

from transcriber.domain.models import AttributedSegment, SpeakerSegment, TranscriptSegment


UNKNOWN_SPEAKER = "UNKNOWN_SPEAKER"


def _overlap(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


def _distance(segment: TranscriptSegment, speaker: SpeakerSegment) -> float:
    if _overlap(segment.start, segment.end, speaker.start, speaker.end) > 0:
        return 0.0
    if segment.end < speaker.start:
        return speaker.start - segment.end
    return segment.start - speaker.end


def assign_speaker(segment: TranscriptSegment, speaker_segments: list[SpeakerSegment]) -> str:
    if not speaker_segments:
        return UNKNOWN_SPEAKER

    best_speaker = None
    best_overlap = -1.0
    for speaker_segment in speaker_segments:
        current_overlap = _overlap(
            segment.start,
            segment.end,
            speaker_segment.start,
            speaker_segment.end,
        )
        if current_overlap > best_overlap:
            best_overlap = current_overlap
            best_speaker = speaker_segment.speaker

    if best_overlap > 0 and best_speaker:
        return best_speaker

    nearest = min(speaker_segments, key=lambda speaker_segment: _distance(segment, speaker_segment))
    return nearest.speaker if nearest else UNKNOWN_SPEAKER


def merge_segments(
    transcript_segments: list[TranscriptSegment],
    speaker_segments: list[SpeakerSegment],
) -> list[AttributedSegment]:
    return [
        AttributedSegment(
            start=segment.start,
            end=segment.end,
            speaker=assign_speaker(segment, speaker_segments),
            text=segment.text.strip(),
        )
        for segment in transcript_segments
        if segment.text.strip()
    ]


def group_consecutive_segments(
    segments: list[AttributedSegment],
) -> list[AttributedSegment]:
    if not segments:
        return []

    grouped: list[AttributedSegment] = [segments[0]]
    for segment in segments[1:]:
        current = grouped[-1]
        if segment.speaker == current.speaker:
            grouped[-1] = AttributedSegment(
                start=current.start,
                end=segment.end,
                speaker=current.speaker,
                text=f"{current.text} {segment.text}".strip(),
            )
            continue
        grouped.append(segment)
    return grouped
