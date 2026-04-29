from transcriber.domain.models import SpeakerSegment, TranscriptSegment
from transcriber.pipeline.merge import UNKNOWN_SPEAKER, group_consecutive_segments, merge_segments


def test_merge_uses_largest_overlap():
    transcript_segments = [
        TranscriptSegment(start=0.0, end=2.0, text="Olá."),
        TranscriptSegment(start=2.1, end=5.0, text="Vamos começar a entrevista."),
    ]
    speaker_segments = [
        SpeakerSegment(start=0.0, end=1.5, speaker="SPEAKER_00"),
        SpeakerSegment(start=1.5, end=5.0, speaker="SPEAKER_01"),
    ]

    merged = merge_segments(transcript_segments, speaker_segments)

    assert [segment.speaker for segment in merged] == ["SPEAKER_00", "SPEAKER_01"]


def test_group_consecutive_segments_merges_adjacent_speakers():
    merged = merge_segments(
        [
            TranscriptSegment(start=0.0, end=1.0, text="Primeira."),
            TranscriptSegment(start=1.1, end=2.0, text="Segunda."),
            TranscriptSegment(start=2.1, end=3.0, text="Terceira."),
        ],
        [
            SpeakerSegment(start=0.0, end=2.0, speaker="SPEAKER_00"),
            SpeakerSegment(start=2.0, end=3.0, speaker="SPEAKER_01"),
        ],
    )

    grouped = group_consecutive_segments(merged)

    assert len(grouped) == 2
    assert grouped[0].text == "Primeira. Segunda."
    assert grouped[0].speaker == "SPEAKER_00"
    assert grouped[1].speaker == "SPEAKER_01"


def test_merge_without_speaker_segments_marks_unknown():
    merged = merge_segments(
        [TranscriptSegment(start=0.0, end=1.0, text="Sem speaker.")],
        [],
    )

    assert merged[0].speaker == UNKNOWN_SPEAKER
