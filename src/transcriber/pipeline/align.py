from __future__ import annotations

from pathlib import Path

from transcriber.domain.models import TranscriptSegment
from transcriber.logger import get_logger
from transcriber.pipeline.transcribe import TranscriptionResult


logger = get_logger(__name__)


def align_transcript(
    audio_path: Path,
    transcript_result: TranscriptionResult,
    device: str,
) -> list[TranscriptSegment]:
    try:
        import whisperx
    except ImportError:
        logger.warning("whisperx indisponível para alinhamento; usando timestamps brutos.")
        return transcript_result.segments

    language_code = transcript_result.detected_language or transcript_result.raw_result.get("language")
    if not language_code:
        return transcript_result.segments

    try:
        align_model, metadata = whisperx.load_align_model(language_code=language_code, device=device)
        aligned = whisperx.align(
            transcript_result.raw_result["segments"],
            align_model,
            metadata,
            str(audio_path),
            device,
            return_char_alignments=False,
        )
    except Exception:  # pragma: no cover - depends on external model stack
        logger.warning("Falha no alinhamento; usando timestamps brutos da transcrição.")
        return transcript_result.segments

    return [
        TranscriptSegment(
            start=float(segment["start"]),
            end=float(segment["end"]),
            text=str(segment["text"]).strip(),
        )
        for segment in aligned.get("segments", [])
        if str(segment.get("text", "")).strip()
    ]
