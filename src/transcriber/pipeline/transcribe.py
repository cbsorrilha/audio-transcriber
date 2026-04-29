from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from transcriber.exceptions import DependencyError, ModelLoadError
from transcriber.domain.models import TranscriptSegment


@dataclass(slots=True)
class TranscriptionResult:
    segments: list[TranscriptSegment]
    raw_result: dict
    detected_language: str | None


def _import_whisperx():
    try:
        import whisperx
    except ImportError as exc:
        raise DependencyError(
            "Erro: dependência ausente para transcrição. Instale whisperx e torch."
        ) from exc
    return whisperx


def transcribe_audio(
    audio_path: Path,
    model: str,
    language: str,
    device: str,
    batch_size: int,
    compute_type: str,
) -> TranscriptionResult:
    whisperx = _import_whisperx()
    try:
        model_handle = whisperx.load_model(model, device=device, compute_type=compute_type)
    except Exception as exc:  # pragma: no cover - depends on external model stack
        raise ModelLoadError("Erro: não foi possível carregar o modelo de transcrição.", cause=exc) from exc

    options = {}
    if language != "auto":
        options["language"] = language

    raw_result = model_handle.transcribe(str(audio_path), batch_size=batch_size, **options)
    segments = [
        TranscriptSegment(
            start=float(segment["start"]),
            end=float(segment["end"]),
            text=str(segment["text"]).strip(),
        )
        for segment in raw_result.get("segments", [])
        if str(segment.get("text", "")).strip()
    ]
    return TranscriptionResult(
        segments=segments,
        raw_result=raw_result,
        detected_language=raw_result.get("language"),
    )
