from __future__ import annotations

from pathlib import Path

from transcriber.domain.models import SpeakerSegment
from transcriber.exceptions import DependencyError, DiarizationConfigError

DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"
SEGMENTATION_MODEL = "pyannote/segmentation-3.0"


def _is_huggingface_access_error(exc: Exception) -> bool:
    message = str(exc).lower()
    access_error_markers = (
        "gated",
        "private",
        "restricted",
        "not authorized",
        "unauthorized",
        "401",
        "403",
        "repository not found",
        "invalid username or password",
        "accept",
        "terms",
    )
    model_markers = (
        "huggingface",
        "hugging face",
        "hf.co",
        "pyannote",
        DIARIZATION_MODEL,
        SEGMENTATION_MODEL,
    )
    return any(marker in message for marker in access_error_markers) and any(
        marker in message for marker in model_markers
    )


def _format_huggingface_access_error(exc: Exception) -> str:
    return (
        "Erro: nao foi possivel acessar o modelo de diarizacao no Hugging Face.\n"
        "\n"
        "Esse modelo e gated: antes de rodar a diarizacao, abra estes links com a mesma conta "
        "do seu HF_TOKEN e aceite os termos de uso:\n"
        f"- https://huggingface.co/{DIARIZATION_MODEL}\n"
        f"- https://huggingface.co/{SEGMENTATION_MODEL}\n"
        "\n"
        "Depois confirme que o token tem permissao de leitura e rode novamente com HF_TOKEN "
        "configurado ou com --hf-token.\n"
        f"Causa original: {exc}"
    )


def _resolve_annotation(diarization_output):
    if hasattr(diarization_output, "itertracks"):
        return diarization_output

    for attr_name in ("speaker_diarization", "annotation", "diarization"):
        candidate = getattr(diarization_output, attr_name, None)
        if candidate is not None and hasattr(candidate, "itertracks"):
            return candidate

    raise DependencyError(
        "Erro: saída de diarização em formato inesperado. "
        f"Tipo recebido: {type(diarization_output).__name__}"
    )


def diarize_audio(
    audio_path: Path,
    hf_token: str | None,
    device: str,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
) -> list[SpeakerSegment]:
    if not hf_token:
        raise DiarizationConfigError("Erro: diarização requer HF_TOKEN configurado ou --hf-token informado.")

    try:
        import torch
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise DependencyError(
            "Erro: dependência ausente para diarização. Instale pyannote.audio e torch."
        ) from exc

    try:
        pipeline = Pipeline.from_pretrained(
            DIARIZATION_MODEL,
            token=hf_token,
        )
        if device != "cpu":
            pipeline.to(torch.device(device))
    except Exception as exc:  # pragma: no cover - depends on external model stack
        if _is_huggingface_access_error(exc):
            raise DependencyError(_format_huggingface_access_error(exc)) from exc
        raise DependencyError(f"Erro: não foi possível carregar pipeline de diarização. Causa original: {exc}") from exc

    diarization_output = pipeline(
        str(audio_path),
        min_speakers=min_speakers,
        max_speakers=max_speakers,
    )
    annotation = _resolve_annotation(diarization_output)
    return [
        SpeakerSegment(
            start=float(turn.start),
            end=float(turn.end),
            speaker=str(speaker),
        )
        for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]
