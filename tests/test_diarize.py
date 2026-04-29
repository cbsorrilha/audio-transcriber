from transcriber.pipeline.diarize import (
    _format_huggingface_access_error,
    _is_huggingface_access_error,
)


def test_detects_huggingface_gated_model_error():
    exc = RuntimeError(
        "403 Client Error: Forbidden for url: "
        "https://huggingface.co/pyannote/speaker-diarization-3.1. "
        "You must accept the terms to access this gated repository."
    )

    assert _is_huggingface_access_error(exc)


def test_ignores_unrelated_model_load_error():
    exc = RuntimeError("CUDA out of memory while loading model")

    assert not _is_huggingface_access_error(exc)


def test_formats_huggingface_access_error_with_next_steps():
    message = _format_huggingface_access_error(RuntimeError("403 Forbidden"))

    assert "nao foi possivel acessar o modelo de diarizacao" in message
    assert "https://huggingface.co/pyannote/speaker-diarization-3.1" in message
    assert "https://huggingface.co/pyannote/segmentation-3.0" in message
    assert "HF_TOKEN" in message
