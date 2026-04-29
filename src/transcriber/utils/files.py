from __future__ import annotations

from pathlib import Path

from transcriber.exceptions import InputValidationError


SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".mp4", ".aac", ".flac"}


def validate_input_file(path: Path) -> None:
    if not path.exists():
        raise InputValidationError(f"Erro: arquivo de entrada não encontrado: {path}")
    if not path.is_file():
        raise InputValidationError(f"Erro: caminho de entrada não é um arquivo regular: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        formats = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise InputValidationError(
            f"Erro: formato de arquivo não suportado: {path.suffix.lower()}\n"
            f"Formatos aceitos: {formats}"
        )


def ensure_output_directory(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
