from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from transcriber.exceptions import DependencyError
from transcriber.utils.files import ensure_output_directory, validate_input_file


def validate_paths(input_path: Path, output_path: Path) -> None:
    validate_input_file(input_path)
    ensure_output_directory(output_path)


def prepare_audio(input_path: Path, working_directory: Path) -> Path:
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise DependencyError("Erro: ffmpeg não encontrado no sistema ou falha ao converter o áudio.")

    output_path = working_directory / "normalized.wav"
    cmd = [
        ffmpeg_path,
        "-y",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise DependencyError("Erro: ffmpeg não encontrado no sistema ou falha ao converter o áudio.")
    return output_path
