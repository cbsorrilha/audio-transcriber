from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from pathlib import Path


DEFAULT_BATCH_SIZE = 8
DEFAULT_LANGUAGE = "auto"
DEFAULT_MODEL = "medium"
DEFAULT_OUTPUT_FORMAT = "txt"
SUPPORTED_LANGUAGES = {"auto", "pt", "en"}
SUPPORTED_MODELS = {"tiny", "base", "small", "medium", "large-v2", "large-v3"}
SUPPORTED_OUTPUT_FORMATS = {"txt"}
SUPPORTED_COMPUTE_TYPES = {"float16", "int8", "int8_float16", "float32"}
SUPPORTED_DEVICES = {"cpu", "cuda", "mps"}


def load_dotenv(dotenv_path: str | Path = ".env") -> None:
    path = Path(dotenv_path)
    if not path.exists() or not path.is_file():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def detect_default_model() -> str:
    return os.getenv("TRANSCRIBER_DEFAULT_MODEL", DEFAULT_MODEL)


def detect_default_device() -> str:
    env_device = os.getenv("TRANSCRIBER_DEFAULT_DEVICE")
    if env_device:
        return env_device

    try:
        import torch
    except ImportError:
        return "cpu"

    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def default_compute_type_for(device: str) -> str:
    return "float16" if device in {"cuda", "mps"} else "int8"


@dataclass(slots=True)
class AppConfig:
    language: str = DEFAULT_LANGUAGE
    model: str = detect_default_model()
    device: str = detect_default_device()
    batch_size: int = DEFAULT_BATCH_SIZE
    compute_type: str | None = None
    with_timestamps: bool = False
    min_speakers: int | None = None
    max_speakers: int | None = None
    hf_token: str | None = os.getenv("HF_TOKEN")
    output_format: str = DEFAULT_OUTPUT_FORMAT

    def resolved_compute_type(self) -> str:
        return self.compute_type or default_compute_type_for(self.device)
