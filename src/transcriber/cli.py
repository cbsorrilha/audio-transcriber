from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

from transcriber.config import (
    AppConfig,
    DEFAULT_BATCH_SIZE,
    DEFAULT_LANGUAGE,
    DEFAULT_MODEL,
    DEFAULT_OUTPUT_FORMAT,
    SUPPORTED_COMPUTE_TYPES,
    SUPPORTED_DEVICES,
    SUPPORTED_LANGUAGES,
    SUPPORTED_MODELS,
    SUPPORTED_OUTPUT_FORMATS,
    detect_default_device,
    detect_default_model,
    load_dotenv,
)
from transcriber.exceptions import InputValidationError, TranscriberError
from transcriber.logger import get_logger, setup_logging
from transcriber.pipeline.align import align_transcript
from transcriber.pipeline.audio import prepare_audio, validate_paths
from transcriber.pipeline.diarize import diarize_audio
from transcriber.pipeline.merge import group_consecutive_segments, merge_segments
from transcriber.pipeline.transcribe import transcribe_audio
from transcriber.pipeline.writer import render_txt, write_output


logger = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    default_device = detect_default_device()
    default_model = detect_default_model()
    parser = argparse.ArgumentParser(prog="transcriber")
    subparsers = parser.add_subparsers(dest="command", required=True)

    diarize_parser = subparsers.add_parser("diarize")
    diarize_parser.add_argument("--input", required=True, dest="input_path")
    diarize_parser.add_argument("--output", required=True, dest="output_path")
    diarize_parser.add_argument("--language", default=DEFAULT_LANGUAGE, choices=sorted(SUPPORTED_LANGUAGES))
    diarize_parser.add_argument("--model", default=default_model, choices=sorted(SUPPORTED_MODELS))
    diarize_parser.add_argument("--device", default=default_device, choices=sorted(SUPPORTED_DEVICES))
    diarize_parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    diarize_parser.add_argument("--compute-type", choices=sorted(SUPPORTED_COMPUTE_TYPES))
    diarize_parser.add_argument("--with-timestamps", action="store_true")
    diarize_parser.add_argument("--min-speakers", type=int)
    diarize_parser.add_argument("--max-speakers", type=int)
    diarize_parser.add_argument("--hf-token")
    diarize_parser.add_argument(
        "--output-format",
        default=DEFAULT_OUTPUT_FORMAT,
        choices=sorted(SUPPORTED_OUTPUT_FORMATS),
    )
    diarize_parser.set_defaults(handler=handle_diarize)
    return parser


def build_config(args: argparse.Namespace) -> AppConfig:
    if args.batch_size <= 0:
        raise InputValidationError("Erro: --batch-size deve ser maior que zero.")
    if args.min_speakers is not None and args.min_speakers <= 0:
        raise InputValidationError("Erro: --min-speakers deve ser maior que zero.")
    if args.max_speakers is not None and args.max_speakers <= 0:
        raise InputValidationError("Erro: --max-speakers deve ser maior que zero.")
    if (
        args.min_speakers is not None
        and args.max_speakers is not None
        and args.min_speakers > args.max_speakers
    ):
        raise InputValidationError("Erro: --min-speakers não pode ser maior que --max-speakers.")

    config = AppConfig(
        language=args.language,
        model=args.model,
        device=args.device,
        batch_size=args.batch_size,
        compute_type=args.compute_type,
        with_timestamps=args.with_timestamps,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        hf_token=args.hf_token or os.getenv("HF_TOKEN"),
        output_format=args.output_format,
    )
    return config


def handle_diarize(args: argparse.Namespace) -> int:
    config = build_config(args)
    input_path = Path(args.input_path).expanduser().resolve()
    output_path = Path(args.output_path).expanduser().resolve()

    logger.info("Validando arquivo de entrada...")
    validate_paths(input_path, output_path)

    with tempfile.TemporaryDirectory(prefix="transcriber-") as temp_dir:
        working_directory = Path(temp_dir)

        logger.info("Normalizando áudio...")
        prepared_audio = prepare_audio(input_path, working_directory)

        logger.info("Carregando modelo de transcrição: %s", config.model)
        logger.info("Transcrevendo áudio...")
        transcript_result = transcribe_audio(
            audio_path=prepared_audio,
            model=config.model,
            language=config.language,
            device=config.device,
            batch_size=config.batch_size,
            compute_type=config.resolved_compute_type(),
        )

        logger.info("Alinhando segmentos...")
        aligned_segments = align_transcript(
            audio_path=prepared_audio,
            transcript_result=transcript_result,
            device=config.device,
        )

        logger.info("Rodando diarização...")
        speaker_segments = diarize_audio(
            audio_path=prepared_audio,
            hf_token=config.hf_token,
            device=config.device,
            min_speakers=config.min_speakers,
            max_speakers=config.max_speakers,
        )

        logger.info("Fazendo merge entre transcrição e speakers...")
        attributed_segments = merge_segments(aligned_segments, speaker_segments)
        grouped_segments = group_consecutive_segments(attributed_segments)

        logger.info("Gravando saída em: %s", output_path)
        txt_content = render_txt(grouped_segments, with_timestamps=config.with_timestamps)
        write_output(output_path, txt_content)

    logger.info("Processo concluído com sucesso.")
    return 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    setup_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = args.handler

    try:
        return handler(args)
    except TranscriberError as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
