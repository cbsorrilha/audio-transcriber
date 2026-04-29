from __future__ import annotations

from pathlib import Path

from transcriber.domain.models import AttributedSegment
from transcriber.utils.timefmt import format_timestamp


def render_txt(segments: list[AttributedSegment], with_timestamps: bool = False) -> str:
    blocks: list[str] = []
    for segment in segments:
        if with_timestamps:
            header = (
                f"[{format_timestamp(segment.start)} - {format_timestamp(segment.end)}] "
                f"[{segment.speaker}]"
            )
        else:
            header = f"[{segment.speaker}]"
        blocks.append(f"{header}\n{segment.text.strip()}")
    return "\n\n".join(blocks).rstrip() + "\n"


def write_output(output_path: Path, content: str) -> None:
    output_path.write_text(content, encoding="utf-8")
