from pathlib import Path

from transcriber.domain.models import AttributedSegment
from transcriber.pipeline.writer import render_txt, write_output


def test_render_txt_without_timestamps():
    content = render_txt(
        [AttributedSegment(start=0.0, end=3.0, speaker="SPEAKER_00", text="Texto do bloco 1.")],
        with_timestamps=False,
    )

    assert content == "[SPEAKER_00]\nTexto do bloco 1.\n"


def test_render_txt_with_timestamps():
    content = render_txt(
        [AttributedSegment(start=1.0, end=7.0, speaker="SPEAKER_00", text="Texto do bloco 1.")],
        with_timestamps=True,
    )

    assert content == "[00:00:01 - 00:00:07] [SPEAKER_00]\nTexto do bloco 1.\n"


def test_write_output_uses_utf8_and_trailing_newline(tmp_path: Path):
    output_path = tmp_path / "out.txt"
    write_output(output_path, "[SPEAKER_00]\nOlá.\n")

    assert output_path.read_text(encoding="utf-8").endswith("\n")
