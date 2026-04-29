from transcriber.cli import main


def test_cli_returns_error_for_missing_input(capsys):
    exit_code = main(["diarize", "--input", "missing.m4a", "--output", "out.txt"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Erro: arquivo de entrada não encontrado:" in captured.err
