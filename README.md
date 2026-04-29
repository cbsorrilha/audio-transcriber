# transcriber

CLI local para transcricao com diarizacao de interlocutores.

## Requisitos

- Python 3.11+
- `ffmpeg` no PATH
- `HF_TOKEN` configurado para diarizacao

## Setup

Copiar e colar:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e ".[dev]"
```

## Configuracao

Antes de usar diarizacao, aprove o acesso aos modelos gated da pyannote no
Hugging Face. Abra os links abaixo com a mesma conta usada para criar o
`HF_TOKEN` e aceite os termos:

- https://huggingface.co/pyannote/speaker-diarization-3.1
- https://huggingface.co/pyannote/segmentation-3.0

Copiar e colar:

```bash
cp .env.example .env
export HF_TOKEN="hf_xxx"
```

Opcional:

```bash
export TRANSCRIBER_DEFAULT_MODEL="medium"
export TRANSCRIBER_DEFAULT_DEVICE="cpu"
```

## Executar

Sem timestamps:

```bash
PYTHONPATH=src python3 -m transcriber.cli diarize \
  --input "/caminho/para/audio.m4a" \
  --output "/caminho/para/transcricao.txt"
```

Com timestamps:

```bash
PYTHONPATH=src python3 -m transcriber.cli diarize \
  --input "/caminho/para/audio.m4a" \
  --output "/caminho/para/transcricao.txt" \
  --with-timestamps
```

Se instalar entrypoint:

```bash
transcriber diarize --input "/caminho/para/audio.m4a" --output "/caminho/para/transcricao.txt"
```

## Testes

Copiar e colar:

```bash
python3 -m pytest
```

## Saida esperada

Sem timestamps:

```txt
[SPEAKER_00]
Bom, eu comecaria resolvendo isso com um hashmap.

[SPEAKER_01]
Ok. Qual seria a complexidade dessa abordagem?
```

Com timestamps:

```txt
[00:00:01 - 00:00:07] [SPEAKER_00]
Bom, eu comecaria resolvendo isso com um hashmap.
```

## Notas

- primeira execucao pode baixar modelos
- transcricao exige `whisperx` e `torch`
- diarizacao exige `pyannote.audio`, `torch`, `HF_TOKEN` e aprovacao dos modelos gated da pyannote no Hugging Face
- se `ffmpeg` nao estiver disponivel, execucao falha antes da transcricao
