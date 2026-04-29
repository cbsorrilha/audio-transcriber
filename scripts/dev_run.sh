#!/usr/bin/env bash
set -euo pipefail

PYTHONPATH=src python3 -m transcriber.cli diarize "$@"
