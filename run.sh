#!/usr/bin/env bash
# One command, no human in the loop: questions file -> predictions.zip
# This is what the organisers run in the verification phase.
#
#   bash run.sh configs/final.yaml data/test.jsonl
#
set -euo pipefail
CONFIG="${1:?usage: bash run.sh <config.yaml> <questions.jsonl>}"
INPUT="${2:?usage: bash run.sh <config.yaml> <questions.jsonl>}"
cd "$(dirname "$0")"

python predict.py --config "$CONFIG" --input "$INPUT" --zip
