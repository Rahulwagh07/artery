#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
model_dir="${1:-$script_dir/../models/gpt2}"
base_url="${GPT2_BASE_URL:-https://huggingface.co/openai-community/gpt2/resolve/main}"

mkdir -p "$model_dir"
for file in config.json model.safetensors vocab.json merges.txt tokenizer_config.json; do
    echo "Downloading $file"
    curl -fsSL --retry 3 -o "$model_dir/$file" "$base_url/$file"
done

echo "GPT-2 files saved to $model_dir"
