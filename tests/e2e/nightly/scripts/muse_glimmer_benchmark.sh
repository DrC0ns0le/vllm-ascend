#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Benchmark an already-running server. Pass a fresh result directory per mode.
set -euo pipefail

output_dir=${1:?Usage: muse_glimmer_benchmark.sh OUTPUT_DIR [BASE_URL]}
base_url=${2:-http://127.0.0.1:8000}
model=meta-models/Muse-Glimmer-1.5-30B
mkdir -p "$output_dir"

for length in 1024 2047 2048 2049 4096; do
    for concurrency in 1 4; do
        vllm bench serve --base-url "$base_url" --model "$model" \
            --dataset-name random --random-input-len "$length" --random-output-len 128 \
            --num-prompts 32 --max-concurrency "$concurrency" --ignore-eos --seed 42 \
            --save-result --result-dir "$output_dir" --result-filename "input-${length}-c${concurrency}.json"
    done
done
