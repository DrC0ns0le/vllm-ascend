#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Unverified BF16 TP4/TP2 profile for the vLLM 0.35 release branch.
# TP4 communication, memory and accuracy tradeoffs: examples/muse_glimmer_performance.md
# Usage: bash examples/serve_muse_glimmer.sh [dflash|decode|eager] [context_length] [tp_size]
set -euo pipefail
model=meta-models/Muse-Glimmer-1.5-30B
mode=${1:-dflash}
context=${2:-1048576}
tp=${3:-4}
if [[ "$tp" != 2 && "$tp" != 4 ]]; then
    echo "Expected tensor parallel size 2 or 4" >&2
    exit 2
fi
if [[ ! "$context" =~ ^[1-9][0-9]*$ ]] || (( context > 1048576 )); then
    echo "Expected a context length between 1 and 1048576" >&2
    exit 2
fi
args=(
    --port 8000 --tensor-parallel-size "$tp" --dtype bfloat16
    --additional-config '{"enable_full_k_projections":true}'
    --max-model-len "$context" --max-num-seqs 4 --max-num-batched-tokens 8192
    --enable-chunked-prefill --enable-prefix-caching --enable-prompt-tokens-details
    --reasoning-parser muse_glimmer --enable-auto-tool-choice --tool-call-parser muse_glimmer
    --media-io-kwargs '{"video":{"num_frames":600}}'
)
case "$mode" in
    dflash)
        # 15 proposals plus one target token for each of 1, 2 and 4 requests.
        args+=(
            --speculative-config '{"method":"dflash","model":"meta-models/Muse-Glimmer-1.5-30B-assistant","num_speculative_tokens":15,"draft_tensor_parallel_size":'"$tp"',"enforce_eager":false}'
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[16,32,64]}'
        )
        ;;
    decode)
        args+=(--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4]}')
        ;;
    eager) args+=(--enforce-eager) ;;
    *) echo "Expected dflash, decode or eager" >&2; exit 2 ;;
esac
exec vllm serve "$model" "${args[@]}"
