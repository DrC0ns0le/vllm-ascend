# Muse Glimmer 1.5 offline optimization handover

The goal is to reduce end-to-end time per emitted token on **four Ascend A2 910B3 devices** while retaining BF16 target accuracy, lossless greedy DFlash-2, multimodal inputs, prefix reuse and decode graph replay. Keep a single-request 1,048,576-token configuration viable. Actual hardware capacity and speed remain unverified.

Start with the four-rank BF16 reference at `9c8899bd00cbff2009c90988bba23304fda17882`. The Ascend base is `48574ef40c4dc254dc5d90bba7e53f903321c936` on `releases/v0.35.0rc`. Pair it with **vLLM v0.35.0** (`4cc0dd4cb95e7cbe783e2532778520cfda95b914`). The newer 950DT validation used different vLLM commits. A5 device-length FlashAttention, FP8, NVFP4 and 950DT timings are outside the A2 baseline.

For the **first experiment**, profile the 228 projection collectives and the dense candidate gather in one draft plus verification round. If the target dominates, test shorter verification before changing any reduction. If host time dominates, inspect graph replay and metadata construction first. Record end-to-end improvement with the same acceptance trace. The measurements below are CPU correctness evidence and calculated traffic budgets. No 910B latency has been measured.

## 1. Start without network access

The fork contains the [reference archive](reference.zip) and [replay helper](../../tools/muse_glimmer_replay.py). No Git LFS, model download or remote checkout is needed for the synthetic CPU checks. Run commands from the **repository root**. The first two commands need only Python 3.12 and its standard library. Use a fresh directory per checkout and experiment.

```bash
set -eu
python tools/muse_glimmer_replay.py verify
KIT="$(mktemp -d)/glimmer"
python tools/muse_glimmer_replay.py prepare "$KIT"
printf 'Replay directory %s\n' "$KIT"
```

`verify` checks the archive checksum and the six **recorded** four-rank runs. It does not run the candidate code. `prepare` extracts sources, copies the shared tokenizer locally and deliberately omits saved result files. Keep the archive immutable. A partial or missing candidate run must fail comparison. Inspect raw archived JSON with `python -m zipfile -l examples/muse_glimmer/reference.zip` and `unzip -p examples/muse_glimmer/reference.zip rebase/tp/bf_repo_exact-0.json`.

The tested CPU environment used Python 3.12, torch 2.14.0, torchvision 0.29.0, Transformers 5.19.0, tokenizers 0.23.3, numpy 2.5.5, Pillow 13.0.0, pytest 9.2.0, scipy 1.18.1, einops 0.8.2 and regex 2026.12.19. Use an isolated environment with these packages and their dependencies already installed or supplied in a local wheelhouse. The archive contains no wheels, trained weights, Ascend runtime or secrets. Keep the CPU environment separate from the CANN/torch_npu serving image. Use normal Python with assertions enabled.

| Extracted path under `$KIT` | Role |
| --- | --- |
| `baseline.patch` | Fork changes from the Ascend base to the reference commit. Use only against the exact clean base if history is shallow. Never apply over this branch. |
| `target/`, `assistant/` | Official model configs, target tokenizer, chat template, processor, weight index, assistant tensor header, guides and licenses. Target HF revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`, assistant `f8417c127ef82fd30337acd210ea2a89c9f9f65c`. |
| `executorch/examples/models/muse_glimmer/` | Meta reference at `3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574`. Read `model/model.py`, `model/dflash_model.py`, `model/dflash2.py`, `vision/precompute.py`, `vision/preprocess.h` and `BATCHING_SERVING.md`. |
| `pin/`, `hf519/`, `rebase/upstream_75696.py` | Release vLLM source, Transformers excerpts and merged 1.5 implementation at `db427dc2d09f1f655bbf4bd5ef5b84e1c4cdd6d9`. Use the latter for video semantics. The earlier proposal in `pr/` supplies the sampling control. |
| `sim/`, `rebase/tp/`, `resized/tp/` | CPU harness definitions, aligned frames and frames requiring resize. Some scripts extract methods by name and split source at literal strings. Preserve the fixtures and run the entry points below. |
| `sources.json`, `SHA256SUMS` | Provenance and per-member digests. The archive also includes upstream licenses. The helper materializes several duplicate data paths from the target assets. |

To isolate a change, use a clean baseline worktree if history is available. Run the same commands from each checkout with its own KIT directory. Compare baseline and candidate on the same machine. If a different CPU backend fails the frozen bitwise checks, record that mismatch before evaluating the candidate. Never regenerate the golden data from the optimized path.

## 2. Correctness gates

### Fast checks and layer comparisons

```bash
set -eu
(cd "$KIT" && python verify.py)
python "$KIT/rebase/front.py"
python "$KIT/rebase/resize.py"
python "$KIT/video_test.py"
python "$KIT/rebase/windows.py"
python "$KIT/rebase/graph.py"
python "$KIT/rebase/tp/check_positions.py"
python "$KIT/rebase/tp/check_unit.py"
python -m pytest -q --noconftest tests/ut/attention/test_diffusion_gemma_cpu.py "$KIT/rebase/test_cpu.py"
for model in target draft; do
  for attention in compact live; do
    python "$KIT/rebase/run.py" "$model" "$attention"
  done
done
```

- Check all 1,436 target parameter names and 81 assistant tensor shapes and dtypes. The source audit also checks 36 extracted vLLM methods. The simulator uses synthetic weights with hidden width 128, all 52 target, 50 vision and five draft layers, and vocabulary 202,048. The target has fewer query heads in the simulation. Device kernels, scheduler and production weight loading require separate coverage.
- The 1.5 video path must pass 3,992 sampling/timestamp cases, eight pooling checks and four resize comparisons. Baseline mixed input produces 96 image and 72 video placeholders. The nominal 513, 2,048, 4,096 and 8,192 token budgets expand to 513, 2,041, 4,081 and 8,185. Inspect `front.py` if changing the processor. It uses vLLM interface stubs and the real HF processor.
- `windows.py` compares 221 target and 208 assistant rows against Meta ring masks through position 1,048,575. `graph.py` checks eight mocked FIA workspace/task variants. The RoPE sweep covers every position. These checks do not allocate or decode a million-token request.
- Read `rebase/{target,draft}-compact.csv` in step and layer order. Filter to `ref=meta`. Expect zero error for **416/416 target** and **20/20 assistant** layer rows and all eight target logit vectors, four final assistant states and 60 proposals. The live SDPA control previously matched 7/8 target choices and 54/60 proposals. The [compact CPU helper](../../tools/muse_glimmer_cpu_attention.py) preserves CPU tile boundaries for pre-wrap history. Never add the CPU tile gaps or full-context padding to FIA.

### Four-rank end-to-end simulation

Allow loopback traffic between four local Gloo workers. Use the command below on Linux. On macOS use `lo0` in place of `lo`. The command-scoped variable selects PyTorch's existing loopback interface.

```bash
set -eu
for fixture in rebase resized; do
  for mode in bf_repo_exact bf_repo_exact_limited bf_repo_exact_boundary; do
    GLOO_SOCKET_IFNAME=lo python "$KIT/$fixture/tp/launch.py" "$mode" run
    python tools/muse_glimmer_replay.py compare "$KIT" --case "$fixture" --mode "$mode"
  done
done
python "$KIT/rebase/verify.py"
python "$KIT/resized/tp/verify_runs.py"
python tools/muse_glimmer_replay.py compare "$KIT"
```

For a short iteration use `resized` and `bf_repo_exact_limited` first. The full verifier expects all modes and both compact and live layer traces. If a launch exits nonzero, read all four `$KIT/$fixture/tp/$mode-*.log` files. A rank failing before its first collective can leave peers waiting. Never reuse a partially completed output directory.

| Fixture and control | Greedy output tokens | Proposals checked | Accepted |
| --- | ---: | ---: | ---: |
| Aligned 112×168, unrestricted | 64 | 840 | 0 |
| Aligned, four-ID constraint | 64 | 690 | 10 |
| Aligned, full block recovery | 160 | 480 | 120 injected |
| Resized 129×203, unrestricted | 64 | 840 | 0 |
| Resized, four-ID constraint | 64 | 660 | 12 |
| Resized, full block recovery | 160 | 480 | 120 injected |

Each run covers cold and warm text, image, video and mixed prompts. Prompt lengths are 7, 24, 36 and 53 with warm hits of 4, 20, 32 and 52. The two matrices reuse the text and image fixtures. Counts are per logical request, without multiplying by four ranks. All 576 output tokens and 3,990 proposals matched in the recorded runs. The boundary run measures real proposals before replacing the first 15 with reference tokens to test advancement. The restricted runs check natural partial acceptance on a four-ID vocabulary. None estimates production acceptance.

**Strict comparison** checks the frozen reference, plain greedy output, speculative output, every verification step, hits, computed tokens, metrics and final target KV error. It permits different collective counts. Required error fields are `logit_err`, `prefill_tap_err`, `decode_tap_err`, `prefill_kv_err`, `decode_kv_err`, `draft_state_err`, `context_kv_err`, `query_kv_err` and `plain_target_kv_max`. All are zero. The TP script computes the Meta target from shared input embeddings and checks the vision projection separately against a Transformers tower with 1.5 pooling. Prefix reuse is a snapshot keyed by prompt and media. Real block allocation, eviction, speculative scheduling, graph capture and sampling remain outside the simulator.

For an intentionally shorter verifier, keep the frozen 15-proposal control intact. Add a separate harness case with the same anchor, taps and positions. Compare the proposed prefix against the corresponding full-block prefix on identical history. Compare emitted tokens and committed cache against target-only at every correction. A changed number of rounds will fail the strict trace comparison by design. Report that separately. Do not loosen the reference checks.

## 3. Production code and invariants

| Path | What the next change must preserve |
| --- | --- |
| [Registry](../../vllm_ascend/models/__init__.py) and [adapter](../../vllm_ascend/patch/patch_muse_glimmer.py) | Register `MuseGlimmerForConditionalGeneration` lazily. Reuse vLLM's decoder and loader. Apply output multiplier and tanh cap in FP32 after the head. |
| [Video](../../vllm_ascend/patch/muse_glimmer_video.py) and [vision](../../vllm_ascend/patch/muse_glimmer_vision.py) | Keep rectangular ij position interpolation, metadata and source timestamps. Sample once in float64, replicate an odd final frame, use CPU RGB Lanczos and four-patch stride in both spatial dimensions. Pool 2×2 in FP32, cast back, then merge 2×2 channels. Preserve input order. Bound chunks to whole temporal groups. |
| [RoPE](../../vllm_ascend/patch/muse_glimmer_rope.py) and [context writer](../../vllm_ascend/patch/worker/patch_qwen3_dflash.py) | Target Q/K go from half-split checkpoint order to adjacent pairs **before** scaleless RMSNorm, including NoPE. Keep K interleaved through attention and cache. The assistant retains half-split order. Compute angles, rotations and inverse frequencies in FP32. Cast once to BF16. Never rotate NoPE or decoder-transform vision. |
| [Projections](../../vllm_ascend/patch/muse_glimmer_tp.py) | The launcher opts into `enable_full_k_projections=true`. Full K here means the entire contraction dimension, independent of attention keys. Gather columns of input, multiply complete rows of the weight, gather output channels in rank order. Keep biases, checkpoint slices and BF16 rounding. Plugin default is off. |
| [Attention](../../vllm_ascend/attention/attention_v1.py) | 52 target layers in 13 groups of three local and one global. Local keys satisfy 0 ≤ query − key < 2048. FIA mode 4 uses 2047 preceding and zero following. Global attention remains causal. Each verification query receives its ordinary decode prefix and matching block-table row. Do not copy KV or mutate original slot mapping. |
| [DFlash-2](../../vllm_ascend/models/qwen3_dflash2.py) | Concatenate zero-based target layer outputs 1, 13, 25, 37 and 49 in order. Meta names the corresponding boundaries 2, 14, 26, 38, 50. Normalize and project context once. Draft queries see valid keys within absolute distance 2048 exclusive, including later block positions. Keep five layers, two-tap grouped convolutions, group size 16, selector rank 256 and TopK 16. |
| [Draft metadata](../../vllm_ascend/worker/v2/spec_decode/dflash/speculator.py) and [graph manager](../../vllm_ascend/worker/v2/spec_decode/dflash/aclgraph.py) | Capture and replay with matching masks and workspace arguments. Update KV lengths, cumulative query lengths and table rows for real and padded requests. Keep persistent buffer addresses and identical collective ordering on all ranks. Check both target and drafter replay logs. |

Production head geometry differs from the small fixtures. Hidden size is 6,656, MLP intermediate width 19,968 and head dimension 128. Target 32 Q and two KV heads give eight Q and one KV per rank, with KV replicated across rank pairs. Assistant 32 Q and eight KV give eight Q and two KV per rank. Do not infer KV partitioning by dividing two by four.

### Where to look when a check fails

1. **Prefill already differs.** Freeze prompt IDs, media hashes, grids, timestamps and position IDs. Compare media embeddings before layer zero. Check TP rank ordering and the first differing layer's normalized Q/K before comparing final tokens.
2. **First difference at 2,049 tokens.** Check zero-based position 2,048 excludes key zero. Compare FIA workspace, eager arguments, graph task parameters and block-table offsets. Test both sliding and global layers, one-token and 16-token queries.
3. **Only warm requests fail.** Check cache ownership, media identity, offsets and draft context KV reconstruction. Identical placeholder IDs with changed pixels must miss. Test interleaved owners and eviction. Flush persisted KV on layout or precision changes, then recapture graphs.
4. **Target agrees but proposals diverge.** Compare taps, context and query K/V, grouped convolution boundaries and selector predecessor indices. Tokens 82826 and 4150 previously tied at 0.974395751953125 in a mixed request. A different first edge changed the next proposal. A sorted set of candidate IDs alone is insufficient.
5. **Speculative output differs.** Stop at the first mismatching token on identical history. For an anchor plus 15 proposals, accept the longest matching prefix of length a. Commit only the anchor and a accepted inputs, discard the suffix, and use the target prediction at row a as the next anchor. Check a from 0 through 15, bonus token, EOS, request boundaries and remaining context. Refresh the draft only from committed target taps. The supplied CPU controls cover selected offsets. Add exhaustive offset coverage for changes to commit logic.
6. **Only graphs differ.** Check batches 1, 2, 3 and 4, especially three padded to four. Look for a capture-time single-token assumption applied to multi-token replay. Log actual task shapes and both replay markers. A successful server startup is insufficient.

The harness loads selected source methods and uses Python stubs, including a simulated vocabulary exchange. It forces the dense selector profile and emulates the speculative loop. A change to model construction, the scheduler, a new kernel or dispatch may bypass it. Demonstrate that the candidate path ran with an invocation counter or trace before interpreting a pass. Keep such instrumentation outside the timed loop.

## 4. TP=4 bottlenecks and recommended experiments

See the [performance calculations and historical controls](../muse_glimmer_performance.md). These are hypotheses to profile on A2. The estimates assume a ring and exclude embedding, head and unrelated traffic. Each rank sends 0.75 × rows × width × 2 bytes per BF16 all-gather and twice that per all-reduce. Count received bytes separately.

| Component | Estimated cost per request per rank | Experiment and rejection criterion |
| --- | --- | --- |
| Target attention output and MLP down | 208 gathers, 2.78 MiB at one row or 44.48 MiB at 16 rows | Trace HCCL launch gaps and exposed time. Pipeline complete row tiles for larger prefills. Avoid splitting one dot product across BF16 reductions. Reject if output bits or graph collectives diverge. |
| Five draft layers | 20 gathers, 4.28 MiB for 16 positions | Separate context projection/cache write from the proposal pass. Reuse normalized context and eliminate repeated layout conversions. Keep full K as the control. The historical row-TP draft lost 20/840 proposals. |
| Dense candidate selection | 15 × 202,048 BF16 scores occupy 5.78 MiB after gather and 11.56 MiB in FP32. Ring send estimate 4.34 MiB. | Profile projection, gather, scale, cap, TopK and edge scoring separately. Test packed shard candidates only with dense-order equivalence, including exact ties at the cutoff. A device flag that selects after an unconditional gather saves no traffic. Avoid host-dependent branches inside graphs. |
| Long prefill | 22.24 GiB projected ring sends for 8,192 rows. The gathered MLP input alone uses 312 MiB. | Sweep chunk sizes 1,024, 2,048, 4,096 and 8,192. Reuse workspaces with explicit stream dependencies. Compare TTFT, peak memory and concurrent decode stalls. Standard token-axis gather-matmul cannot directly replace a feature-axis gather. |
| Hybrid KV | One full-length request has a minimum live target payload of 6.5 GiB global plus 39 MiB local. Draft local payload is about 10 MiB. All 52 target layers retained at full length would use 26 GiB. | Inspect the actual allocation by layer group, page rounding, prefix pinning, lookahead and eviction. Verify that capacity survives graph pools and simultaneous requests. Advertised context is not a memory reservation. |
| Per-step metadata and RoPE | Host length reads, Python loops, expanded tables, FP32 trig and repeated pair reordering | Trace synchronization and table construction. Consider preallocated scratch, reusable per-position trig and interleaved checkpoint rows at load. Keep separate tables when positions differ. Check context keys and regular queries independently. |
| Vision | Host decode and Lanczos resize, interpolation, 50 blocks, repeated chunk launches | Time CPU and tower separately. Reuse geometry by grid shape. Preserve RGB values, temporal positions, spatial merge order, media identity and peak memory. |

**Experiment order**

1. Establish eager target, graph target and graph DFlash baselines. Per-request speculative cost is the whole round divided by 1 + a emitted tokens away from EOS. In aggregate use total elapsed time divided by total emitted tokens. Under a simple serial model speculation wins if round time is below ordinary decode time multiplied by mean tokens emitted per round. Low acceptance can lose even when the drafter is fast.
2. If verification dominates, keep the assistant conditioned on all 16 positions and test projecting and verifying prefixes of 3, 7 and 15 proposals. Adapt metadata, sampler, correction indexing and graph buckets together. Check context tails with fewer than 16 legal positions. Preserve ordinary target fallback. Changing only the CLI width does not implement this.
3. If launch overhead dominates, prioritize graph replay and safe reuse of per-step buffers before adding kernels. Move per-token host reads out of hot loops. Preserve the dynamic FIA bindings and stable addresses. Measure synchronization with the profiler.
4. If HCCL dominates, overlap completed output tiles with independent work, then evaluate a tie-safe selector. Keep a separate branch for changes that trade proposal accuracy for speed. Replicating projection weights costs about 11.64 GiB extra target and 1.12 GiB extra draft per rank and quadruples local projection work. It is a poor first choice for long context.
5. For shared-prefix workloads investigate partitioned attention on global layers first. Combine partial states with log-sum-exp and handle empty partitions. Recheck numerical drift, per-query visibility and cache isolation. Quantized KV and different sampling policies require independent accuracy studies.

## 5. A2 hardware runbook

Use real BF16 checkpoints staged in the local Hugging Face cache under the model IDs used by the [launcher](../serve_muse_glimmer.sh). If only directory paths exist, use a private launcher copy and update **both** target and assistant paths. Preserve the served model ID expected by the benchmark. Use an offline serving environment with four visible 910B3 devices and vLLM 0.35. Record driver, firmware, CANN, torch, torch_npu, Transformers, SHAs, model revisions, topology, per-rank free HBM, block size and KV capacity. Run one server at a time. Start small.

```bash
npu-smi info
python -m pip show vllm vllm-ascend torch torch-npu transformers
git rev-parse HEAD
bash examples/serve_muse_glimmer.sh eager 8192 4
# Stop the previous server before each successive launch.
bash examples/serve_muse_glimmer.sh decode 8192 4
bash examples/serve_muse_glimmer.sh dflash 8192 4
```

The target graph captures token counts 1, 2 and 4. DFlash uses 16, 32 and 64. Check actual replay on both modules, including padded batches. The existing [TP4 regression](../../tests/e2e/pull_request/four_card/test_muse_glimmer.py) is routed to A3 in CI. Run it explicitly on dedicated A2 hardware with the local checkpoint cache. It starts its own servers. The [full-context check](../../tests/e2e/nightly/single_node/model_runner_v2/test_muse_glimmer_context.py) parametrizes TP2 and TP4. Select TP4 and verify available KV capacity first.

```bash
python -m pytest -sv tests/e2e/pull_request/four_card/test_muse_glimmer.py
python -m pytest -sv 'tests/e2e/nightly/single_node/model_runner_v2/test_muse_glimmer_context.py::test_full_context_dflash_prefix_reuse[4]'
# In a second shell while one selected server is running, use a fresh result directory.
bash tests/e2e/nightly/scripts/muse_glimmer_benchmark.sh results/baseline-dflash-01
```

The benchmark sweeps 1,024, 2,047, 2,048, 2,049 and 4,096 prompt tokens at concurrency 1 and 4, with 32 requests and 128 output tokens. Extend it separately to long contexts, real media, forced prefix misses and warm hits, and batch three. Run the same requests with eager, graph and speculative execution. Test 8K, 32K, 128K and progressively larger lengths before 1M. Reserve room for generation. Run warmups before at least three measured repeats. Separate cold startup and graph capture from steady-state timing. Capture a profiler trace in a separate run.

**Return evidence per experiment.** Include the diff, exact command and revisions, device inventory, shape, prefix-hit ratio, accepted-length histogram, draft and verification times, HCCL calls and exposed time, replay counts, peak HBM per rank, TTFT, TPOT, p50/p95 latency, emitted tokens/s and failed requests. Compare equal output lengths. Include the first changed token, layer, rank, position and KV field for any mismatch. Report CPU-only, mocked and hardware evidence separately. Keep the reference revision and result directories available for rollback. Follow the repository's sign-off and formatting instructions before publishing.
