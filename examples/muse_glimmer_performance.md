# Muse Glimmer 1.5 BF16 performance notes for TP=4

Start with the [offline A2 910B3 optimization handover](muse_glimmer/README.md) for the pinned sources, four-rank replay commands, correctness checks and experiment plan.

The [launcher](serve_muse_glimmer.sh) enables `enable_full_k_projections` for the target, vision encoder and DFlash-2 assistant. Use this as the accuracy baseline. The plugin default is off. Removing the flag changes all three paths together. The draft-only and replicated alternatives below are CPU experiments with no serving switch.

**Ascend performance and real-weight accuracy remain unverified.** The communication estimates use checkpoint dimensions. The timing experiment uses synthetic projections at those dimensions. Completion comparisons use smaller random models.

## Decode and prefill costs

A row-parallel projection rounds partial dot products to BF16 before reducing them. Full-K gathers input channels, computes complete dot products for a quarter of the output channels per rank, then gathers the outputs. This preserves the weight partition size and the KV cache layout.

| Work per request | Row TP sent per rank | Full-K sent per rank | Row TP calls | Full-K calls |
| --- | ---: | ---: | ---: | ---: |
| Target decode, 1 token | 1.98 MiB | 2.78 MiB | 104 | 208 |
| Target verification, 16 tokens | 31.69 MiB | 44.48 MiB | 104 | 208 |
| DFlash-2 draft, 16 tokens | 3.05 MiB | 4.28 MiB | 10 | 20 |
| Target prefill, 8,192 tokens | 15.84 GiB | 22.24 GiB | 104 | 208 |

Only attention output and MLP down projections are counted. For a BF16 tensor with M rows and D channels, a four-rank ring sends 0.75 × 2 × M × D bytes per rank for all-gather and twice that for all-reduce. Receive volume equals send volume. Each layer replaces two 6,656-channel all-reduces with four gathers of widths 4,096, 6,656, 19,968 and 6,656. The target has 52 layers and the drafter has five.

This gives **40.4% more estimated projection traffic** and 114 to 228 collective calls per draft and verification round. Actual HCCL algorithms, padding and topology can change the cost. Graph replay still executes the collectives. Compare latency per emitted token across acceptance rates.

The gathered MLP input alone occupies 39 KiB per token per rank, or 624 KiB at 16 rows, 2.44 MiB at 64 rows and 312 MiB at 8,192 rows. Measure peak allocation with the KV cache, gather buffers, graph pools and expanded verification block tables present. Temporary tensors can be reused across layers.

## CPU observations

Four single-threaded Gloo workers timed one pair of synthetic BF16 projections at the widths above. Each entry is the median of 33 slowest-rank timings across three launches after four warmups per shape per launch. These timings exclude the rest of the model and cannot predict NPU throughput.

| Projection layout | 1 row | 16 rows |
| --- | ---: | ---: |
| Row TP | 8.58 ms | 47.53 ms |
| Full-K | 8.63 ms | 47.50 ms |
| Replicated projection weights | 14.28 ms | 163.10 ms |

Before the FP32 RoPE change, the separate correctness simulation used seeded reduced-width weights with all 52 target, 50 vision and five draft layers. Four prompts covered text, image, video and mixed media, each with cold and warm prefix caches and eight greedy output tokens. The Transformers comparison used 1.5 video pooling and supplemented the assistant backbone with grouped convolutions and a selector.

- Full-K matched 64/64 target tokens and 840/840 draft proposals. Row TP across all branches matched 8/64 target tokens. In a separate identical-input decode check, FP32 partial products still differed from dense BF16 in 30 of 372,736 output elements.
- Keeping Full-K on the target and vision encoder while using row TP in the drafter matched 64/64 target tokens and 820/840 proposals. Draft hidden states and query KV differed by up to 0.046875. The unrestricted run accepted zero proposals. A four-ID constrained run accepted eight and matched 64/64 target tokens. Neither run establishes a production acceptance rate.
- Replicating target and draft projection weights preserved all 840 proposals with one gather per projection. It adds 11.64 GiB for the target and 1.12 GiB for the assistant per rank, and quadruples local projection arithmetic. This competes with long-context KV capacity.

## FP32 decoder RoPE

Glimmer now computes phase, sine, cosine, products and sums in FP32 and casts each rotated query or key back once before attention or caching. This applies to all 39 rotary target layers and five DFlash-2 layers, including the fused context key write. It preserves the checkpoint's half-split layout, 13 NoPE layers and the separate vision path. No new serving switch is needed. Greedy tokens can change relative to the earlier BF16 rotation. Compare speculation on and off using the same RoPE policy and rebuild persisted prefix caches after upgrading.

The decoder uses one shared 64-element FP32 inverse-frequency vector per model. It computes the tables for active positions instead of allocating an additional 512 MiB FP32 table per million-token decoder. The upstream cache remains available for vLLM metadata. KV dtype, TP sharding and collective counts are unchanged. Profile repeated trigonometry and FP32 temporaries on Ascend. Reuse per-step phase tables only when the positions match, including repeated draft context positions and graph padding.

### Earlier four-process simulation with FP32 RoPE

Four Gloo ranks used full-K BF16 projections and seeded reduced-width weights. Each run included text, image, video and mixed prompts, first cold and then with 4, 20, 32 and 52 prefix tokens reused respectively. The independent Transformers path used FP32 rotation with the original Transformers rotation functions, 1.5 video pooling and the supplemented assistant. Stock Transformers rounds RoPE earlier.

| Run | Greedy IDs equal with speculation on and off | Proposals matching reference | Accepted |
| --- | --- | --- | --- |
| Full vocabulary | 64/64 | 840/840 | 0 |
| Four allowed IDs | 64/64 | 720/720 | 8 |
| Forced first block followed by normal proposals | 160/160 | 480/480 before injection | 120 forced |

All ranks matched the precision-aligned reference on recorded logits, target taps, draft hidden states and live target and draft K/V. Each forced case replaced the first 15 proposals with reference continuations to exercise full acceptance, the bonus token and subsequent rejection. The counts are correctness checks on synthetic weights and provide no production acceptance estimate. A separate CPU sweep matched both ExecuTorch rotation functions at every position from 0 through 1,048,575. This sweep processes independent rows in chunks and does not run million-token attention. CPU full-graph tracing of RoPE cannot certify ACL graph replay.

## ExecuTorch parity with compact CPU attention

The target now converts half-split checkpoint Q/K channels to adjacent pairs before the per-head RMS reduction, including NoPE layers. Rotary layers rotate those pairs in FP32. Keys keep that order through attention and the cache. Values and the assistant retain their original layouts. Discard existing target prefix caches after upgrading. The target casts raw head outputs to FP32 before multiplying and applying the tanh soft cap.

With `enable_full_k_projections=true`, Glimmer DFlash-2 gathers the vocabulary scores in shard order and calls TopK once per row in FP32. Two-stage TopK changed the order of tokens 82826 and 4150 in a mixed-media test. Both selector scores were 0.974395751953125. Taking the other token changed the next predecessor and proposal. Selection still depends on the device's handling of ties. With the flag off, sharded shortlists remain in use.

At TP=4, 15 BF16 rows of 202,048 scores occupy 5.78 MiB per request after the gather and 11.56 MiB in FP32, excluding allocator and projection temporaries. A ring sends about 4.34 MiB per rank per request for this gather, replacing the much smaller exchange of 16 score/ID pairs per shard. This adds no context-length-dependent storage. Profile this cost before increasing graph batch sizes. Optimizations must check exact ties, including ties at the shortlist boundary. Loading interleaved projection rows directly could eliminate the target's runtime reordering if loading, adapters and quantization all preserve the mapping.

### CPU reference and limits

[Compact CPU SDPA](../tools/muse_glimmer_cpu_attention.py) emulates the reduction order of the [pinned ExecuTorch assistant](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/examples/models/muse-glimmer/model/dflash_model.py). In this PyTorch 2.14 CPU setup, masked padding changes rounding inside FlashAttention. For target attention, rounding live length up to a multiple of 16 costs at most 15 masked rows. For the draft, the ring has 4,095 slots and the anchor is at offset 511 within a 512-key tile. Round the live prefix to a tile boundary and retain that offset before inserting the draft block. This adds at most 1,022 masked rows even as the context limit grows. The method assumes chronological, pre-wrap history. Neither path constructs a full-context attention tensor.

This helper is for the CPU simulator. Ascend uses its existing fused attention with live lengths and no extra padding. CPU tile sizes and reduction order do not establish numerical parity for NPU kernels. Check actual device logits, selector ties, graph replay and cache wraparound separately.

On the seeded, reduced-width fixtures the unchanged eager ExecuTorch decoders matched all recorded fields in 416 target and 20 assistant layer comparisons using compact CPU attention. All eight target logit vectors, all four final draft hidden tensors and 60/60 proposals matched bitwise. A control using plain live-length CPU SDPA matched only 7/8 target IDs and 54/60 proposals. Restoring the model arithmetic alone is insufficient to guarantee bitwise equality across attention backends.

Four CPU Gloo ranks simulated TP=4 with full K projections, compact attention and shared input embeddings for the target comparison. Each run covered text, image, video and image plus video with cold and warm caches. Warm hits reused 4, 20, 32 and 52 tokens respectively. All ranks agreed with greedy target-only decoding and ExecuTorch. The maximum recorded errors for logits, target hidden-state taps, draft states and target and draft KV were zero.

| Simulation | Matching output tokens | Matching proposals | Accepted |
| --- | --- | --- | --- |
| Unrestricted | 64/64 | 840/840 | 0 |
| Four-token vocabulary constraint | 64/64 | 690/690 | 10 |
| Full acceptance followed by normal decoding | 160/160 | 480/480 | 120 injected |

The last case compared real proposals before substituting 15 reference tokens at the first step of each request. This exercises cache advancement and subsequent rejection. The acceptance counts from these synthetic weights and controls do not predict acceptance rates with trained weights.

## A2 910B3 release-branch audit

The fork targets vLLM v0.35.0 with Ascend release branch commit `48574ef40`. The [merged Ascend regression](https://github.com/vllm-project/vllm-ascend/pull/27237) exercises 950DT eager execution with prefix caching disabled. It adds no runtime code. Its verified [vLLM snapshot](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/vllm/model_executor/models/muse_glimmer.py) differs from v0.35 in five of 47 existing Glimmer class methods, all in input processing or profiling. The [merged vLLM 1.5 implementation](https://github.com/vllm-project/vllm/pull/75696) is a separate reference for video and vision changes. The release branch retains the BF16 adapters and uses the standard A2 GQA backend. No 950DT graph timings, A5-specific kernels or quantized deployment settings carry over.

| Area | Audited behavior | Remaining device checks |
| --- | --- | --- |
| Registration and loading | The BF16 target architecture resolves to the lazy Glimmer adapter. The published target index matches all 1,436 Transformers parameter names. All 81 assistant header entries match the expected BF16 shapes. | Run both real weight loaders and verify TP shards, shared head and embedding storage. |
| Media and profiling | Account for loader frame counts, encoder caps, timestamp text, separators and pooled stride. The 513, 2,048, 4,096 and 8,192 budgets expanded to 513, 2,041, 4,081 and 8,185 tokens. Mixed input had 96 image and 72 video placeholders. | Validate video decoding, chat template, reasoning, tool parsing and chronological color order on the serving path. |
| Decoder and assistant | Compare embeddings, adjacent target Q/K pairs, FP32 rotations, attention, gate, residual, MLP and logits. Assistant taps after zero-based layers 1, 13, 25, 37 and 49 correspond to Meta boundaries 2, 14, 26, 38 and 50. Check context K/V, query K/V, hidden states and selector paths separately. | Measure real CANN reductions and ties with full-K enabled. Retain identical TP, model and sampling settings across control runs. |
| Cache and graphs | Verification expands TND metadata to one live prefix per query. Warm CPU runs restore snapshots keyed by tokens and media. Paged and non-paged workspace and task arguments were tested for FIA v1 and v2 with and without a window. | Validate actual block reuse and eviction, rejection handling, graph padding, HCCL and replay on target and assistant. A CPU snapshot does not exercise vLLM's scheduler. |

### Sliding-window boundary

This branch backports [Ascend PR 27245](https://github.com/vllm-project/vllm-ascend/pull/27245) at `f6949b403`. For every causal FIA sliding layer the number of preceding keys is W minus one. A 2,048-token target window first drops position zero at position 2,048. The bidirectional assistant keeps 2,047 positions on either side, subject to the live keys. Global layers retain their existing mask. Discard caches from the old revision and recapture graphs.

The CPU replay reads the production mask helper. An independent check compared 221 target rows and 208 draft rows to ExecuTorch masks, including wrapped slots, 13 verification blocks and the final legal position. RoPE was compared at all 1,048,576 positions. These are mask and rotation checks. Full-context decoding and cache eviction on A2 remain unverified.

At TP=4 the two target KV heads replicate across four ranks. One BF16 sequence at full length has a theoretical live KV payload of 6.5 GiB per rank for the 13 global layers and 39 MiB for the 39 sliding layers. Five draft layers with two KV heads per rank add 10 MiB for 2,048 cached positions. This excludes lookahead, block rounding, hybrid group padding, graph pools, weights and workspaces. Keeping all 52 target layers at full length would take 26 GiB per rank. Check the actual allocator before admitting a full-length request.

### Video resize and regression coverage

For decoded CPU RGB bytes the adapter uses Pillow Lanczos before patchification, matching the merged upstream CPU path. On seeded 4-frame clips the default processor differed in 1,561 normalized elements at 129×203, 18,561 at 270×480 and 62,888 at 996×1,501. All three and the aligned 112×168 control matched exactly after the change. Device tensors and floating-point frames keep the processor path. Profile CPU preprocessing cost for long videos. The test suite adds reversed color sequences and a three-request batch targeting the padded four-request graph, following [upstream graph validation](https://github.com/vllm-project/vllm-ascend/pull/27265). Confirm the actual replay shape with device logs.

## Priorities for Ascend validation

1. Compare eager, target graph and speculative graph modes at identical weights, prompts, TP and cache state. Check exact greedy IDs, committed KV and target hidden states before comparing speed.
2. Profile target decode, verification and draft separately. Record HCCL time, graph replay, peak memory, time to first token, inter-token latency, accepted tokens per round and output tokens per second. Include cold and warm prompts, concurrency 1 and 4, and long prefill chunks.
3. Test row TP in the drafter first if target output parity is sufficient. This saves ten calls per speculative round. Retain Full-K when matching the draft states is required. Measure whether changes in acceptance offset the saved communication.
4. For the target, investigate overlapping feature gathers with matrix multiplication while preserving the reduction order. Validate both logits and cache contents. Sequence-parallel gathers along the token dimension do not directly implement this layout.

## Reference audit for offline optimization

Use the precision policy of the revision under test as the regression baseline. For the independent checks below, keep the reference weights, precision, positions, prompts, cache state and sampling rule fixed. Changing the reference to match a faster kernel invalidates the comparison.

### Source map

| Reference | Contract and limits |
| --- | --- |
| [Meta BF16 target](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa) and [assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/tree/f8417c127ef82fd30337acd210ea2a89c9f9f65c) | Checked 1,436 target index names against Transformers on the meta device and all 81 assistant header names, BF16 dtypes and shapes against ExecuTorch, mapping the two codebook names. No trained tensor values were tested. |
| [Meta getting started](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/GETTING_STARTED.md) and [Muse Inference profiles](https://github.com/meta-models/muse-inference/blob/2324b706ff1ff6d140b4cff1961caf16d2e0570b/models.yaml) | The guide uses NVFP4 for vLLM. Muse Inference uses platform-specific exports. Its 1.5 tokenizer, tokenizer configuration and template match the BF16 files byte for byte. Its CUDA INT4 profile allows 1,048,560 tokens with 15 draft proposals and a 16-position reserve. The native profile uses seven proposals. Neither profile establishes the Ascend serving limit. |
| [ExecuTorch pinned by Meta](https://github.com/pytorch/executorch/tree/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/examples/models/muse-glimmer) | Compare model/model.py, model/dflash_model.py, model/dflash2.py, tests/dflash_reference.py, vision/precompute.py and runtime/prompt_preparation.cpp. The stateless draft oracle is adapted from Z Lab. Model export, eager execution and quantized runtime can round differently. |
| [Transformers 5.19](https://github.com/huggingface/transformers/tree/v5.19.0/src/transformers/models/muse_glimmer) and [vLLM 0.35](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/models/muse_glimmer.py) | The simulator includes 36 target methods checked against the vLLM syntax tree. The Transformers video pooling and DFlash-2 filter and selector comparisons require supplements. Keep external references separate from those supplements. |
| [vLLM 1.5 proposal](https://github.com/ruanslv/vllm/blob/9a768a06047ee64ea7c9b8598d4f3c67e3174162/vllm/model_executor/models/muse_glimmer.py), [SGLang processing](https://github.com/ruanslv/sglang/blob/a26effc9423dcee4bdf79bcda1b3936c2cdc8ff2/python/sglang/srt/configs/muse_glimmer_processing.py) and [llama.cpp vision](https://github.com/ggml-org/llama.cpp/blob/b4db4ebf88c515e9d525c4065748741e0912e829/tools/mtmd/models/muse-glimmer.cpp) | The original proposal is pinned for historical comparisons. See the merged implementation above. SGLang PR 59492 merged into a feature branch. Both use float64 Torch interpolation for frame indices. Pool each 2×2 spatial cell before the 2×2 channel merge. Check rectangular grids, odd final pairs, resampling, frame timestamps and media order. |

### Independent CPU comparisons

The following checks use synthetic reduced-width weights and one process. They assess different arithmetic from the four-process Transformers run above.

- **Target** — Compare eight predictions on identical teacher-forced text prefixes. Map half-split Q/K rows to interleaved rotary pairs, fold the centered norm gains and supply the same normalized embeddings. All three implementations agreed on 8/8 FP32 predictions. In BF16 the plugin simulation agreed with Transformers on 8/8 and with eager ExecuTorch on 6/8. Maximum absolute plugin versus ExecuTorch logit and KV differences were 0.04735 and 0.86719. These are observations, not acceptance thresholds.
- **Assistant** — Feed four successive blocks of hidden states from text, image, video and mixed prompts to a shared context cache. Compare all five layers' committed K/V, the final hidden state and conditional selector scores. The stateless oracle agreed on 60/60 greedy proposals in FP32 and 54/60 in BF16. Against cached ExecuTorch the maximum BF16 differences were 0.03125 for hidden states and keys, zero for values. Selector edge scores matched on identical inputs. The layer trace below isolates these differences.
- **Verification** — A proposal mismatch can affect acceptance and speed. Require the same committed greedy target IDs with speculation on and off. For stochastic sampling, check the output distribution and rejection correction. The CPU greedy harness cannot certify the stochastic path.

### BF16 layer trace before the FP32 RoPE change

This investigation used Transformers 5.19 as the target baseline for this checkpoint. For the five-layer assistant use the released DFlash-2 architecture, cached ExecuTorch and the vLLM selector. The earlier 54/60 compares against the [stateless Z Lab test oracle](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/examples/models/muse-glimmer/tests/dflash_reference.py). Direct comparison with the [cached ExecuTorch assistant](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/examples/models/muse-glimmer/model/dflash_model.py) gives 59/60. The one difference is on the text block. These experiments use one CPU process, width 128, seeded synthetic weights and identical prefixes. They do not exercise NPU kernels, TP collectives, exported graphs or trained weights.

**Target.** Compared normalized inputs, Q, committed K/V, SDPA output, gated output projection, post-attention norm, MLP and residual output across 52 layers on seven prompt tokens and seven successive single-token calls. The simulation matched [Transformers](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py) exactly at every recorded point and logit. The [ExecuTorch target](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/examples/models/muse-glimmer/model/model.py) chose 166689 instead of 2026 at step 2 and 84123 instead of 37129 at step 5 (zero-based). The following diagnostic changes are cumulative and confined to the CPU reference process.

| ExecuTorch arithmetic adjustment | First difference from simulator on prefill | Greedy matches |
| --- | --- | --- |
| Original | Layer 0 rotated Q and K, max absolute errors 0.0625 and 0.015625. V exact | 6/8 |
| Round trig tables and rotation products to BF16 | Layer 0 SDPA with identical live Q/K/V, error 0.00024414 | 6/8 |
| Also omit masked padding from SDPA | Layer 20 SDPA, error 0.0078125 | 8/8 |
| Also use half-split Q/K channel order for the dot product | All 416 layer comparisons and raw head outputs exact | 8/8 |

ExecuTorch scales and soft-caps logits in FP32. Replaying that step in BF16 removes the remaining maximum logit difference of 0.001465. The reverse control left ExecuTorch unchanged. The simulator used FP32 RoPE, padded attention and interleaved Q/K dot products. This reproduced all eight IDs but a K difference of 0.0078125 appeared at layer 37 on step 5. Reducing Q/K RMSNorm in interleaved order too removed it. With FP32 scaling and soft-capping, every final logit matched. Neither layout changes the mathematical attention mask. Floating-point reductions depend on channel order and the physical length of masked attention.

**DFlash-2.** Supplied identical concatenated target taps from layers 1, 13, 25, 37 and 49, sharing a context cache at lengths 7, 31, 67 and 120. Each call uses one anchor and 15 masks. Compared input norm, dynamic coefficients, convolution, Q, context and block K/V, SDPA, output projection, post-attention norm, MLP and residual output. Layer 0 first differs against cached ExecuTorch at rotated Q and K (both 0.015625 on text). Matching RoPE alone makes all committed K/V exact. Matching masked attention extent too gives exact results at all 20 layer comparisons, final hidden states and 60 proposal IDs in either direction. No cache indexing error appeared within these lengths. They do not cover ring wraparound.

The Z Lab oracle first differs in the layer 0 input convolution (0.015625). It rounds individual products and additions. [ExecuTorch](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/examples/models/muse-glimmer/model/dflash2.py) and the [vLLM kernel](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/models/qwen3_dflash2.py) accumulate combined coefficients in FP32. Matching this operation makes three blocks exact. Using reciprocal positive powers for inverse frequencies instead of negative powers resolves the mixed block too. Even on identical simulator hidden states, the oracle's BF16 unary-plus-pair scoring changes 8/60 IDs. Promoting unary scores to FP32 before selection alone recovers all 60 there. These effects interact and the counts cannot be added.

**Accuracy decision.** A local FP64 check held the first layer inputs and FP32 trig tables fixed and rounded the result once to BF16. ExecuTorch FP32 rotation missed 0/5,376 target elements and 1/72,704 draft elements. BF16 rotation missed 665 and 12,713 respectively. The FP32 grouped convolution matched all 2,048 checked values, versus 776 mismatches for the stateless oracle. Prefer FP32 for local arithmetic accuracy. Preserve Transformers rounding when testing checkpoint parity. Switching the target to ExecuTorch arithmetic changes greedy IDs and needs a separate baseline. Never pad real attention to full cache capacity to reproduce a CPU reduction. Check speculative losslessness against the same target execution policy with speculation disabled.

**FP32 adjudication on the same prefixes.** Cast the BF16 weights and shared input tensors back to FP32, keeping the actual BF16 target taps fixed for drafting. This isolates arithmetic from weight rounding and previous token choices. The FP32 Transformers and ExecuTorch targets agreed on 8/8 IDs, with maximum absolute logit difference below 0.0000026. The FP32 cached assistant and stateless oracle agreed on 60/60 proposals. Measured against the FP32 ExecuTorch outputs, aggregate RMSE covers all vocabulary logits on the eight target calls and all hidden elements on the four draft blocks.

| BF16 path | Target IDs matching FP32 | Target logit RMSE | Draft IDs matching FP32 | Draft hidden RMSE |
| --- | --- | --- | --- | --- |
| Plugin simulation | 6/8 | 0.007217 | 55/60 | 0.006592 |
| Eager ExecuTorch | 4/8 | 0.005723 | 56/60 | 0.006339 |

Both FP32 targets chose the simulator's 2026 and 37129 at the disputed steps. Their leads over the ExecuTorch BF16 choices in the FP32 ExecuTorch logits were 0.001539 and 0.005949. At steps 0 and 3 both BF16 paths agreed with each other and missed the FP32 winner. On text proposal 11 the FP32 assistant chose 154400 with ExecuTorch BF16, while the simulator chose 13826. The lower overall errors for ExecuTorch coexist with better target ID agreement for the simulator. These few synthetic examples cannot rank model quality.

### Optimization experiments in priority order

1. **Shorten verification without changing draft conditioning.** [Meta's batching guide](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/examples/models/muse-glimmer/BATCHING_SERVING.md) keeps all 16 noncausal draft positions and limits the rows projected and verified. Compare 3, 7 and 15 proposals with separate graph buckets. Fall back to ordinary target decode when there is insufficient space. Do not assume the current Ascend proposer implements this by changing one argument.
2. **Keep cache writes and ownership explicit.** Target sliding layers admit distances 0 through 2,047. Draft layers admit absolute distance below 2,048, including later positions within the block. Preserve target layer outputs 1, 13, 25, 37 and 49, equivalent to layer inputs 2, 14, 26, 38 and 50. Test wraparound, all rejection offsets, full acceptance, interleaved owners and changed media at identical placeholder IDs. Check the actual FIA lower bound on device. Compare the 39 sliding layers with the 13 global layers separately. [llama.cpp PR 35154](https://github.com/ggml-org/llama.cpp/pull/35154) explores different cache precisions by layer type. Treat quantized KV as a separate accuracy experiment.
3. **Reuse common prefix work.** [FlashInfer cascade attention](https://github.com/flashinfer-ai/flashinfer/blob/bfccad51bb6c9423cd999aa678b6c8aebd2a670f/flashinfer/cascade.py) combines separately computed attention states via log-sum-exp. Start with global layers. Guard empty ranges, use per-query visibility for sliding layers and test rounding at the split. Keep media identity and position in the cache key.
4. **Overlap communication.** [Flux](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/docs/design.md) schedules tiles as communication progresses. Ascend's existing sequence-parallel AGMM gathers token rows. Full-K needs feature channels. Prototype pipelining complete input rows or completed output tiles first. Splitting a dot product and reducing BF16 partials reintroduces the original discrepancy. Report HCCL overlap, additional buffers, graph replay correctness and latency per accepted token.
