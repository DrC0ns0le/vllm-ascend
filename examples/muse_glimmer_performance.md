# Muse Glimmer 1.5 BF16 performance notes for TP=4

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

The separate correctness simulation used seeded reduced-width weights with all 52 target, 50 vision and five draft layers. Four prompts covered text, image, video and mixed media, each with cold and warm prefix caches and eight greedy output tokens. The Transformers comparison used 1.5 video pooling and supplemented the assistant backbone with grouped convolutions and a selector.

- Full-K matched 64/64 target tokens and 840/840 draft proposals. Row TP across all branches matched 8/64 target tokens. In a separate identical-input decode check, FP32 partial products still differed from dense BF16 in 30 of 372,736 output elements.
- Keeping Full-K on the target and vision encoder while using row TP in the drafter matched 64/64 target tokens and 820/840 proposals. Draft hidden states and query KV differed by up to 0.046875. The unrestricted run accepted zero proposals. A four-ID constrained run accepted eight and matched 64/64 target tokens. Neither run establishes a production acceptance rate.
- Replicating target and draft projection weights preserved all 840 proposals with one gather per projection. It adds 11.64 GiB for the target and 1.12 GiB for the assistant per rank, and quadruples local projection arithmetic. This competes with long-context KV capacity.

## Priorities for Ascend validation

1. Compare eager, target graph and speculative graph modes at identical weights, prompts, TP and cache state. Check exact greedy IDs, committed KV and target hidden states before comparing speed.
2. Profile target decode, verification and draft separately. Record HCCL time, graph replay, peak memory, time to first token, inter-token latency, accepted tokens per round and output tokens per second. Include cold and warm prompts, concurrency 1 and 4, and long prefill chunks.
3. Test row TP in the drafter first if target output parity is sufficient. This saves ten calls per speculative round. Retain Full-K when matching the draft states is required. Measure whether changes in acceptance offset the saved communication.
4. For the target, investigate overlapping feature gathers with matrix multiplication while preserving the reduction order. Validate both logits and cache contents. Sequence-parallel gathers along the token dimension do not directly implement this layout.
