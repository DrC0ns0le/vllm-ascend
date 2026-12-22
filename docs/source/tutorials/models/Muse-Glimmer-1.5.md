# Muse Glimmer 1.5 30B

## 简介

[Meta 的 BF16 权重](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)约占 55.5 GiB，另需为 KV 缓存、视觉编码器和计算工作区预留显存。文本模型有 52 层，每 4 层包含 3 层 2048 词元滑窗注意力和 1 层全局注意力。配置上限为 1,048,576 词元，下面的验证从 8192 词元开始。

## 支持状态

**🟡 未验证。** [Meta 入门指南](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/GETTING_STARTED.md)说明原生引擎适配仍在进行中。其 vLLM 示例使用 NVIDIA Blackwell 的 NVFP4 模型和[已合并的 PR 75696](https://github.com/vllm-project/vllm/pull/75696)。本分支使用 BF16 权重，复用 [vLLM 0.35](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/models/muse_glimmer.py) 的文本模型和视觉层，为 1.5 修正矩形位置插值、视频采样和时间戳。视频按时间组分块编码，2×2 平均池化后再做空间合并。配置仍需 NPU 实测。

| 功能 | 验证范围 |
| --- | --- |
| BF16、TP2 和 TP4 | 待验证真实权重加载、文本、图片、视频及工具调用 |
| ACLGraph | 待比较 Eager 和 FULL_DECODE_ONLY，并检查日志确认图捕获与回放 |
| 长上下文 | 待验证分块预填充、前缀缓存、滑窗边界及完整 1,048,576 词元请求 |
| DFlash-2 | 使用 BF16 助手，待验证目标和草稿图回放及接受率 |
| EP、MoE 专用通信优化 | 稠密模型不适用 |
| 量化 | 本次仅覆盖 BF16，未验证 INT4 和 NVFP4 |

### 910B3 验证范围

本分支已回移 [FIA 滑窗边界修复](https://github.com/vllm-project/vllm-ascend/pull/27245)。2048 词元的因果窗口包括当前位置，故仅保留前 2047 个位置。升级后请清空旧前缀缓存并重新捕获图。视频加载使用处理器的帧率和帧数，CPU 上的 RGB 字节帧采用 Lanczos 缩放。CPU 模拟已检查目标和助手的滑窗、旋转位置、混合输入、前缀复用和贪心解码。尚未在 910B3 上使用真实权重验证，不能将上游 950DT 的结果视为 A2 性能或容量数据。

## 环境准备

按[安装指南](../../getting_started/installation.md)启动与主机驱动匹配的容器，挂载当前分支和模型目录。容器内使用 vLLM 0.35.0、Transformers 5.19.0 和本分支构建的插件。仅使用发行镜像无法加载本地改动。

=== "Atlas A2"

    本分支以四张 910B3 为主要目标。映射四张或两张 A2 卡，确认每张卡的可用显存足以容纳权重分片和运行时开销。

    ```bash
    npu-smi info
    python -m pip show vllm vllm-ascend transformers
    ```

=== "Atlas A3"

    映射四个或两个可见 NPU，确认 HCCL 可用。双卡与四卡系统测试以 A3 为目标。

    ```bash
    npu-smi info
    python -m pip show vllm vllm-ascend transformers
    ```

## 部署

在容器的 `/workspace` 下执行。默认脚本使用 TP4、完整上下文、分块预填充、前缀缓存、DFlash-2 和解码图。实际容量取决于显存。各并行配置能否容纳完整请求需要实测。助手权重还需约 5.5 GB。首次排查可用短上下文，按 Eager、仅目标图、双图的顺序逐项验证。每次启动前先停掉上一个服务。

```bash
cd /workspace
bash /vllm-workspace/vllm-ascend/examples/serve_muse_glimmer.sh dflash 1048576 4
```

第三个参数指定张量并行度，目标和助手使用相同卡数。TP4 将两个目标 KV 头各复制到两个 rank，单卡 KV 头数与 TP2 相同。增加卡数可减少每卡权重占用，但不会再减半目标 KV 缓存。

| 并行度 | 每卡目标 Q / KV 头 | 每卡视觉注意力头 | 每卡助手 Q / KV 头 |
| --- | --- | --- | --- |
| TP2 | 16 / 1 | 8 | 16 / 4 |
| TP4 | 8 / 1 | 4 | 8 / 2 |

脚本开启 `enable_full_k_projections`。在目标模型、视觉编码器和 DFlash-2 中，分片的注意力输出投影及 MLP 下投影先收集输入，再按输出通道切分权重，每个点积只在最终输出时舍入到 BF16。每张卡只加载本卡负责的输出通道。该模式会增加通信量和临时显存占用。使用原始张量并行算法时可省略下面的 `--additional-config` 参数。不同硬件和算子的舍入顺序仍可能影响结果。

下面是等效的直接启动命令。草稿模型的架构是 `DFlash2DraftModel`，在 vLLM 0.35 中通过 `dflash` 选择。每个请求有 15 个候选词元和 1 个验证位置，因此并发 1、2、4 分别用 16、32、64 的图捕获尺寸。

```bash
vllm serve meta-models/Muse-Glimmer-1.5-30B \
  --port 8000 --tensor-parallel-size 4 --dtype bfloat16 \
  --additional-config '{"enable_full_k_projections":true}' \
  --max-model-len 1048576 --max-num-seqs 4 --max-num-batched-tokens 8192 \
  --enable-chunked-prefill --enable-prefix-caching --enable-prompt-tokens-details \
  --media-io-kwargs '{"video":{"num_frames":600}}' \
  --reasoning-parser muse_glimmer --enable-auto-tool-choice --tool-call-parser muse_glimmer \
  --speculative-config '{"method":"dflash","model":"meta-models/Muse-Glimmer-1.5-30B-assistant","num_speculative_tokens":15,"draft_tensor_parallel_size":4,"enforce_eager":false}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[16,32,64]}'
```

短上下文可用 `bash /vllm-workspace/vllm-ascend/examples/serve_muse_glimmer.sh eager 8192 2`。把 `eager` 改为 `decode` 可启用目标模型解码图，改为 `dflash` 可同时启用草稿图。视觉编码器独立分块运行。长视频仍受宿主机内存和解码字节上限约束。排查加载时可在直接启动命令中加 `--load-format dummy`，精度和性能验收必须使用真实权重。

## 功能验证

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"meta-models/Muse-Glimmer-1.5-30B","messages":[{"role":"user","content":"What is 13 + 29? Answer with digits only."}],"temperature":0,"max_tokens":512,"chat_template_kwargs":{"reasoning_effort":"low"}}'
```

检查最终回答是否为 42。回归测试使用贪心解码。日常生成可按 Meta 指南使用 temperature 1.0、top_p 0.95、top_k 64，编程任务可将 reasoning_effort 调至 high 或 xhigh。停止手动服务后，在仓库根目录按设备数量选择双卡或四卡测试。测试会依次启动三种服务，检查文本、工具参数、图片和视频颜色，并比较 2047、2048、2049、4097 词元输入在三种模式和重复请求下的结果。

```bash
pytest -sv tests/e2e/pull_request/four_card/test_muse_glimmer.py
pytest -sv tests/e2e/pull_request/two_card/test_muse_glimmer.py
```

完整上下文测试提交 1,048,448 个输入词元并生成 128 个词元，重复请求后检查缓存命中和生成结果。测试还要求两条图回放日志，以及非零的草稿次数和接受词元数。仅启动或捕获成功无法满足这些条件。

```bash
pytest -sv tests/e2e/nightly/single_node/model_runner_v2/test_muse_glimmer_context.py
```

### CPU 预检查

在已安装本分支插件和 vLLM 的环境中，提供包含配置、分词器、处理器、聊天模板和权重索引的目录。预检查无需下载权重分片。

```bash
python tests/e2e/models/muse_glimmer_profile.py /models/Muse-Glimmer-1.5-30B \
  --assistant /models/Muse-Glimmer-1.5-30B-assistant/config.json
```

发布版分词器为每组视频添加时间戳和分隔符。以下为使用 0.35 输入构建方法与真实处理器得到的视频占位符展开长度，不含聊天模板。权重索引中的 1436 个名称与 Transformers 空模型一致。该检查无法验证实际张量、NPU 算子或生成精度。

| 预算 | 原始长度 | 调整后长度 |
| ---: | ---: | ---: |
| 513 | 529 | 513 |
| 2048 | 2113 | 2041 |
| 4096 | 4225 | 4081 |
| 8192 | 8449 | 8185 |

## 精度评测

验证 DFlash-2 时，请在相同 TP、权重、输入和缓存条件下以 `temperature=0` 逐词元对比目标模型与推测解码。验证块中被遮蔽的未来位置可能改变 BF16 注意力的舍入结果。Glimmer 的目标模型在 FIA 中为每个验证位置指定独立的可见 KV 长度，共用原有的缓存页。图回放也使用该布局，草稿模型仍使用双向注意力。展开块表会增加元数据开销，真实权重下的结果与性能仍需在 NPU 上验证。

使用同一版本的 BF16 权重和聊天模板，对比参考实现与三种 NPU 模式的文本和图文准确率。图文任务使用 `mmmu_val`、零样本和 `acc,none`。取得可复现的基准后再写入回归阈值。随机权重和服务返回码无法证明精度。

## 性能评测

TP4 下，Full-K 将每轮草稿和验证的投影通信调用从 114 次增加到 228 次。按环形通信估算，这些投影的每卡发送量增加约 40.4%。权重和 KV 缓存大小保持不变，8192 个词元的 MLP 输入聚合张量占每卡 312 MiB。详见[通信、显存与优化方案](../../../../examples/muse_glimmer_performance.md)。实际延迟和峰值显存需要在 NPU 上测量。

分别对已启动的三种服务运行下列脚本，图模式改用独立的输出目录。比较首词延迟、词间延迟、吞吐量和失败数，并记录硬件及软件版本。

```bash
bash tests/e2e/nightly/scripts/muse_glimmer_benchmark.sh /tmp/glimmer-eager
```

脚本测试并发 1 和 4，覆盖滑窗边界。另行测试长上下文时，将服务上限调到 131072 词元、并发上限调到 16，先检查 KV 缓存容量，再逐步增加负载。尚无该容量的实测数据。
