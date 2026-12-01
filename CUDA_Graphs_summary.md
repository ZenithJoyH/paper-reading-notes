# CUDA Graphs

基于 NVIDIA《CUDA Programming Guide》的 CUDA Graphs 章节整理。LLM decode 部分使用简化的教学例子。资料复核日期为 2026-12-01；历史取材提交未保存，本次固定 vLLM `1abf1a896682b64bed20b8e3fe1f12eb3c056de8` 与 PyTorch `981af40ec00d367d75f030ad95f513fd4268b2d2` 作为捕获与重放约束的复查基线。固定源码及核对范围见[版本记录](资料来源与版本记录.md)。

## CUDA Graph 记录什么

CUDA Graph 把一组 CUDA 操作及其依赖组织成可重放的有向无环图。节点可以是 kernel、内存拷贝或事件等，边表示操作的执行依赖。常规依赖下，如果 `A → B`，B 要等 A 完成。在同一 stream 上捕获的操作保留 stream 的顺序，跨 stream 的依赖可以通过 CUDA event 表达。CUDA 根据依赖与可用资源调度节点。[NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)

## 从捕获到重放

1. **定义（Definition）**。可以通过 Graph API 显式添加节点和边。使用 Stream Capture 时，CPU 照常运行提交 CUDA 操作的代码，但捕获区间内提交到捕获 stream 的 CUDA 工作被记录成图节点，到 `cudaStreamEndCapture` 时得到 `cudaGraph_t`。
2. **实例化（Instantiation）**。`cudaGraphInstantiate` 验证图并提前完成一部分执行准备，产出 `cudaGraphExec_t`。
3. **启动或重放（Launch / Replay）**。CPU 调用一次 `cudaGraphLaunch`，把整个可执行图异步提交到指定 stream。CUDA 按图中的依赖执行各节点。后续迭代可以反复提交同一个实例。首次启动通常还涉及把工作描述上传到设备，也可以显式提前上传。[NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html) · [NVIDIA 重复启动微基准](https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements)

```mermaid
flowchart LR
    subgraph eager[普通 stream 提交]
        direction LR
        EA[CPU 提交 A] --> A[GPU 执行 A]
        EB[CPU 提交 B] --> B[GPU 执行 B]
        A --> B
    end
    subgraph replay[CUDA Graph 重放]
        direction LR
        G[CPU 提交整张图] --> GA[GPU 执行 A]
        GA --> GB[GPU 执行 B]
    end
```

箭头表示提交或执行依赖，图示不对应实际时间比例。普通 CUDA launch 本身也是异步的，CPU 可以在 GPU 执行 A 时提交 B。如果 GPU 已经做完 A，B 还没准备好，时间线上就会出现空隙。重放把逐次提交和准备压缩到一次图提交，通常能减少 CPU 开销和因供给不及时出现的空隙。图中的 A、B 仍然是独立 kernel。Kernel fusion 则把多个操作合成一个 kernel，可以同时与图重放使用。[NVIDIA Getting Started with CUDA Graphs](https://developer.nvidia.com/blog/cuda-graphs/)

NVIDIA 的 V100 / CUDA 10.1 教学微基准每轮执行 20 个短 kernel。普通异步提交、每轮末尾同步时，包含开销的平均耗时为 **3.8 µs/kernel**。图重放、每轮末尾同步时为 **3.4 µs/kernel**。两个数都是整段测试的摊销结果。真实收益取决于原有提交开销、GPU 工作量、捕获与实例化成本，以及同一张图能复用多少次。[NVIDIA Getting Started with CUDA Graphs](https://developer.nvidia.com/blog/cuda-graphs/)

## 内存地址固定，读取的数据可以变化

以 PyTorch 捕获后直接调用 `replay()` 为例，图会复用捕获时的 kernel 启动参数。传指针意味着重放会访问原来的显存地址。假设 kernel 读 `static_input`，第 1 轮把 `[12, 34]` 写进这块显存，第 2 轮把 `[56, 78]` 写进同一块显存，两次重放就会读到各自的新值。重新给 Python 变量 `static_input` 绑定一个新 tensor 不会改变已经捕获的指针。作为 kernel 参数直接传入的标量也按捕获时的值复用。要让每次重放读取不同数值，可以让 kernel 从固定地址的设备 tensor 读取。输入写入要先于图读取，保留输出到下一轮之后则应在覆盖前转存。[PyTorch CUDA Graphs](https://docs.pytorch.org/docs/main/notes/cuda.html#cuda-graphs)

固定的 shape 和地址是直接重放常见的框架约束。底层 CUDA 在符合相应条件时也支持更新已有可执行图的节点参数，例如 kernel 参数或指针。若变化涉及不同的图拓扑，通常需要另建并实例化一张图。PyTorch 普通 `replay()` 不会重新运行捕获区间的 Python 控制流，依赖 GPU 结果的 CPU 分支或 `.item()` 一般需要移到捕获区间之外。[NVIDIA Graph Update](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#updating-instantiated-graphs) · [PyTorch CUDA Graphs](https://docs.pytorch.org/docs/main/notes/cuda.html#cuda-graphs)

## LLM decode 如何复用图

假设服务做标准的单 token decode，并捕获了一个 8 槽位的模型 forward。当前只有 6 个活跃请求时，可以把这 6 个请求的 token ID、position、序列长度和 KV block table 写入固定地址的缓冲区，其余 2 个槽位按后端约定做 padding，重放后只消费有效请求的输出。下一轮可以换请求，也可以增加已有请求的上下文长度。只要更新后的元数据仍满足这张图的缓冲区范围和后端执行路径，就可以继续复用同一张图。[vLLM CUDA Graphs 设计](https://docs.vllm.ai/en/stable/design/cuda_graphs/)

### 两个请求的捕获与两轮 replay

教学假设。A、B 每轮各处理一个 token。KV cache 按页存放，每页有 4 个槽，每个槽存一个 token 在对应层的 K/V。Attention 可访问此前和本轮的所有有效 K/V。请求序列中的位置从 0 开始，位置 `0–3` 落在第一个逻辑页，位置 `4–7` 落在第二个逻辑页。物理页号由引擎从 KV 池分配。

**逐格看 A 和 B。** `P` 表示已缓存的 prompt token 的 K/V，`.` 表示该页的空槽，方括号里的 `42` 等数字表示该 token 的 K/V，`#7` 等表示物理页号。每行画出该阶段结束后的缓存。两个页之间的 `|` 只表示序列中的先后顺序。

```text
A  Prefill   #7 [P P P  . ]
   Replay 1  #7 [P P P 42 ]
   Replay 2  #7 [P P P 42 ] | #19 [57  .  .  . ]

B  Prefill   #3 [P P P  P ] | #12 [ P  .  .  . ]
   Replay 1  #3 [P P P  P ] | #12 [ P 91  .  . ]
   Replay 2  #3 [P P P  P ] | #12 [ P 91 88  . ]
```

A 的 prompt 有 3 个 token，第一轮用 `42` 填满 `#7` 的第 4 格。第二轮处理 `57` 时，序列位置来到 `4`，需要用第二页的第 1 格。本例引擎为 A 从已有 KV 池分配 `#19`，之前的 4 个槽仍留在 `#7`。B 的 prompt 有 5 个 token，prefill 时就已经用上 `#12`。第一轮用 `91` 填第 2 格，第二轮用 `88` 填第 3 格，两轮都写在 `#12` 的不同空槽中。实际引擎也可以提前分配页，位置何时跨过 4 个槽的边界由序列进度决定。

**数字的含义。** `42`、`91`、`57`、`88` 是举例用的词表 ID。`42` 和 `91` 是 prefill 结束后采样得到的，第一轮 forward 处理它们，再从输出的 logits 采样得到 `57` 和 `88`，供第二轮处理。`position` 是本轮输入在请求序列中的 0-based 下标，`seq_len` 是 attention 的有效长度，包含本轮输入，所以这里 `seq_len = position + 1`。`block_table` 依序列出请求的物理页号，例如 `[7, 19]` 指位置 `0–3` 用 `#7`、位置 `4–7` 用 `#19`。其中实际有几个槽有效由 `seq_len` 决定。表中的 `—` 表示该逻辑页尚未分配，内存中的填充值由实现决定。

| 阶段 | 请求 | 输入 token | `position` | `seq_len` | `block_table` | 本轮 KV 写入 | `slot_mapping` |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: |
| Replay 1 | A | 42 | 3 | 4 | `[7, —]` | 块 7，偏移 3 | 31 |
| Replay 1 | B | 91 | 5 | 6 | `[3, 12]` | 块 12，偏移 1 | 49 |
| Replay 2 | A | 57 | 4 | 5 | `[7, 19]` | 块 19，偏移 0 | 76 |
| Replay 2 | B | 88 | 6 | 7 | `[3, 12]` | 块 12，偏移 2 | 50 |

**写入槽怎么算。** 先用 `position // 4` 找逻辑页列号，用 `position % 4` 找页内偏移，再从 `block_table` 读出物理页号。以 A 的第二轮为例，`position = 4` 对应逻辑页 `1`、偏移 `0`，查页表得到 `#19`。把每个物理页的 4 个槽连续编号，`#19` 的第 1 格就是 `19 × 4 + 0 = 76`。`31`、`49`、`76`、`50` 都是 KV 池中的槽编号，单位是一个 token 的 K/V 槽。页表与序列长度共同定位 attention 可访问的有效 K/V，`slot_mapping` 指明本轮新 K/V 的写入槽。[vLLM BlockTables](https://docs.vllm.ai/en/stable/api/vllm/v1/worker/gpu/block_table/) · [vLLM KV Cache Manager](https://docs.vllm.ai/en/stable/api/vllm/v1/core/kv_cache_manager/)

**捕获和重放用到哪些缓冲区。** 预分配 `input_ids`、`positions`、`seq_lens` 和 `slot_mapping` 各 `[2]`，以及 `block_table[2, 2]`，页表两行对应 A 和 B，每行两列对应最多两个逻辑页。用 dummy 元数据选到双请求单 token decode 路径，先 warm-up，再记录一次 forward 的 GPU 操作并实例化。图使用这些缓冲区、KV cache 池和输出的地址。本例将请求调度、分配页、准备元数据和采样放在 forward 图之外。每轮 replay 前，将本轮值写入原有缓冲区，按同一 stream 的顺序或用 event 保证写入排在图读取之前。第二轮把 `19` 填进 A 那行预留的第二列，所以页表张量仍是 `2 × 2`，原图可以从同一个地址读到新的页号。[vLLM 捕获与预热](https://docs.vllm.ai/en/stable/design/cuda_graphs/#full-cuda-graph-capturing-warm-up) · [PyTorch CUDA Graphs](https://docs.pytorch.org/docs/main/notes/cuda.html#cuda-graphs)

### Decode 算子怎样划分捕获边界

先看实际调用路径能否反复重放，再决定捕获多长的一段。框架选择捕获范围，CUDA stream capture 记录该范围内实际提交的 GPU 工作。一次 Python 算子调用可能提交多个 kernel，捕获边界可以包住多个算子。

| 判断 | 适合直接重放的情况 | 需要划边界的情况 |
| --- | --- | --- |
| 每轮怎样选择 kernel？ | 对当前图档位，kernel 序列、启动配置和 workspace 布局兼容。GPU kernel 可以读取变化的 token、长度和页表。 | CPU 根据每轮输入换 kernel、grid 或 workspace 时，先在图外完成选路，再按路径分档捕获，或让该段走 eager。 |
| 输入和输出怎样传递？ | 缓冲区的地址、容量、布局和生命周期覆盖所有重放，实际长度通过设备元数据传入。 | 如果当前实现依赖随输入改变的输出 shape 或分配地址，先评估能否改成预分配容量加有效长度。原路径无法复用时，将变动部分留在图外。 |
| 捕获期间用了什么 API？ | 实际 backend、版本、stream 依赖和工作区管理支持 capture。 | 逐轮 CPU 调度和需读取 GPU 结果的 `.item()` 之类同步操作留在普通 stream capture 区域之外。库的惰性初始化可以通过 warm-up 提前完成，仍需确认执行阶段的 API 兼容。 |

沿用 A、B 的例子，第二轮把 A 的页表更新为 `[7, 19]`，同时更新 `seq_lens` 和 `slot_mapping`。如果 attention 仍走同一套已捕获的 decode kernel，就可以把 **QKV 投影、RoPE、KV 写入、attention、输出投影和 MLP** 放进同一个 forward 图。若换成一个必须由 CPU 根据本轮最大上下文长度分派 kernel、且当前无法在同一图档位重放的 attention 实现，可以在它前后分段。简化的单层调用顺序如下。

```text
图 1 replay（QKV 投影、RoPE，生成 Q/K/V）
  → eager attention（用本轮元数据，处理 KV 写入与 attention）
  → 图 2 replay（输出投影、MLP）
```

图 1 的输出供中间段读取，attention 的输出通过图 2 捕获时使用的缓冲区交给图 2。单 stream 按入队顺序衔接，多 stream 需要显式依赖。KV 写入在示意中与 attention 同段，具体可随实现独立捕获或留在 eager。GPU 采样可以进入更大的图，前提是采样实现、RNG 状态管理和输入路径兼容。TP all-reduce 或 EP 通信也可以在后端支持时捕获。以 NCCL 为例，同一 collective 的参与 ranks 必须一致地捕获与重放。[PyTorch CUDA Graphs](https://docs.pytorch.org/docs/main/notes/cuda.html#cuda-graphs) · [NCCL CUDA Graphs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html)

vLLM 的运行时模式中，`FULL` 可以覆盖兼容批次的整个模型 forward，`PIECEWISE` 将可重放的段分别捕获，分段点上的操作直接执行，`NONE` 走 eager。这些模式由框架根据批次特征、配置及 attention backend 支持情况分派。对采用分段编译的路径，`splitting_ops` 可以设置分割点。Attention 的捕获资格取决于具体 backend 和批次类型，例如某个 backend 可能支持 uniform decode 的整图捕获，但在混合 prefill/decode 批次需要另一条执行路径。[vLLM CUDA Graphs 设计](https://docs.vllm.ai/en/stable/design/cuda_graphs/) · [vLLM 分段配置](https://docs.vllm.ai/en/stable/api/vllm/config/compilation/#vllm.config.compilation.CompilationConfig.splitting_ops)

### 性能与适用边界

小 batch decode 的单步计算容易分散成许多短 kernel，提交开销可能在单步延迟中占可见比例。若主要耗时来自权重或 KV 的显存访问，图重放主要影响其中的提交部分。推理引擎通常为常见规模准备多个图，兼容时向上对齐到某个捕获档位。档位越密通常越能减少 padding，但会增加捕获准备和图实例的内存占用。出现不兼容的执行路径时，可以选择分段捕获或回退到 eager，具体取决于引擎和后端。[PyTorch 图内存管理](https://docs.pytorch.org/docs/main/notes/cuda.html#graph-memory-management) · [vLLM CUDA Graphs 设计](https://docs.vllm.ai/en/stable/design/cuda_graphs/)

判断某个分段方案时，先用相同输入、相同初始 KV 和连续多轮 decode 对比 eager 与 replay 的 logits 和有效 KV 写入，覆盖换页、捕获档位边界及必要的多卡运行。正确性满足后，再在同等负载下比较稳态 decode 延迟或 TPOT、CPU 提交开销、显存占用及启动捕获时间。用 profiler 区分原来有多少 GPU 空隙来自 CPU 提交，以及分段增加了多少提交或缓冲区开销。单个长 GEMM 也可以进整图，但独立为它建图时，能省下的提交开销通常只占该段很小的比例。
