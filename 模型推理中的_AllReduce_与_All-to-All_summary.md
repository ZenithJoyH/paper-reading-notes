# 模型推理中的 AllReduce 与 All-to-All

更新：2026-12-04。本文是结合官方通信定义、Megatron 张量并行与 MoE 专家并行整理的工程学习笔记，不对应单篇论文。下列数字和矩阵分块均为教学例子，不是性能实测。

## 1. 按数据含义判断通信

| 通信 | 操作含义 | 推理中的典型用途 |
| --- | --- | --- |
| AllReduce（全规约） | 对各 rank 对应位置的数据做 sum/max 等规约，每个 rank 得到完整规约结果 | 张量并行中合并同一输出的部分和 |
| All-to-All（全互换） | 各 rank 按目标 rank 发送不同数据，接收属于自己的数据 | MoE 专家并行中 token 的 dispatch 和结果返回 |
| AllGather | 收齐各 rank 的分片，每个 rank 得到拼接后的完整数据 | 需要恢复完整激活或 logits 的场景 |
| ReduceScatter | 先规约，再让各 rank 仅保留结果的一片 | 后续继续保持激活分片的并行布局 |

AllReduce 的关键是数值规约；All-to-All 的关键是按目的地交换。All-to-All 本身不要求对数值求和。通信发生在相应的进程组内，“All”不意味着整个部署的所有卡。

来源：[NCCL 集合通信定义](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)。

## 2. AllReduce：各卡共同算同一个输出

设一层线性变换为 `Y = XW`，采用数学记法 `W[输入维, 输出维]`。将输入维分成两片：

```text
X = [X0, X1]         W = [W0]  ← 沿输入维分块
                         [W1]

GPU0: P0 = X0 W0
GPU1: P1 = X1 W1

Y = P0 + P1
```

两卡计算的 `P0`、`P1` 都具有完整输出形状，但只是最终值的部分和。当两卡下一步都需要完整 `Y` 时，对它们执行 SUM AllReduce。

```text
GPU0 的部分输出：[1, 2]
GPU1 的部分输出：[3, 4]
         AllReduce(sum)
GPU0 的完整输出：[4, 6]
GPU1 的完整输出：[4, 6]
```

典型位置是张量并行（Tensor Parallelism，TP）中的 Attention 输出投影 `o_proj` 和 MLP 的下投影 `down_proj`。经典 Megatron 布局在 Attention 和 MLP 各安排一次前向 AllReduce，即每个普通 Transformer 层通常两次；推理执行前向，因此仍需要这些通信。该次数有明确的布局前提，不是所有模型和推理后端的固定规律。[Megatron 官方原理说明](https://research.nvidia.com/labs/adlr/MegatronLM/)

### 不是每个 TP 矩阵乘法后都要 AllReduce

若按输出维切分权重，得到 `Y0 = XW0`、`Y1 = XW1`，它们对应不同输出通道。完整输出应为 `[Y0, Y1]`，直接相加没有对应的数学含义。后续能消费分片时可以保持分片；需要完整输出时才考虑 AllGather。

这也是经典 MLP 的上投影、逐元素激活、下投影可以衔接执行，而不必每一步都收齐数据的原因。若下一阶段只需规约结果的一片，则可以使用 ReduceScatter；配合后续 AllGather、融合或延后规约，实际 trace 可能不显示独立的 AllReduce。应结合激活布局理解。[Megatron TP 实现](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/tensor_parallel/layers.py)

## 3. All-to-All：把 token 发给拥有目标专家的卡

MoE 的专家并行（Expert Parallelism，EP）按专家划分权重：例如 GPU0、GPU1、GPU2、GPU3 各放一个完整专家 E0、E1、E2、E3。各卡起初持有自己的 token，Router 决定 token 访问哪些专家。此时需要把 token 的隐藏向量及路由元数据送到专家所在卡。

以下为 Top-2 教学例子：

```text
起初：GPU0 持有 token A；GPU1 持有 token B
路由：A → E1、E3；B → E0、E2

Dispatch：
GPU0 把 A 的激活送到 GPU1、GPU3
GPU1 把 B 的激活送到 GPU0、GPU2

专家计算：
GPU0 算 E0(B)；GPU1 算 E1(A)
GPU2 算 E2(B)；GPU3 算 E3(A)

Combine：
E1(A)、E3(A) 的结果返回 GPU0
E0(B)、E2(B) 的结果返回 GPU1
各 token 按 Router 权重合并结果
```

逻辑流程为：

```text
本地 token → Router → Dispatch 交换 → 本地专家计算
         → Combine 返回并合并 → 各 token 的输出
```

不同目标卡收到的内容不同，因此这里适合 All-to-All 式交换。Top-K 结果需要加权求和，但这不意味着必须对整个 EP 组做一次 AllReduce：通常通过返回原 token 所属 rank 并合并，或由通信后端融合完成。

标准等长 All-to-All 约定每对 rank 的数据块等长。实际 MoE 路由数经常不等，可能采用变长交换、padding、send/recv 或专用 dispatch/combine 内核；也可能让同一目标 rank 上的多个专家共享收到的 token，避免重复跨卡发送。不要简单把 Top-K 当成固定的跨卡复制倍数。[DeepEP 官方说明](https://github.com/deepseek-ai/DeepEP)

vLLM 的 EP 通信后端还包括基于 AllGather/ReduceScatter 的方案，因此“需要按专家交换 token”不等于 profiler 中一定出现名为 `AllToAll` 的单独调用。[vLLM EP 部署与后端说明](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/)

## 4. 同一个推理部署可以同时使用两者

| 配置或阶段 | 常见通信及原因 |
| --- | --- |
| Dense 模型使用 TP | AllReduce 或 ReduceScatter 等，合并矩阵分块计算的部分结果 |
| MoE 模型使用 EP | All-to-All 式 dispatch/combine，把激活送到目标专家并返回 |
| MoE 同时使用 TP 和 EP | 两类通信都可能存在；是否在专家内部也用 TP，取决于具体布局 |
| 流水线并行 PP | 相邻 stage 的点对点 send/recv；stage 内还可能有 TP/EP |
| 各卡各放一份完整模型、处理独立请求 | 常规前向通常不需要跨副本合并激活；框架仍可能有调度和元数据通信 |

AllReduce 不只用于训练同步梯度，推理中也用于前向结果合并。MoE 也不必然需要跨卡 All-to-All：所有专家在本卡时可本地路由；只做专家内部 TP 等布局时，通信方式也会不同。

Prefill 和 decode 都可能执行上述通信。小批 decode 通常更敏感于启动、同步和尾延迟；大批 prefill 的通信量更大，更容易显现带宽和路由负载不均衡问题。这是定性分析，不能据此判断某次运行的瓶颈；还需看实际 token 数、维度、通信组、拓扑及 trace。

## 5. 为什么部署命令经常关闭 AllReduce

先核对完整参数名。常见的 vLLM 参数是 `--disable-custom-all-reduce`，其中 `custom` 是关键：它关闭框架的自定义 AllReduce 内核，官方文档说明回退到 NCCL，必要的跨卡规约仍然执行。不能把用户口头说的“disable all reduce”直接解释为这个参数；其他框架或厂商分支中真正名为 `--disable-all-reduce` 的选项，应查对应版本的 help 与调用链。[vLLM 参数文档](https://docs.vllm.ai/en/latest/configuration/engine_args/#-disable-custom-all-reduce-enable-custom-all-reduce) · [v0.35.0 参数定义](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/config/parallel.py#L382-L383)

### 数学操作与实现后端是两层事情

沿用前面的部分输出例子：

```text
GPU0: [1, 2]；GPU1: [3, 4]

默认：符合条件时用 custom AllReduce → 两卡得到 [4, 6]
关闭 custom：用 NCCL 等后备路径    → 两卡得到 [4, 6]
```

两条路径实现相同的规约语义。浮点累加顺序可能不同，不能由此保证逐位一致。若布局仍要求完整和，却真的跳过规约，两卡各自只剩 `[1,2]`、`[3,4]`，后续计算便缺少另一卡的贡献。

关闭某个后端也不意味着一定只剩一种实现。固定参考 vLLM **v0.11.2** 的 `CudaCommunicator.all_reduce`：它根据配置和输入条件选择对称内存、QuickReduce、custom AllReduce 或 PyNccl/PyTorch 路径；关闭 custom 不会把 `all_reduce` 调用变成空操作。QuickReduce 为该版本的特定 ROCm 路径，此处不将其泛化为所有设备默认行为。[v0.11.2 后端选择源码](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/distributed/device_communicators/cuda_communicator.py)

### 为什么会主动关闭 custom

1. **硬件和拓扑适用范围。** 自定义快速实现有额外前提。例如 v0.11.2 的 `CustomAllreduce` 检查同节点、支持的组大小、GPU 互连和 P2P 能力；条件不满足时会自动禁用。已知环境不适用时，部署命令可以显式关闭这条路径。
2. **平台适配与问题定位。** 若某个设备或软件版本的 custom 路径尚未适配或表现异常，可先使用平台支持的通信库建立正确性基线，再定位 custom 路径。具体部署是否出于这个原因，要看实际日志，不能仅凭参数推断。
3. **性能选择。** 自定义实现往往针对特定规模和互连优化；“custom”不保证对所有消息大小、批次和拓扑都更快。是否关闭应比较目标负载的端到端 TTFT、TPOT 和吞吐，而不能只凭内核名称判断。此项为工程判断原则，不是本笔记的实测结论。

上述具体限制只用于说明该版本的实现边界，不是 NCCL 或 AllReduce 操作本身的限制。[v0.11.2 custom 内核初始化与条件检查](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/distributed/device_communicators/custom_all_reduce.py)

### 与其他“关闭 reduce”情形的区别

- `TP=1`：TP 组只有一个 rank，规约无须跨卡通信；它与关闭 custom 后端是不同事情。
- 层内 `reduce_results=False` 一类开关：可能先返回部分和，由外层合并、融合或改用 ReduceScatter；需要追踪后续消费者，不能假设总规约已删除。
- 真正完全关闭必要规约：只有同步调整数据布局、计算方式或用等价通信替代才可能保持正确性；在原布局下直接删除必要通信会得到错误结果。

## 6. 读性能 trace 时的判断顺序

1. 查通信组：它属于 TP、EP，还是其他组？不要直接用总卡数代替组大小。
2. 查输入含义：同一输出的部分和、不同通道的分片，还是发往不同专家的 token？
3. 查下一步布局：每卡需要完整结果，还是只需结果的一片？
4. 查实现：独立 collective、多个基础通信组合，还是融合进计算/通信内核？

理解专家内部计算与本地路由索引，可继续阅读 [Fused MoE 笔记](Fused_Moe_summary.md)；通信后端与计算库的关系见 [vLLM 推理计算与通信库清单](vLLM_推理计算与通信库清单.md)。

## 7. 服务器测试中的 MPI 与 P2P 有什么区别

本节为 2026-12-04 的工程补充。尚未取得用户服务器上的测试命令和输出，下面解释常见含义，不认定其实际测试路径。严格来说，MPI 与 P2P 都不是带宽或延迟这样的指标名，而是接口标准、通信方式或测试类别。

### 7.1 先区分接口、数据通路与测量值

| 名称 | 通常含义 | 测试主要回答的问题 |
| --- | --- | --- |
| 卡间 P2P（Peer-to-Peer） | 一张加速卡直接访问或复制另一张卡的设备内存；通常指单机卡间路径 | 某对卡在指定复制或访存方式下，能达到多少带宽、需要多少延迟？ |
| MPI（Message Passing Interface） | 进程间消息传递接口标准，含 Send/Recv 和 AllReduce 等操作；可用于同机或跨机 | 指定进程、缓冲区和通信操作下，整个 MPI 通信栈的表现如何？ |
| 带宽、延迟 | 上述测试输出的实际测量值 | 单位时间有效搬运多少数据，或一次通信耗时多少？ |

这里的卡间 P2P 与“点对点消息通信”需要区分：`MPI_Send/Recv` 本身也是点对点通信，但不代表底层一定启用了 GPU peer access。GPU P2P 也不等于某一种物理互连，可以经过 PCIe 或厂商专用互连，实际能力取决于设备、拓扑、驱动和配置。[NVIDIA P2P 示例](https://github.com/NVIDIA/cuda-samples/blob/master/python/4_DistributedComputing/simpleP2P/README.md)

MPI 与卡间 P2P 可以出现在同一条通信路径上。例如 GPU-aware MPI 接受设备缓冲区，同机传输可能利用设备 IPC/P2P；跨机可能利用支持的 GPU RDMA 路径；不支持直接传输时也可能经主机内存中转。GPU-aware 只说明 MPI 能识别并处理设备缓冲区，不保证每次传输都没有主机中转。普通 MPI 测试如果用的是主机缓冲区，则甚至不直接测卡间数据传输。[Open MPI CUDA 支持及传输说明](https://docs.open-mpi.org/en/main/tuning-apps/accelerators/cuda.html)

### 7.2 如何解读数值差异

在消息大小、卡对、方向和计时口径一致的前提下，P2P copy 测试更侧重设备运行时与卡间数据通路；MPI 测试还受到消息匹配、协议选择、进程调度、同步和缓冲区处理等因素影响。P2P 也包含驱动、复制引擎或访存内核的影响，不能称为完全排除软件的物理链路上限。

因此，把两者概括为“P2P 看硬件，MPI 看硬件加通信库”可以作为初步理解，但更准确的表述是：**P2P 测硬件互连加底层运行时/驱动的基础传输能力；MPI 测所选数据通路加 MPI 实现及其传输后端的整体消息通信能力。** 在 MPI 确实使用该 P2P 路径时，可以理解为在基础传输之上增加了一层消息通信机制；并非所有 MPI 测试都走这条路径。

教学例子：假设某卡对 P2P 单向复制测得 100 GB/s，而相同消息大小的 MPI 设备缓冲区测试测得 60 GB/s。它说明两个测试路径存在性能差异；仅凭两个数值，不能认定硬件链路只有 60 GB/s，也不能认定 MPI 必然经过主机。应核查实际传输后端、同步和计时范围。反过来，双向聚合或多卡聚合带宽可能数值更高，也不能直接认为单条链路更快。

比较前至少对齐：同机/跨机、主机/设备缓冲区、卡对与 NUMA 绑定、消息大小、单向/双向、独立卡对/多对并发、预热与完成同步、GB/s/GiB/s。若 MPI 测的是 AllReduce，它还包含多轮传输与规约，不能直接与单次 P2P copy 的带宽等同；集合通信报告的算法带宽和总线带宽也须按测试工具定义解释。

### 7.3 与推理性能的关系及启动器陷阱

P2P 用于检查卡对连通性和基础传输表现；MPI 测试用于检查相应消息通信栈。判断 TP/EP 推理通信，则应进一步测试实际采用的 NCCL 或厂商通信库的 AllReduce、AllGather、ReduceScatter、All-to-All/dispatch-combine，并对齐实际消息大小和通信组。两卡复制正常，不保证八卡并发集合通信也正常。

仅看到 `mpirun` 不能判定测量的是 MPI 数据传输。例如 `mpirun ... all_reduce_perf ...` 可以是在多进程运行 NCCL Tests，报告的是 NCCL 操作性能。必须区分启动器和被测数据通信库。[NCCL Tests 官方说明](https://github.com/NVIDIA/nccl-tests)

### 7.4 MPI 测试能否覆盖所有推理通信性能

**MPI 可以分别测试 AllReduce、AllGather、ReduceScatter 等标准通信操作，但不能由此认定覆盖了实际推理的全部通信性能。** 要区分操作语义、实现后端和运行条件三个层次。

1. **操作需要逐项覆盖。** MPI 有 `MPI_Allreduce`、`MPI_Allgather`、`MPI_Reduce_scatter`（等长分片还可用 `MPI_Reduce_scatter_block`）以及 All-to-All、Send/Recv 等接口。不过某次所谓“MPI 测试”可能只跑两进程 ping-pong；一个带宽数值不代表其他 collective 的性能。即使 AllReduce 可以按 ReduceScatter + AllGather 的语义组合实现，也不能仅凭其耗时反推出两项独立测试的耗时。[MPI 规约操作定义](https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/node129.htm)、[NCCL 集合操作与组合关系](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)
2. **同名操作不等于同一实现。** `MPI_Allreduce` 与 `ncclAllReduce` 实现相同类别的数学操作，但算法、分块、协议、设备执行方式和同步机制可以不同。因此 MPI 的结果不能直接代表 NCCL 或厂商通信库的结果；实际推理使用哪个后端，就需要验证哪个后端。NCCL Tests 即使通过 MPI 组织多进程，测量目标仍是 NCCL 操作。[NCCL Tests 官方说明](https://github.com/NVIDIA/nccl-tests)
3. **独立测试不等于推理中的耗时。** 即使后端相同，仍需对齐设备缓冲区、数据类型、消息大小、通信组大小、卡/节点放置和拓扑。小消息延迟与大消息带宽都要看。真实推理还可能有计算与通信重叠、多个组并发争用链路或 SM/显存带宽、rank 到达时间不齐，以及 CUDA Graph/stream 执行方式的差异。独立通信耗时不能直接当作它对端到端关键路径增加的耗时。此项为测量设计原则，并非本服务器的实测结论。

此外，MoE 的专用 dispatch/combine、框架 custom AllReduce，以及 Prefill/Decode 分离的 KV 传输，可能使用与 MPI 不同的专用路径。标准 collective 测试有助于建立基线，但不能替代这些路径自己的测试。例如 DeepEP 提供面向 MoE dispatch/combine 的专用 EP 通信内核。[DeepEP 官方说明](https://github.com/deepseek-ai/DeepEP)

工程上可按三层验证：先用 P2P 检查基础卡间路径，再用实际后端逐项测试推理会用到的通信操作，最后在目标模型、并行配置及负载下做 profiler 与端到端验证。如果实际推理数据通信确实使用 MPI，那么 MPI 微基准更有代表性，但仍需完成后两层中运行条件和应用行为的对齐。

## 8. 机间 GPU 通信的完整数据链路

以下以常见的“GPU 与网卡通过 PCIe 接入服务器，两台服务器通过网络互连”为前提，画的是有效载荷的数据流，不是全部控制信号或每一笔总线事务。不据此认定用户服务器已经启用显存直传；其他加速器应使用其厂商对应技术名称和支持条件。

### 8.1 显存直传：GPU Direct RDMA 路径

```text
服务器 A                                         服务器 B
GPU A 显存                                       GPU B 显存
    │                                                ▲
    ▼ PCIe 数据通路                                  │ PCIe 数据通路
RDMA 网卡 A ── InfiniBand 或 RoCE 网络/交换机 ──→ RDMA 网卡 B
```

简写为 `GPU A 显存 → PCIe → 网卡 A → 网络 → 网卡 B → PCIe → GPU B 显存`。PCIe 是机器内部 GPU 与网卡之间的通路，网卡之间通常通过 InfiniBand 或以太网（RoCE）通信，并不是两台机器之间继续走 PCIe。网络也可能采用直连，或经过多级交换机。

在 NVIDIA 平台上，这类能力称为 GPUDirect RDMA：网卡能直接读写注册后的 GPU 显存，省去将有效载荷先复制到主机 DRAM 的中转。实际机内路径可能经过 PCIe switch、CPU 所集成的 root complex 或其他 I/O 结构。“不经主机内存中转”不等于物理路径完全不经过 CPU 芯片里的 I/O 部件，也不等于 CPU 完全不参与通信控制。通信库、驱动和 CPU 仍可能参与连接建立、内存注册、任务提交和完成处理，具体职责随实现变化。[NVIDIA GPUDirect RDMA 原理与拓扑说明](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html)

### 8.2 经主机内存中转的路径

```text
GPU A 显存 → PCIe → 主机内存 A → 网卡 A
                         ↓
                    网络/交换机
                         ↓
                  网卡 B → 主机内存 B → PCIe → GPU B 显存
```

主机内存和 PCIe 网卡之间的 DMA 也经过相应 PCIe/I/O 通路，示意图为简洁省略了该段总线标注。这里比显存直传增加了设备到主机、主机到设备的复制以及主机内存读写；实现可以分块流水，因此不能把各阶段独立耗时机械相加。

这条路径的网卡间传输既可能使用主机内存 RDMA，也可能使用 TCP 等方式。**网卡支持 RDMA 不代表本次传输已直接访问 GPU 显存；RDMA 与 GPUDirect RDMA 不能画等号。** 设备缓冲区是否直传取决于 GPU、网卡、拓扑、驱动和通信后端。[NCCL GPU-to-NIC 排障说明](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)

### 8.3 这条链路与集合通信的关系

上图表示一次跨机传输的基础路径。AllReduce、AllGather、ReduceScatter 等是在这些基础路径上组织数据分块和多轮传输；实际集合算法还可能先做机内交换/规约、经指定 GPU 或网卡出机，再在目标机内分发，因此不是每张 GPU 都一定直接使用一张专属网卡。具体路线需要结合拓扑及通信库日志确认。

排查机间性能时，应分别关注本地 GPU↔NIC 的 PCIe/NUMA 路径、NIC↔NIC 的网络带宽与拥塞，以及实际通信库的算法和并发使用方式。单独的机内 GPU↔GPU P2P 测试不能覆盖整条跨机链路。网络层测试与显存端到端传输测试也应分别记录缓冲区位置。[NCCL 网络排障说明](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/networking_troubleshooting.html)

### 8.4 PCIe 与 IB 的带宽量级及瓶颈判断

以下统一使用十进制 GB/s（每秒十亿字节），按**单方向、单条 PCIe 链路或单个 IB 端口**比较。`Gb/s` 是比特率，`GB/s` 是字节率，二者相差 8 倍。支持显存直传省掉的是主机内存中转，不会提高物理接口速率。

常见 PCIe 3/4/5 的带宽如下，已计入 128b/130b 编码效率，但未扣除 TLP 等事务协议开销，不能当作 GPU↔NIC 的有效载荷实测值：

| PCIe 规格 | ×8 单向理论带宽 | ×16 单向理论带宽 |
| --- | --- | --- |
| PCIe 3.0 | 约 7.88 GB/s | 约 15.75 GB/s |
| PCIe 4.0 | 约 15.75 GB/s | 约 31.51 GB/s |
| PCIe 5.0 | 约 31.51 GB/s | 约 63.02 GB/s |

例如 PCIe 4.0 ×16 的计算为 `16 GT/s × 16 lanes × 128/130 ÷ 8 ≈ 31.51 GB/s`。双向同时收发的理论合计可翻倍，所以宣传中的约 64 GB/s（PCIe 4.0 ×16）和约 128 GB/s（PCIe 5.0 ×16）不能拿来与单向网络带宽直接比较。×16 指实际协商的电气通道数，不能仅看插槽外形；还应同时检查 GPU、网卡和中间共享链路。[Intel PCIe 速率表](https://edc.intel.com/content/www/us/en/design/ipla/software-development-platforms/client/platforms/alder-lake-desktop/12th-generation-intel-core-processors-datasheet-volume-1-of-2/001/pci-express-support/)

IB 常见完整速率档位的标称值及字节换算如下；同代还可能有 HDR100、NDR200 等较低速率配置，应以实际协商速率为准：

| IB 档位 | 单端口单向标称速率 | 除以 8 的带宽量级（未扣协议开销） |
| --- | --- | --- |
| EDR | 100 Gb/s | 12.5 GB/s |
| HDR | 200 Gb/s | 25 GB/s |
| NDR | 400 Gb/s | 50 GB/s |
| XDR | 800 Gb/s | 100 GB/s |

端口速率不是 GPU 有效载荷吞吐，也不是交换机全端口的总交换容量。网卡的双端口标称值还可能受到共享 PCIe 主机接口限制，不能直接认定两个端口可同时对 GPU 跑满。[NVIDIA ConnectX-6 规格](https://networking-docs.nvidia.com/connectx6vpihw/specifications)、[ConnectX-7 说明](https://networking-docs.nvidia.com/connectx7hw/introduction)、[ConnectX-8 规格](https://networking-docs.nvidia.com/connectx8hw/specifications)

对单条跨机路径的大消息稳态传输，可先用 `端到端有效带宽 ≤ min(发送侧 GPU↔NIC 路径能力, 网络路径能力, 接收侧 NIC↔GPU 路径能力)` 建立瓶颈上界。下面均为理论分析例子，不是服务器实测，假定两端相同、各路径独立且无争用：

| 两端各自的限制与网络配置 | 初步判断 |
| --- | --- |
| PCIe 4.0 ×16 + 单口 200G IB | 31.5 与 25 GB/s 比较，网络标称上限更低 |
| PCIe 4.0 ×16 + 单口 400G IB | 31.5 与 50 GB/s 比较，PCIe 标称上限更低 |
| PCIe 5.0 ×16 + 单口 400G IB | 63 与 50 GB/s 比较，网络标称上限更低 |

两端各经过一次 PCIe 不意味着必须把 PCIe 带宽再除以 2：独立链路可以分块流水。实际值还会受到读写方向、事务效率、拓扑、软件以及多卡共享影响；小消息则可能首先受固定延迟限制。若 8 张 GPU 共享一个 400G 出口，该端口的单向总带宽量级是 50 GB/s，而不是每张 GPU 各有 50 GB/s；多端口/多网卡部署是否能聚合，要看实际独立资源及通信库使用方式。
