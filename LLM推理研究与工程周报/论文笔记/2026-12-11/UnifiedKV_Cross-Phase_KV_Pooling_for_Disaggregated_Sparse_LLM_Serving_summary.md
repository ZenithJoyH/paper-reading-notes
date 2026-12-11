# UnifiedKV: Cross-Phase KV Pooling for Disaggregated Sparse LLM Serving

## 论文信息

- 作者：Jiazhi Mi、Zicong Hong、Jian Lin、Ye Yang、Jiawei You、Haodong Wang、Yi Xiong、Qianli Liu、Yangjia Hu、Bochao Wang、Song Guo。
- arXiv 2612.15197v1，2026-12-09 15:54:29 UTC，北京时间12-09 23:54:29；核对日期2026-12-11。
- [版本页](https://arxiv.org/abs/2612.15197v1) · [在线全文](https://arxiv.org/html/2612.15197v1)。本轮未定位作者完整实现、镜像、原始回放包或固定commit；论文基于vLLM0.25.0。
- 证据：作者真机测量，另有“无限HBM”理想参照；后者不是实际硬件能力。本轮未运行或独立复现。

## 研究背景与动机

稀疏attention每一步只读取少量KV，但未来步骤可能选到任意历史位置，因此不能随意删除未选中的KV。MLA在TP下还可能复制latent KV。于是decode显存先饱和，而prefill GPU上存在空闲、可淘汰前缀和等待交接的数据。

UnifiedKV把prefill HBM作为decode冷KV的另一层存储：P/D计算仍分离，存储跨阶段共享。关键条件是对应P/D GPU处于同一NVLink域；这是具体的拓扑和通信能力约束，不是任意RDMA机器都能直接实现的内存池。

## 主要贡献

把每层页表、容量感知路由、冷热页与token双粒度缓存、远程读取和局部attention重叠结合起来。论文不仅对比DP8和DRAM offload，还保留同PP2×TP4拓扑、关闭池化的基线，以分离拓扑与存储设计的影响。

## 方法论

### 分层分配与释放

每层稀疏选择不同。一个逻辑block在某层是热页、其他层是冷页时，跨层绑定的物理分配无法随着局部迁移回收。论文背景例子中迁移40%页只释放7.6%物理块。方案改为每层独立页表和分配，页交换时重用既有空间、交换映射；GPU保留持久页表，每步只增量同步变更。这里的释放是可复用KV池容量，不能直接当成进程总显存下降。

### 调度同时看计算和显存承诺

P侧冷KV是长期占用，prefill有突发工作集；只看队列长度可能把请求送入没有足够显存的实例。scheduler把实时占用和在途承诺纳入headroom。3P2D时，长复用前缀、短新增tail的请求更偏显存消耗，可在共享P繁忙或空间不足时路由到独立P，但不能把全部高复用请求一律转走，否则只是把队列挪到另一处。

### 双粒度缓存与通信重叠

整页promotion减少页表规模，token级miss fetch避免只需要几个token却搬整页。热度指数衰减α=0.7，新页热度至少为被替换页1.5倍才promotion，每请求每层每步最多4次交换；另设约1024-entry token buffer保留冷页中的近期token。

选出的KV分成本地和远程两组：本地partial attention与D侧pull kernel并行，远程完成后计算另一部分，再用softmax归一化统计合并。教学表达为：

`T_attention ≈ T_select + max(T_local, T_fetch) + T_remote + T_merge`。

因此“读取被隐藏”仍有远程attention、merge和同步开销。TP rank都需要同样的MLA miss时，NVLink Switch硬件multicast避免P侧被重复unicast读；coalescing与多buffer流水缓解零散读。D侧执行pull避免抢占P的计算资源。上述实现不能直接假设在PCIe、MetaXLink或NPU互连上等价可用。

## 实验结果

主测试4节点、32×H20-3e，每卡141GiB HBM3e，每节点8卡NVLink、2.2TiB DRAM和8个RoCE NIC。2P2D，P/D各16卡；全部基于vLLM0.25.0，共享2.4TB RDMA MooncakeStore前缀池。完整CUDA/驱动/库commit和NIC速率未核得。

| 模型 | 权重 / KV | 推测 | 平均输入 / 输出 |
| --- | --- | --- | --- |
| DeepSeek-V3.2 | FP8 / FP8 | MTP k=1 | 135K / 1.2K |
| GLM-5.1 | FP8 / FP8 | MTP k=1 | 149K / 1.2K |
| Mistral-Large-4 | NVFP4 / FP8 | DSpark k=3 | 512K / 2.3K |

AgentX/InferenceX v3匿名Claude Code生产轨迹，经筛除短请求和sub-agent、截断模型窗口后，用AIPerf闭环回放；前缀复用>94%，每个固定并发点运行30分钟。该筛选专门面向长上下文池，不能推到普通短聊天。请求率随闭环完成速度变化，不能当固定QPS。本文配置有推测，但本轮未核得逐请求自然接受率日志。

主指标是同时满足TTFT与ITL SLO的请求贡献的**输出goodput**。默认ITL≤25ms，前两模型TTFT≤15s，Mistral≤30s。它既不是全部输出tok/s，也不是含缓存输入的总tok/s。

| 同32卡资源比较 | 作者结果 |
| --- | --- |
| 对纯HBM vLLM-DP8 | 峰值goodput 1.49–1.77× |
| 对HiSparse | 1.51–1.70×；HiSparse另有每rank64GiB host池 |
| 对同拓扑但不池化的vLLM-TP4 | 1.62–2.22× |
| GLM更严SLO：18.75ms ITL、11.25s TTFT | 对HiSparse 5.30×，但对该条件最强基线仅1.24× |

来源：[全文§6](https://arxiv.org/html/2612.15197v1#S6)。各系统峰值发生在各自并发点，不能写成同batch倍率。主配置把12%热页留D，88%冷页放P；这是布局比例，不是整体显存降低88%。

GLM149K、并发40消融中，78层传输时间从HiSparse的1.83ms降到P空闲时1.04ms、P并发计算时1.21ms，分别下降43%/34%；这只是传输路径。提高热页比例12%→40%可把miss6.0%降至1.2%，却减少可容纳并发，说明命中率并非唯一优化目标。

另一个**40卡3P2D**实验，Mistral512K、并发32，容量感知调度相对相同engine默认路由提高goodput15.6%–26.5%，P90 TTFT96→51s。不能混入32卡主实验。文中部分P99为rank显存采样而非请求P99；未提取完整每点请求P99/TPOT/总吞吐表，不能补造。

## 局限性

- 需要P/D配对共享高速NVLink域，且收益依赖hardware multicast、页粒度和局部性；改变拓扑需先测实路由。
- P显存借给D后必须处理prefill突发及已承诺分配；池化并不消灭资源竞争。
- 没有核得完整作者artifact；约55K行实现的论文描述不等于可安装插件。
- 主结果为筛选后的长前缀闭环轨迹；未给出国产平台、真实故障恢复、跨日长稳或独立复现证据。
- 拆分attention后需另验浮点归约、最终token和逐样本质量，不可仅凭“KV值相同”验收。

## 核心要点与异构推理启发

- 先判断瓶颈是KV容量还是带宽，再讨论池化；短输入4k/1k未必受益。
- 最小对照保留相同卡数、PP/TP和相同池预算；分别报告同batch与各自容量上限。
- 建议记录每层实际bytes、可回收页、in-flight承诺、P→D等待、远程miss和完整attention时延；测试取消、回收、页交换、graph replay和通信异常。均为建议，未执行。

回到[本期周报](../../LLM推理研究与工程周报_2026-12-11.md)。
