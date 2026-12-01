# Benchmarking LLM Inference on Desktop-Scale NVIDIA Grace Blackwell Clusters

## 论文信息

- 作者：Kevin Bhimani、Christian Escobar、Daniel Mihovch、Rudolf Eigenmann、Sunita Chandrasekaran，University of Delaware。
- arXiv:2611.20289v1；提交 2026-11-15 22:37:14 UTC，北京时间 11-16 06:37:14。当前核读为预印本，不推断已同行评审。
- [版本记录](https://arxiv.org/abs/2611.20289) · [在线全文](https://arxiv.org/html/2611.20289v1) · [在线 PDF](https://arxiv.org/pdf/2611.20289v1) · [作者代码与数据](https://github.com/kevinhbhimani/dgx-spark-llm-serving-benchmark)。仅在线阅读，未保存原文附件。
- 阅读日期：2026-11-20；关联 [本期周报](../../LLM推理研究与工程周报_2026-11-20.md)。下述实测均是作者实验，本次未复现。

## 研究背景与动机

两台机器能放下更多权重，并不保证任一请求都会更快。TP 拆每层，增加高频集合通信；PP 拆层，单请求需顺序穿过各阶段；双副本各自执行完整模型，以独立批次换吞吐。GB10 使用 CPU/GPU 共享 LPDDR5x，节点间走以太网，其平衡点不能直接沿用 NVLink 数据中心经验。

本文价值是把部署方式与精度、负载、通信路径、SLO 和统计口径放进同一套测量协议。它评估的是给定软件及硬件上的部署行为，不是不同模型能力排名。[正文 II–IV](https://arxiv.org/html/2611.20289v1#S2)

## 主要贡献

作者完成 17 个 checkpoint、47 条部署曲线、846 个纳入分析的窗口，每测量点三次独立服务启动；另保留被排除的记录。公开仓库提供窗口汇总、配置、通信审计和校验 manifest。逐请求及原始功耗采样并未全部公开，须索取，不能称所有原始数据都可直接下载。[作者 artifact 说明](https://github.com/kevinhbhimani/dgx-spark-llm-serving-benchmark)

## 方法机制与指标口径

TP2 让两颗 GPU 同时读取各层权重分片；收益需扣除每层归约成本。PP2 的低并发 decode 依次运行两段，难以靠流水重叠缩短单请求；长 prefill 被分块后则可能让两个阶段重叠。这是理解结果的机制，不是通信占比的实测分解。

闭环客户端在完成后立即补一个请求。输入/输出桶为 128/128、1024/256、4096/256、8192/512，权重 1:1:1:0.5；平均 2670 输入、256 输出。synthetic prompts、greedy、ignore EOS、固定输出、禁用 prefix cache。并发为 1/4/8/16/32/64。

输出吞吐按测量窗口内实际到达的输出 token 计数；时延跟踪窗口内准入的请求直到完成。ITL 是每请求平均间隔再取请求中位数，并非 P99。goodput 同时约束 TTFT≤3 秒和请求平均 ITL≤100/200 ms。预热至少 120 秒，测量至少 600 秒，并确保足够准入请求；三次启动的置信区间不等于大样本普遍保证。[方法 III](https://arxiv.org/html/2611.20289v1#S3)

## 实验条件与结果

| 条件 | 已披露内容 |
| --- | --- |
| 硬件 | 1/2 台 ASUS GX10，每台 1×GB10、128 GB 统一内存；两条直连 200 GbE 链路、四条 RoCEv2 rails |
| 通信 | NCCL 2.31.2；NET/IB 经主机注册缓冲；没有 GPUDirect RDMA |
| 软件 | NGC 26.09；vLLM 0.29.0+5013de39.nv26.9；PyTorch 2.14.0a0 nv26.9；CUDA 13.4；FlashInfer 0.6.18.post1；Ray 2.56.1；驱动 580.178.04 |
| 引擎 | max length 8704、memory utilization 0.8、chunked prefill、CUDA Graph/compile；禁用 FlashInfer autotune，实际 batched-token budget 2048 |
| 模型 | 8B–235B；包含 dense、MoE、混合结构及 BF16/FP8/NVFP4/MXFP4；精度比较可能同时改变 KV dtype 和 kernel |

以 Llama-3.1-8B BF16 权重/BF16 KV 为例，单机/TP2/PP2 的测试范围内峰值**输出**吞吐为 131/218/204 tokens/s；并发 1 ITL 为 72/38/73 ms；最大严格 goodput 为 0.18/0.73/0.32 req/s。三个指标分别取相应条件，不能拼成同一并发点。正文给出更完整逐 checkpoint 表，本笔记不混合不同 dtype 的结果。[表 II、III、VII](https://arxiv.org/html/2611.20289v1)

双副本比较属于**基于真机数据的推算**：假设完全均衡、两节点一致、零路由成本，总并发 c 时取两倍单机 c/2 的吞吐。在 c=64，13 个完整 checkpoint 中 11 个推算副本结果高于 TP2；尚需真实双副本验证。TCP/RDMA 对照跨越不同软件、worker 和布线，支持通信是因素之一，但不是严格单变量因果实验。[V-F、VI、VII](https://arxiv.org/html/2611.20289v1#S5.SS6)

## 复现入口与版本锁定

公开仓库在 11-17 改写提交信息。结果中记录的 `9c14fab3a64d416bb5f58e16324663a9b9a9c0f2` 现对应 `14a151cadbe091dfa79055bfc982c753f8ed645b`；作者称文件树未变。已核对映射入口及固定版本 scripts 目录可访问。当前 README 快照为 `808c89c06cc6801da704f3057f3eb6662282826e`，后续 HEAD 已改 harness，不应混用。

- [论文实验代码版本](https://github.com/kevinhbhimani/dgx-spark-llm-serving-benchmark/tree/14a151cadbe091dfa79055bfc982c753f8ed645b)
- [提交映射](https://github.com/kevinhbhimani/dgx-spark-llm-serving-benchmark/blob/808c89c06cc6801da704f3057f3eb6662282826e/docs/commit-map.txt)
- [固定 README 与数据说明](https://github.com/kevinhbhimani/dgx-spark-llm-serving-benchmark/blob/808c89c06cc6801da704f3057f3eb6662282826e/README.md)

论文镜像 digest 为 `sha256:557747337846eecf34486866f3d992383c6f8af869fdb0e365b5093fcaee02c2`；本次未拉取镜像、运行校验脚本或验证全部数据 hashes。[配置附录](https://arxiv.org/html/2611.20289v1#A2)

## 局限性

双机、单软件栈、合成闭环负载，不能直接外推国产芯片、多机 EP 或开放到达流量。测试到并发 64，峰值不代表饱和点。量化质量未测；部分模型的低精度版本也改变 attention/KV 配置。GPU 能耗不含整机 CPU、网络。P99 TTFT/ITL 与总 tokens/s 没有本文所选示例的完整数列。不存在本次独立复现证据。[作者局限讨论](https://arxiv.org/html/2611.20289v1#S7.SS2)

## 对异构推理测试优化的启发

以下是本笔记的实验建议，不是作者结果：

1. 先固定一个能在单卡运行的 checkpoint，实跑单卡、同总卡数 TP/PP/双副本。副本臂要包含真实路由等待，不能从单卡乘二代替验收。
2. 对每次启动保存实际通信后端和 host staging 路径；“配置了 RDMA”不能替代日志核验。按 decode payload 和 prefill payload 分开测，再解释整模曲线。
3. 建议增加 4k/1k、16k/1k、并发 1/4/64，以及开放请求率、长短混合和多轮前缀复用。核对逐样本质量、未完成请求、错误率与长稳恢复；跨硬件比较同时报告总卡数及每卡指标。

## 核心要点

- 低并发加速与高并发扩容是不同目标。
- 通信协议名字、真实传输路径和设备内存访问能力要分别确认。
- 把独立副本推算、真机实测、跨时期对照分开读；复现要锁定改写后的实验提交。
