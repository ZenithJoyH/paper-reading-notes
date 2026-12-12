# 论文阅读笔记

记录论文和技术文章的核心方法、实验条件与适用边界。按问题选读可从下表开始，按日期查找可进入[推理研究周报](LLM推理研究与工程周报/README.md)或[国产加速器周报](国产加速器/README.md)。复现前先看[来源与版本](资料来源与版本记录.md)和[待验证事项](阅读回补与验证跟踪.md)。

**准备做实验时先看 [五个推理专题对照与工程验证](推理专题对照与工程验证.md)**。按 KV Cache、投机解码、MoE、通信、调度查方法差异和已有工程案例。

## 按问题查周报里的论文

| 工程问题 | 建议阅读顺序 | 比较重点 |
| --- | --- | --- |
| 如何预测部署容量和延迟？ | [分层 KV 建模](LLM推理研究与工程周报/原文/2026-10-14/Compositional_Performance_Modeling_of_LLM_Inference_Clusters_with_Hierarchical_KV_Caching_summary.md) → [BLIS](LLM推理研究与工程周报/原文/2026-10-16/Simulate_Before_You_Scale_High-Fidelity_LLM_Inference_Planning_Without_GPUs_summary.md) → [InferaSim](LLM推理研究与工程周报/论文笔记/2026-11-06/ROCm_InferaSim_Cut_LLM_Serving_Trial_Costs_and_Deploy_the_Best_Configuration_summary.md) → [配置与缓存受控评测](LLM推理研究与工程周报/论文笔记/2026-11-06/A_Controlled_Experimental_Evaluation_of_Configuration_and_Cache_Architecture_in_LLM_Serving_Engines_summary.md) → [Refit](LLM推理研究与工程周报/论文笔记/2026-12-12/Refit_Model-_and_Workload-Driven_Reconfiguration_of_Cross-Vendor_Clusters_for_Cost-Efficient_LLM_Serving_summary.md) | 对照预测误差、真实时延和资源预算 |
| 长上下文 KV 放哪里？ | [HAWK](LLM推理研究与工程周报/论文笔记/2026-10-23/HAWK_Heterogeneity-Aware_KV_Cache_Transfer_for_Efficient_GPU-NPU_Phase-Disaggregated_LLM_Inference_summary.md) → [UnifiedKV](LLM推理研究与工程周报/论文笔记/2026-12-11/UnifiedKV_Cross-Phase_KV_Pooling_for_Disaggregated_Sparse_LLM_Serving_summary.md) → [MFlashKV](LLM推理研究与工程周报/论文笔记/2026-12-11/MFlashKV_LLM_Model_and_Storage_Infrastructure_Co-Design_for_High-Performance_Sparse_Attention_Serving_summary.md) | 分清传输、跨阶段借用显存与 SSD 预取 |
| 命中率提高后服务一定更快吗？ | [KVCompass](LLM推理研究与工程周报/论文笔记/2026-10-23/KVCompass_A_Discovery_Plane_for_Internet-Scale_Prefix_Cache_Sharing_in_LLM_Serving_summary.md) → [KV-Repurpose](LLM推理研究与工程周报/原文/2026-10-16/KV-Repurpose_A_Testbed_for_Evaluating_Non-Prefix_KV-Cache_Reuse_summary.md) → [突发后恢复](LLM推理研究与工程周报/论文笔记/2026-11-13/Bursts_That_Outlast_Themselves_Persistent_Degradation_in_Prefix-Cached_Agent_Serving_summary.md) → [PressureCache](LLM推理研究与工程周报/论文笔记/2026-12-11/Understanding_the_Effectiveness_and_Limitations_of_Resource-Aware_Routing_in_LLM_Serving_summary.md) | 同时看命中率、路由偏斜、任务质量和完成率 |
| 如何减少 KV 和权重占用？ | [MultiAlloc](LLM推理研究与工程周报/原文/2026-10-16/MultiAlloc_Budget-Aware_Precision_Allocation_for_KV_Cache_Quantization_summary.md) → [SealKV](LLM推理研究与工程周报/论文笔记/2026-12-04/SealKV_Accurate_Low-Bit_KV_Compression_for_Faster_LLM_Inference_summary.md) → [KVSeal](LLM推理研究与工程周报/论文笔记/2026-12-04/KVSeal_Serving_Long-Context_LLMs_with_Losslessly_Compressed_KV_Caches_summary.md) → [MPQ](LLM推理研究与工程周报/论文笔记/2026-12-01/MPQ_A_Message-Passing_View_of_Post-Training_Quantization_summary.md) → [KVCC](LLM推理研究与工程周报/论文笔记/2026-12-12/KVCC_Compiling_KV_Cache_Optimizations_into_Production_Inference_Engines_summary.md) | 按顺序比较低比特 KV、无损压缩、权重量化与 KV 策略编译 |
| 如何判断推测收益与输出回归？ | [Callo](LLM推理研究与工程周报/论文笔记/2026-11-20/Callo_Serving_Cache-Miss_Requests_with_Speculative_Decoding_on_Invalidated_KV_under_Prefill-Decode_Disaggregation_summary.md) → [Cadence](LLM推理研究与工程周报/论文笔记/2026-12-04/Cadence_Regulating_the_Speculation_Externality_in_LLM_Serving_summary.md) → [Exact on Paper](LLM推理研究与工程周报/论文笔记/2026-11-27/Exact_on_Paper_Which_LLM_Serving_Shortcuts_Flip_Graded_Answers_Measured_Against_the_Noise_of_Reordering_the_Same_Requests_summary.md) | 前两篇看投机解码，最后一篇看通用的逐样本质量回归 |
| 如何比较副本、并行和 P/D 分离？ | [双机 GB10](LLM推理研究与工程周报/论文笔记/2026-11-20/Benchmarking_LLM_Inference_on_Desktop-Scale_NVIDIA_Grace_Blackwell_Clusters_summary.md) → [固定资源对照](LLM推理研究与工程周报/论文笔记/2026-11-27/When_Does_Decomposition_Help_Empirical_Study_on_Workload-Architecture_Affinity_in_LLM_Inference_Serving_summary.md) → [Evolving Infra](LLM推理研究与工程周报/论文笔记/2026-11-13/Evolving_Infra_Agent-Adaptive_LLM_Serving_at_Scale_summary.md) → [PipeAxes](LLM推理研究与工程周报/论文笔记/2026-11-27/PipeAxes_Decoupling_Compute_and_Communication_Granularities_for_Pipeline-Parallel_LLM_Serving_summary.md) | 保持资源可比，再看动态角色和流水线调度 |
| 如何调度解码和分配专家？ | [DualPace](LLM推理研究与工程周报/论文笔记/2026-10-30/DualPace_Decoupled_Scheduling_and_Cooperative_GPU-CPU_Decoding_for_LLM_Serving_summary.md) → [IsoMoE](LLM推理研究与工程周报/论文笔记/2026-11-27/IsoMoE_Placement-Invariant_Hybrid_CPU-GPU_MoE_Inference_with_Lossless_12-bit_Experts_summary.md) → [GC-ECO](LLM推理研究与工程周报/论文笔记/2026-12-12/GC-ECO_Breaking_the_Latency_Wall_in_Large-Scale_MoE_Decoding_summary.md) | 比较 CPU/GPU 协作、专家放置与跨卡负载偏斜 |

## 阅读目录

| 论文与技术文章 | 阅读笔记 | 原文 |
| --- | --- | --- |
| TLE-Lite, TLE-Struct, and TLE-Raw（FlagTree 技术文档） | [TLE 三层设计、原语与后端清单、上游 Triton 对照及 MetaX 扩展路径](TLE-Lite_TLE-Struct_and_TLE-Raw_summary.md) | [FlagTree 官方文档](https://docs.flagos.io/projects/FlagTree/en/latest/FlagTree_overview/compilation_architecture/features-tle.html) |
| RadiK: Scalable and Optimized GPU-Parallel Radix Top-K Selection | [中文解读](RadiK_Scalable_and_Optimized_GPU-Parallel_Radix_Top-K_Selection_summary.md) | [arXiv 2501.14336v1](https://arxiv.org/abs/2501.14336v1) |
| LoRA: Low-Rank Adaptation of Large Language Models | [中文解读](LoRA_Low-Rank_Adaptation_of_Large_Language_Models_summary.md) | [arXiv 2106.09685v2](https://arxiv.org/abs/2106.09685v2) |
| Push-Based KV Transfer to Improve TTFT and TPOT for Disaggregated Inference in vLLM | [中文工程解读](Push-Based_KV_Transfer_to_Improve_TTFT_and_TPOT_for_Disaggregated_Inference_in_vLLM_summary.md) | [vLLM 官方博客](https://vllm.ai/blog/2026-10-14-nixl-push-connector) |
| Super-agent 设计探索：迈向更自主的 Agent 系统 | [中文工程解读（含 Dot 对照与人工干预讨论）](Super-agent_设计探索_迈向更自主的_Agent_系统_summary.md) | [DeepSeek 官方文章](https://zhuanlan.zhihu.com/p/2099987320443237060) |
| DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation | [MTP 对照、离线接受长度与线上验证调度](DSpark_Confidence-Scheduled_Speculative_Decoding_with_Semi-Autoregressive_Generation_summary.md) | [arXiv 2607.05147v1](https://arxiv.org/abs/2607.05147v1) |
| DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression | [模型架构分析（含 CED/CSA2 图解、890 B/token 推导、视觉参数与参考实现差异）](DeepSeek-V4.1-Flash_Pushing_the_Limits_of_KV_Cache_Compression_summary.md) | [技术报告](https://arxiv.org/html/2609.19969v1) |
| GLM-5.4: Toward Generalized Coding with Our First Loop Transformer | [模型架构分析（共享层循环、门控更新、双路 KV 与索引复用）](GLM-5.4_Toward_Generalized_Coding_with_Our_First_Loop_Transformer_summary.md) | [Z.ai 官方发布文](https://z.ai/blog/glm-5.4) |
| FlashAttention 全版本演进：v1 → v4，从 IO 感知到算法-硬件协同设计 | [按版本组织的学习笔记（v1 基础、v2 online softmax、v3 异步、Blackwell TMA/TMEM 背景）](FlashAttention_全版本演进_v1_v4_从_IO_感知到算法-硬件协同设计_summary.md) | [技术文章](https://chengenbao.github.io/notes/flashattention/) |
| 昇腾950 NPU架构白皮书 | [950PR 与 950DT 的规格、产品配置与 Prefill 定位](昇腾950_NPU架构白皮书_summary.md) | [华为白皮书](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf) |

## 工程专题

- [模型推理中的 AllReduce 与 All-to-All](模型推理中的_AllReduce_与_All-to-All_summary.md)：TP 部分和规约、MoE EP 的 token 交换、关闭 custom AllReduce 的实际含义，以及 AllGather/ReduceScatter 与实现边界；含 MPI/P2P 测试覆盖、机间 GPU↔网卡↔网络链路、显存 RDMA 直传与主机中转。
- [CUDA Graphs](CUDA_Graphs_summary.md) · 捕获、实例化、重放与分桶，含两轮 LLM decode 的 KV 页表更新及算子捕获边界。[NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)
- [Fused Moe](Fused_Moe_summary.md) · 路由索引、Triton 融合边界及验证建议。[飞书原文](https://jwolpxeehx.feishu.cn/docx/K7FRdL98DoDqiPxJcGpcOhOqnOb)
- [Mistral Large 4：DCP 操作、延迟权衡与多die适用条件](LLM推理研究与工程周报/LLM推理研究与工程周报_2026-10-30.md)：补充日期 2026-11-11，沿用周报第 2 节。
- [vLLM 推理计算与通信库清单](vLLM_推理计算与通信库清单.md)：Attention、GEMM 与量化、MoE、通信、KV Cache 及底层编译工具，初读 2026-10-20，2026-12-01 补固定来源与范围。
- [大模型量化方法与粒度](大模型量化方法与粒度_summary.md)：量化对象、PTQ/QAT、格式、算法，以及 per-channel/per-token/group 的张量例子。
- [GPGPU 与 NPU 架构及矩阵乘法示例](GPGPU_与_NPU_架构及矩阵乘法示例_summary.md)：用同一 2×2 矩阵比较线程指令与脉动阵列；[离线交互演示](assets/gpu-npu-matmul.html)。
- [Sparse MLA 计算原理与 MQA/DSA 关系及优化方向](Sparse_MLA_计算原理_与_MQA_DSA_关系及优化方向_summary.md)：KV 压缩、投影吸收、稀疏选择、融合与版本边界。
- [自适应验证为什么能加速](LLM推理研究与工程周报/LLM推理研究与工程周报_2026-10-16.md) · 第 3 节用每轮输出量和耗时解释接受长度下降时的收益条件。

## 工程周报

| 系列 | 统计截止（北京时间） | 适合查什么 |
| --- | --- | --- |
| [LLM 推理研究与工程周报](LLM推理研究与工程周报/README.md) | 周五 09:30 | 论文、工程对照、复现边界和单篇笔记 |
| [国产 AI 加速器推理生态周报](国产加速器/README.md) | 周五 10:00 | 软件版本、平台适配、性能条件和多机阻塞 |

历史专题可从 [12-11 路由波动、KV 池与休眠恢复](LLM推理研究与工程周报/LLM推理研究与工程周报_2026-12-11.md)、[12-04 推测调度、两种 KV 压缩与 75 秒补查](LLM推理研究与工程周报/LLM推理研究与工程周报_2026-12-04.md)进入。

## 持续阅读与更新方式

每篇论文或文章的总结 Markdown 随阅读和对话持续完善。首次总结之后，围绕该文的追问、推导、例子、实现细节、方案比较及纠错，都应同步整合到原有总结中，无需另行要求更新。新增内容融入相关章节，保留已有有效内容，并区分原文结论、补充解释与尚待验证的推断。

除非明确要求仅讨论或暂不写入，agent 应在回答的同时完成笔记更新，并给出更新文件的链接。具体执行约定见 [AGENTS.md](AGENTS.md)。

## 文档盘点与维护

- [2026-12-12 全量盘点与优化清单](项目全量盘点与优化清单_2026-12-12.md) · 含 12-13 实施结果和待取证事项。
- [2026-12-01 项目文档盘点与缺口清单](项目文档盘点与缺口清单_2026-12-01.md)：保留原有 47 份 Markdown 的盘点，并登记本次修复结果与来源仍待公开的事项。
- [资料来源与版本记录](资料来源与版本记录.md)：固定 commit/revision、模型元数据与历史快照边界。
- [阅读回补与验证跟踪](阅读回补与验证跟踪.md)：归档修复、来源待核与跨期验证状态。
- [12-12 双窗口回查与三篇补读](LLM推理研究与工程周报/历史检索窗口补查_2026-12-12.md)，附[采集脚本](scripts/arxiv_weekly.py)和[离线测试](scripts/test_arxiv_weekly.py)。
- [历史检索窗口补查](LLM推理研究与工程周报/历史检索窗口补查_2026-12-01.md)：精确窗口、补回条目、排除理由与迁移衔接。
- [离线检查脚本](scripts/check_documents.py)与[回归用例](scripts/test_check_documents.py)已在 Python 3.9 和 3.15 验证。默认检查至各系列已有的最后一期。若要发现末期整期缺失，给出应交付到的北京时间日期，如下例。

```bash
python3 scripts/check_documents.py
python3 scripts/check_documents.py --through 2026-12-12
python3 -m unittest discover -s scripts
```

离线检查覆盖 Markdown 内联链接、索引可达性、周报与笔记互链、期次与截止时间、国产周报完成标记、提示词哈希、arXiv 分页计数与版本差集。不向外部网站发请求。

- 新增的滚动链接会出现在 `unrecorded_rolling_urls`。按[版本记录](资料来源与版本记录.md)核对链接和出处，再登记固定版本或访问日期。
- 两份相邻项目独立维护。整份仓库不在本机时，`unavailable_sibling_files` 提示无法验证。仓库存在但文件丢失时报告断链。未登记的工程记录见 `unrecorded_engineering_files`，内容变化见 `changed_engineering_files`。提示项需人工比对，并不自动否定已有结论。

## 历史对话回补核对（2026-12-01）

本次针对量化、GPU/NPU、Sparse MLA、Fused MoE、FlashAttention、GLM-5.4 与 DeepSeek-V4.1 七个聊天定向核对。Sparse MLA 的全部 13 个回合、FlashAttention 的全部 11 个回合已补查；不是对全部历史聊天和实验的全量复验。量化、GPU/NPU 和 Sparse MLA 已形成项目内专题，已有 GLM 与 DeepSeek 追问解释继续保留在原笔记中。Fused MoE、Sparse MLA 的云端正文已只读核对。

历史窗口另补回 MPQ 单篇论文及 MiniMax-M3.1-Flash 工程记录；源版本、访问恢复与后续验证状态集中在[持续跟踪表](阅读回补与验证跟踪.md)，此前 11-09 的核对记录保留为历史快照。

## 历史对话回补核对（2026-11-09）

已检查项目内 13 份总结，并对照可读取的“LoRA论文解读”“解释 LoRA 是什么”“Radix Select论文解读”“解读知乎文章”“分析知乎文章”“筛选LLM推理工程新进展”共 6 个相关聊天的 30 个回合，包括已归档聊天。本次核对关注讨论内容是否落入笔记，不代表重新验证全部历史实验或覆盖不可读取的聊天。

| 对应笔记 | 核对结果 |
| --- | --- |
| [LoRA](LoRA_Low-Rank_Adaptation_of_Large_Language_Models_summary.md) | 补入秩的数值例子、右下角 6／7 的约束、提高秩后的形状与参数代价、LoRA 与后训练及 SFT／DPO／强化学习的 SQL 教学对照 |
| [Super-agent](Super-agent_设计探索_迈向更自主的_Agent_系统_summary.md) | 补入常驻 Router、多个渠道与订阅直通、任务／Thread／Session 的关系、Router 三层上下文与未披露的压缩策略；另补已讨论的原型授权和状态管理细节 |
| [Push-Based KV Transfer](Push-Based_KV_Transfer_to_Improve_TTFT_and_TPOT_for_Disaggregated_Inference_in_vLLM_summary.md) | 补全 QPS、客户端并发、max-num-seqs 的区别及 8 请求／秒×2 秒≈16 个在途请求的稳态例子 |
| [RadiK](RadiK_Scalable_and_Optimized_GPU-Parallel_Radix_Top-K_Selection_summary.md) | 追问已收录：局部排名与重复值、24→7 次全局原子更新、10→2 次位置申请、两倍缓冲容量、共享内存竞争与硬件边界；未重复添加 |
| [分层 KV 缓存性能建模](LLM推理研究与工程周报/原文/2026-10-14/Compositional_Performance_Modeling_of_LLM_Inference_Clusters_with_Hierarchical_KV_Caching_summary.md)、[KV-Repurpose](LLM推理研究与工程周报/原文/2026-10-16/KV-Repurpose_A_Testbed_for_Evaluating_Non-Prefix_KV-Cache_Reuse_summary.md)、[BLIS](LLM推理研究与工程周报/原文/2026-10-16/Simulate_Before_You_Scale_High-Fidelity_LLM_Inference_Planning_Without_GPUs_summary.md)、[MultiAlloc](LLM推理研究与工程周报/原文/2026-10-16/MultiAlloc_Budget-Aware_Precision_Allocation_for_KV_Cache_Quantization_summary.md) | 已检查，未在上述可读取聊天中发现这些论文另有未入档的追问解释 |
| [HAWK](LLM推理研究与工程周报/论文笔记/2026-10-23/HAWK_Heterogeneity-Aware_KV_Cache_Transfer_for_Efficient_GPU-NPU_Phase-Disaggregated_LLM_Inference_summary.md)、[KVCompass](LLM推理研究与工程周报/论文笔记/2026-10-23/KVCompass_A_Discovery_Plane_for_Internet-Scale_Prefix_Cache_Sharing_in_LLM_Serving_summary.md)、[DualPace](LLM推理研究与工程周报/论文笔记/2026-10-30/DualPace_Decoupled_Scheduling_and_Cooperative_GPU-CPU_Decoding_for_LLM_Serving_summary.md)、[配置与缓存评测](LLM推理研究与工程周报/论文笔记/2026-11-06/A_Controlled_Experimental_Evaluation_of_Configuration_and_Cache_Architecture_in_LLM_Serving_Engines_summary.md)、[InferaSim](LLM推理研究与工程周报/论文笔记/2026-11-06/ROCm_InferaSim_Cut_LLM_Serving_Trial_Costs_and_Deploy_the_Best_Configuration_summary.md) | 已检查，相关聊天只有周报生成与结果汇总，未发现额外追问遗漏 |

另将“自适应验证究竟省什么、为何接受长度下降仍可加速”的流程和 3.4／10ms 与 3.1／7ms 教学例子补入 [2026-10-16 周报第 3 节](LLM推理研究与工程周报/LLM推理研究与工程周报_2026-10-16.md)。该文章已有周报解读，沿用原位置；教学计算与作者实测分别标注。

## RadiK 笔记内容

- 基数选择如何逐轮定位第 k 大的边界，再筛出 top-k。
- 分层原子操作如何减少全局更新与跨线程块竞争。
- 聚合写回如何一次申请连续输出空间，以及缓冲区容量的设计。
- 共享内存原子操作的访问成本、竞争范围和硬件差异。
- 批量任务调度、地址对齐、自适应缩放与性能实验。

笔记中的教学例子用于说明机制，与论文实测数据分别标注。论文原文的权利归其作者及相应权利人所有。
