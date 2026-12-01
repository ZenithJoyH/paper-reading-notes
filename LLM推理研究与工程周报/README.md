# LLM推理研究与工程周报

完整周报默认保存为 `LLM推理研究与工程周报_YYYY-MM-DD.md`，日期按用户Asia/Shanghai日历，保留历史期次。目标是用户Mac上的本目录；远程环境同名路径不能当作本地保存成功。

生成下期前读取历史周报的“后续去重索引”。只在新版本、实现、重要复现或性能/正确性证据出现时重报旧工作；索引抓取时间不等于发布日期。正文中文，通常精选3至5项，无重要进展不凑数。聚焦推理方法、测试、兼容性与性能分析，与国产AI加速器生态动态区分。

作者声明、作者公开实测、独立实测、模拟与建议必须分别标注。保留硬件卡数、模型精度、长度、并发/请求率、软件/提交、基线及披露指标，缺失标明，不造数、不跨条件直接比较。保存后回读确认，再向用户报告路径。本目录不代表已创建定时任务。


## 历史期次

- [2026-10-14：双向 KV 传输与分层缓存性能建模](LLM推理研究与工程周报_2026-10-14.md)；论文笔记：[分层 KV 缓存性能建模](原文/2026-10-14/2610.15366v1_summary.md)。

- [2026-10-16：Push KV、推测验证与调度评测](LLM推理研究与工程周报_2026-10-16.md)；论文笔记：[BLIS](原文/2026-10-16/2610.14255v1_summary.md)、[KV-Repurpose](原文/2026-10-16/2610.13060v1_summary.md)、[MultiAlloc（备选）](原文/2026-10-16/2610.18642v1_summary.md)。2026-11-09 回补自适应验证的历史追问与教学例子；QPS／并发补充见 [Push 专篇](../Push-Based_KV_Transfer_to_Improve_TTFT_and_TPOT_for_Disaggregated_Inference_in_vLLM_summary.md)。

- [2026-10-23：异构KV传输、量化执行、弹性EP与缓存路由](LLM推理研究与工程周报_2026-10-23.md)；论文笔记：[HAWK](论文笔记/2026-10-23/HAWK_summary.md)、[KVCompass](论文笔记/2026-10-23/KVCompass_summary.md)。

- [2026-10-30：KV生命周期、DCP组合、CPU协同解码与64卡评测](LLM推理研究与工程周报_2026-10-30.md)；论文笔记：[DualPace](论文笔记/2026-10-30/DualPace_summary.md)。

- [2026-11-06：缓存组合一致性、配置受控评测与预测筛选](LLM推理研究与工程周报_2026-11-06.md)；论文笔记：[配置与缓存评测](论文笔记/2026-11-06/ConfigCacheEval_summary.md)、[InferaSim](论文笔记/2026-11-06/InferaSim_summary.md)。

- [2026-11-13：突发后的缓存恢复、昇腾 PCP 正确性与跨节点推理](LLM推理研究与工程周报_2026-11-13.md)。论文笔记：[前缀缓存持续退化](论文笔记/2026-11-13/Bursts_That_Outlast_Themselves_Persistent_Degradation_in_Prefix-Cached_Agent_Serving_summary.md)、[Evolving Infra](论文笔记/2026-11-13/Evolving_Infra_Agent-Adaptive_LLM_Serving_at_Scale_summary.md)。

- [2026-11-20：默认缓存升级、双机部署对照、MonoKernel 与失效 KV 推测](LLM推理研究与工程周报_2026-11-20.md)。论文笔记：[双机 GB10 推理评测](论文笔记/2026-11-20/Benchmarking_LLM_Inference_on_Desktop-Scale_NVIDIA_Grace_Blackwell_Clusters_summary.md)、[Callo](论文笔记/2026-11-20/Callo_Serving_Cache-Miss_Requests_with_Speculative_Decoding_on_Invalidated_KV_under_Prefill-Decode_Disaggregation_summary.md)。

- [2026-11-27：逐样本质量回归、固定资源拓扑、NVMe KV 池与异构流水](LLM推理研究与工程周报_2026-11-27.md)。论文笔记：[Exact on Paper](论文笔记/2026-11-27/Exact_on_Paper_Which_LLM_Serving_Shortcuts_Flip_Graded_Answers_Measured_Against_the_Noise_of_Reordering_the_Same_Requests_summary.md)、[架构与负载对照](论文笔记/2026-11-27/When_Does_Decomposition_Help_Empirical_Study_on_Workload-Architecture_Affinity_in_LLM_Inference_Serving_summary.md)、[PipeAxes](论文笔记/2026-11-27/PipeAxes_Decoupling_Compute_and_Communication_Granularities_for_Pipeline-Parallel_LLM_Serving_summary.md)、[IsoMoE](论文笔记/2026-11-27/IsoMoE_Placement-Invariant_Hybrid_CPU-GPU_MoE_Inference_with_Lossless_12-bit_Experts_summary.md)。
