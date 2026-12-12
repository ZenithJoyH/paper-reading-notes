# LLM推理研究与工程周报

完整周报默认保存为 `LLM推理研究与工程周报_YYYY-MM-DD.md`，日期按用户Asia/Shanghai日历，保留历史期次。目标是用户Mac上的本目录；远程环境同名路径不能当作本地保存成功。

生成下期前读取历史周报的“后续去重索引”。只在新版本、实现、重要复现或性能/正确性证据出现时重报旧工作；索引抓取时间不等于发布日期。正文中文，通常精选3至5项，无重要进展不凑数。聚焦推理方法、测试、兼容性与性能分析，与国产AI加速器生态动态区分。

作者声明、作者公开实测、独立实测、模拟与建议必须分别标注。保留硬件卡数、模型精度、长度、并发/请求率、软件/提交、基线及披露指标，缺失标明，不造数、不跨条件直接比较。保存后回读确认，再向用户报告路径。

## 调度与产物约定

- 任务“LLM推理研究与工程周报（每期独立聊天）”保留 ID `llm-2`、ACTIVE、每周五北京时间 09:30、原项目与模型设置。2026-12-12 23:59 已加入双窗口回查。见[当前提示词](../automations/llm-2.2026-12-12.prompt.md)、[回读记录](../sources/2026-12-12/automation_update.json)与[12-01 历史提示词](../automations/llm-2.prompt.md)。实际运行成功仍以当期产物为准。
- 统计截止固定为应产出周五 09:30，常规取此前 7 天，延迟执行不移动窗口；期次文件按计划周五日期命名。发现上一期截止与理论起点有差额时单列补查，缺失整期逐期补跑。首次迁移时，2026-12-04 期已补查 11-27 09:28:45—09:30 的 75 秒，详情见该期「75秒迁移空档补查」一节。
- 深读论文必须保留单篇中文 Markdown；从 2026-10-23 起的期次按在线阅读方式，不下载或保存 PDF/TXT。现存早期附件保留。
- 单篇笔记统一采用论文完整标题命名，空格及不适宜标点转为下划线、保留连字符。9 篇历史编号/简称已统一并更新引用；[重命名映射](../sources/2026-12-01/renamed_notes.json)保留旧名称，原 PDF/TXT 不重命名。
- 保存后检查索引、单篇笔记与本地链接，有新来源或工程证据时更新[阅读回补与验证跟踪](../阅读回补与验证跟踪.md)。

## 每期检索与上期回查

1. 在项目根目录运行 `python3 scripts/arxiv_weekly.py --issue YYYY-MM-DD`，使用应产出周五的日期。按北京时间 09:30 划界。脚本分别查本期和上期首次提交，再按更新时间倒序查两周内可见的最新修订。保留标题、版本化 ID、时间、查询和分页数据，见[首次回放](../sources/2026-12-12/arxiv_weekly.json)。这组固定标题查询用于跨期比较，另用摘要、分类、原始仓库与工程博客补查。
2. 从 `sources/期次/arxiv_weekly.json` 读取 windows 和 previous_diff。分通道记录新增 ID、升版、旧版、未再返回和原样重复数，按无版本 ID 跨通道去重，再核新版本的实质变化。重查内容单列“上期回查”，给出原始日期、入选及重要排除理由。未再返回只说明本次检索差异。保留原报告，涉及旧笔记时整合回原文件。
3. 缺基线、分页异常和接口失败均明确记录，不能写成零变化。快照已存在时复用并注明采集时间。失败时核对可用的一手来源并保留待补查窗口。禁止覆盖快照。12-18 首次对照采用 12-12 回放，不能据此重建 12-11 当日的逐条差集。
4. 同步本目录索引、根目录主题表、版本记录及验证跟踪。涉及相邻项目时，只在[专题对照](../推理专题对照与工程验证.md)和跟踪表中登记可回查的实测与边界，当期选题和事实仍以网络一手来源为准。运行 `python3 scripts/check_documents.py` 并回读文件。周五 09:30 时国产周报尚未到期，两份均到期后才用当日的 `--through` 检查。

从 12-18 起，检查器用 `missing_or_unlinked_arxiv_captures` 列出缺少快照或未在本期周报中链接的日期，用 `missing_arxiv_baselines` 提示缺失对照的通道。两项均需在周报明确说明原因与后续补查范围。

## 历史补查

- [2026-12-12 双窗口回查与补读](历史检索窗口补查_2026-12-12.md)。跨厂商重配置 [Refit](论文笔记/2026-12-12/Refit_Model-_and_Workload-Driven_Reconfiguration_of_Cross-Vendor_Clusters_for_Cost-Efficient_LLM_Serving_summary.md)、KV 策略编译 [KVCC](论文笔记/2026-12-12/KVCC_Compiling_KV_Cache_Optimizations_into_Production_Inference_Engines_summary.md)、MoE 解码 [GC-ECO](论文笔记/2026-12-12/GC-ECO_Breaking_the_Latency_Wall_in_Large-Scale_MoE_Decoding_summary.md)。三篇均于 12-10 首次提交。

- [2026-12-01 历史检索窗口补查](历史检索窗口补查_2026-12-01.md)：10-23 的较长空档补回 MPQ 与 MiniMax-M3.1-Flash 官方源码更新；11-13 短空档的查询范围与限制已记录。
- 补读笔记：[MPQ: A Message-Passing View of Post-Training Quantization](论文笔记/2026-12-01/MPQ_A_Message-Passing_View_of_Post-Training_Quantization_summary.md)。原文提交于 10-23，本次是历史回补，不计作 12 月新发表。

## 历史期次

- [2026-12-11：升级契约、路由波动、跨阶段HBM池与SSD协同](LLM推理研究与工程周报_2026-12-11.md)。论文笔记：[PressureCache](论文笔记/2026-12-11/Understanding_the_Effectiveness_and_Limitations_of_Resource-Aware_Routing_in_LLM_Serving_summary.md)、[UnifiedKV](论文笔记/2026-12-11/UnifiedKV_Cross-Phase_KV_Pooling_for_Disaggregated_Sparse_LLM_Serving_summary.md)、[MFlashKV](论文笔记/2026-12-11/MFlashKV_LLM_Model_and_Storage_Infrastructure_Co-Design_for_High-Performance_Sparse_Attention_Serving_summary.md)。另核对SGLang1.0、vLLM0.35、Ascend维护版及sleep工程分析；固定窗口连续，无新增空档。

- [2026-12-04：推测验证预算、逐请求退化与两类KV压缩](LLM推理研究与工程周报_2026-12-04.md)。论文笔记：[Cadence](论文笔记/2026-12-04/Cadence_Regulating_the_Speculation_Externality_in_LLM_Serving_summary.md)、[SealKV](论文笔记/2026-12-04/SealKV_Accurate_Low-Bit_KV_Compression_for_Faster_LLM_Inference_summary.md)、[KVSeal](论文笔记/2026-12-04/KVSeal_Serving_Long-Context_LLMs_with_Losslessly_Compressed_KV_Caches_summary.md)。首次采用固定周五09:30截止，另完成上期75秒空档的有边界补查；记录见本期正文。

- [2026-11-27：逐样本质量回归、固定资源拓扑、NVMe KV 池与异构流水](LLM推理研究与工程周报_2026-11-27.md)。论文笔记：[Exact on Paper](论文笔记/2026-11-27/Exact_on_Paper_Which_LLM_Serving_Shortcuts_Flip_Graded_Answers_Measured_Against_the_Noise_of_Reordering_the_Same_Requests_summary.md)、[架构与负载对照](论文笔记/2026-11-27/When_Does_Decomposition_Help_Empirical_Study_on_Workload-Architecture_Affinity_in_LLM_Inference_Serving_summary.md)、[PipeAxes](论文笔记/2026-11-27/PipeAxes_Decoupling_Compute_and_Communication_Granularities_for_Pipeline-Parallel_LLM_Serving_summary.md)、[IsoMoE](论文笔记/2026-11-27/IsoMoE_Placement-Invariant_Hybrid_CPU-GPU_MoE_Inference_with_Lossless_12-bit_Experts_summary.md)。

- [2026-11-20：默认缓存升级、双机部署对照、MonoKernel 与失效 KV 推测](LLM推理研究与工程周报_2026-11-20.md)。论文笔记：[双机 GB10 推理评测](论文笔记/2026-11-20/Benchmarking_LLM_Inference_on_Desktop-Scale_NVIDIA_Grace_Blackwell_Clusters_summary.md)、[Callo](论文笔记/2026-11-20/Callo_Serving_Cache-Miss_Requests_with_Speculative_Decoding_on_Invalidated_KV_under_Prefill-Decode_Disaggregation_summary.md)。

- [2026-11-13：突发后的缓存恢复、昇腾 PCP 正确性与跨节点推理](LLM推理研究与工程周报_2026-11-13.md)。论文笔记：[前缀缓存持续退化](论文笔记/2026-11-13/Bursts_That_Outlast_Themselves_Persistent_Degradation_in_Prefix-Cached_Agent_Serving_summary.md)、[Evolving Infra](论文笔记/2026-11-13/Evolving_Infra_Agent-Adaptive_LLM_Serving_at_Scale_summary.md)。

- [2026-11-06：缓存组合一致性、配置受控评测与预测筛选](LLM推理研究与工程周报_2026-11-06.md)；论文笔记：[配置与缓存评测](论文笔记/2026-11-06/A_Controlled_Experimental_Evaluation_of_Configuration_and_Cache_Architecture_in_LLM_Serving_Engines_summary.md)、[InferaSim](论文笔记/2026-11-06/ROCm_InferaSim_Cut_LLM_Serving_Trial_Costs_and_Deploy_the_Best_Configuration_summary.md)。

- [2026-10-30：KV生命周期、DCP组合、CPU协同解码与64卡评测](LLM推理研究与工程周报_2026-10-30.md)；论文笔记：[DualPace](论文笔记/2026-10-30/DualPace_Decoupled_Scheduling_and_Cooperative_GPU-CPU_Decoding_for_LLM_Serving_summary.md)。

- [2026-10-23：异构KV传输、量化执行、弹性EP与缓存路由](LLM推理研究与工程周报_2026-10-23.md)；论文笔记：[HAWK](论文笔记/2026-10-23/HAWK_Heterogeneity-Aware_KV_Cache_Transfer_for_Efficient_GPU-NPU_Phase-Disaggregated_LLM_Inference_summary.md)、[KVCompass](论文笔记/2026-10-23/KVCompass_A_Discovery_Plane_for_Internet-Scale_Prefix_Cache_Sharing_in_LLM_Serving_summary.md)。

- [2026-10-16：Push KV、推测验证与调度评测](LLM推理研究与工程周报_2026-10-16.md)；论文笔记：[BLIS](原文/2026-10-16/Simulate_Before_You_Scale_High-Fidelity_LLM_Inference_Planning_Without_GPUs_summary.md)、[KV-Repurpose](原文/2026-10-16/KV-Repurpose_A_Testbed_for_Evaluating_Non-Prefix_KV-Cache_Reuse_summary.md)、[MultiAlloc（备选）](原文/2026-10-16/MultiAlloc_Budget-Aware_Precision_Allocation_for_KV_Cache_Quantization_summary.md)。2026-11-09 回补自适应验证的历史追问与教学例子；QPS／并发补充见 [Push 专篇](../Push-Based_KV_Transfer_to_Improve_TTFT_and_TPOT_for_Disaggregated_Inference_in_vLLM_summary.md)。

- [2026-10-14：双向 KV 传输与分层缓存性能建模](LLM推理研究与工程周报_2026-10-14.md)；论文笔记：[分层 KV 缓存性能建模](原文/2026-10-14/Compositional_Performance_Modeling_of_LLM_Inference_Clusters_with_Hierarchical_KV_Caching_summary.md)。
