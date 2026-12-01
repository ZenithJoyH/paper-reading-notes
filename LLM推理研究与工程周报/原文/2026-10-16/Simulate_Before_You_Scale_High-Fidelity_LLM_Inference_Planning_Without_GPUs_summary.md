# Simulate Before You Scale: High-Fidelity LLM Inference Planning Without GPUs

## 论文信息
- **作者**：Dipanwita Guhathakurta、Mert Toslali等，IBM Research。
- **年份**：2026；v1提交2026-10-09 19:19:58 UTC，即北京时间10-10 03:19:58。
- **来源**：[论文](https://arxiv.org/abs/2610.14255v1)；[代码v0.9.2](https://github.com/inference-sim/inference-sim/releases/tag/v0.9.2)，commit cc395403467a8556b36794e6610b599c8e74b2da。
- 34页PDF已提取，重点核对实验、局限及附录G/I/J。没有独立真机复现。

本地原文：[PDF](2610.14255v1.pdf)、[提取文本](2610.14255v1.txt)；返回[所属周报](../../LLM推理研究与工程周报_2026-10-16.md)。

## 研究背景与动机
路由、准入、KV容量、连续批处理和到达过程耦合。更高命中可能导致热点，太迟丢弃可能让关键请求排长队。逐个真机搜索参数成本高。

目标是先用CPU模拟筛选，然后保留真机验证，尤其不能将“无需每模型profile”误读成无需任何拟合或适用于任意异构平台。

## 主要贡献
BLIS用解析基础项加全局拟合系数预测step时延，确定性离散事件还原准入/路由/调度/KV/抢占。15个H100拟合实验与36个验证实验模型分离。提出并真机验证准入和flow-control策略，公开收益与反例。

## 方法论
模拟集群控制面与引擎内部队列，按定期刷新状态作决策，因此存在观测滞后。参数搜索同时考虑TP、实例数、batch/chunk、路由、准入。probabilistic admitter逐渐丢弃低优先级流量；soft ceiling对低优先band节流。两者不能只按关键请求时延排名，还要记录拒绝率、公平性与所有tier完成率。

## 实验结果
- 准确性实验：vLLM0.15.1/V1、FP16；H10080GB/A10080GB SXM、L40S48GB，TP1/2/4/8；6模型dense/MoE；4—20rps，平均10.4k请求，4类input/output约550/250、570/250、750/250、1030/1450。
- median E2E MAPE6.7%；E2E P90/P99预测误差7.5%/9.2%；reasoning E2E25%。模拟周转约200×，不是GPU提速。
- 搜索验证另外使用vLLM0.22.1/BF16。Llama2-70B，5rps、5000请求、566/247 tokens，TP4单实例4H100、maxseq64：mean TTFT预测46ms、实测96ms，≤300ms SLO通过。
- Qwen3-14B、4H100，2k/128、30% critical/70% sheddable：critical TTFT P90最高-82%，shed率+6.8个百分点、throughput-14%。具体rps、policy实验精度和固定llm-d commit未逐一披露。
- Qwen3-14B、2H100 TP1实例，reasoning1k/1.5k：0.7rps soft ceiling使E2E P50-48%；1.2rps却TTFT+88%、E2E+30%，TPOT-32%。不能只看单一指标。
- 初次读取时 soft-ceiling 路径因工具 INVALID_ARGUMENT 未能核对。2026-12-01 已读取[固定目录说明](https://github.com/llm-d/llm-d-router/blob/51d09ec16ba7ee0110aff0cb3b4e7f7849872021/pkg/epp/framework/plugins/flowcontrol/usagelimits/softreflectiveceiling/README.md)：实现可访问，限制的是 dispatch 而非 admission，请求仍可留在队列；本次没有运行策略或验证论文收益。

## 局限性
准确性主要单实例，跨机绝对误差未验证。通信缺拓扑、争用与抖动；EP all-to-all、PP/P-D、推测、MLA/SSM、国产硬件覆盖不足。Vidur等基线适用范围/抽样/输入转换不同，不能把全部差异归于模型优劣。版本调度语义漂移会让旧系数失效。

## 核心要点
- 先筛候选，再同trace真机验证排序。
- 预测误差不等于推理性能改善。
- critical latency改善必须同时列拒绝/吞吐代价。
- 低负载和过载退化必须纳入护栏。
- NVIDIA通用性证据不能当国产多机容量结论。

