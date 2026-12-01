# Compositional Performance Modeling of LLM Inference Clusters with Hierarchical KV Caching

## 论文信息
- **作者**：Ruiyang Ma、Sheng Qi、DaiKang Kuang、Teng Ma、Guojie Luo。
- **年份**：2026；v1提交2026-10-11。
- **来源**：[arXiv 2610.15366v1](https://arxiv.org/abs/2610.15366v1)；[全文](https://arxiv.org/html/2610.15366v1)。
- PDF已下载，用PyMuPDF提取7页全文并与HTML表格交叉核对。作者实现仓库、SGLang固定版本/提交未找到。本笔记中的实验均为作者公开结果，本报未做独立真机复现。

本地原文：[PDF](2610.15366v1.pdf)、[提取文本](2610.15366v1.txt)；返回[所属周报](../../LLM推理研究与工程周报_2026-10-14.md)。

## 研究背景与动机

分层KV缓存和P/D分离使集群设计不能只按算子成本或NIC带宽估算。前缀存在于host并不代表设备能立即计算：还需要目的容量、传输完成和计算队列可用。路由、缓存容量、保留时间与共享传输资源共同决定请求时延。

对于异构测试，最有用的是校准方法和缓存不变量。不同平台的设备计算、图bucket、KV布局和互联路径需要各自profile，不能把L20Z的拟合参数直接移植。

## 主要贡献

将本地服务成本、策略与可执行条件分开，用离散事件组合compute/transfer profiles与KV副本状态、容量和队列。先校准1P1D，再验证同类worker扩展至3P1D。报告同时比较命中/未计算tokens、时延和KV占用，防止“命中更高＝端到端更快”的误判。

## 方法论

KV转移遵守：发送前预留目的容量；使用/传输期间保护源副本；完成后目的副本才可见。共享副本只计一次实际占用。

Prefill区分当前执行tokens与已缓存上下文；后者仍有attention成本。Decode按CUDA Graph bucket建模固定padding成本与聚合上下文成本，并校准设备time到客户端TPOT的映射。Transfer按payload拟合启动加传输成本，H2D/D2H分开；P/D交接计入软件协调，有效服务速率不能等同NIC带宽。多源对共享D的速率分配假设需真机验证。

## 实验结果

- RDMA连接NVIDIA L20Z；每worker 2 GPU、TP2；1P1D共4 GPU、3P1D共8 GPU（按worker×2推得，主机映射未明确）。Qwen3-8B/32B；BF16 KV，权重精度未明确。
- 每worker设备KV 262144 tokens，每P host KV 524352；page64、prefill chunk4096、每worker running request上限32；D缓存与L3关闭。
- QASPER平均5449.8/128 tokens，SQuAD226/128，Coding13325.4/650.4。QA请求率8B=1/2、32B=0.5/1 req/s；Coding8B=0.25/0.5、32B=0.125/0.25，3P1D另加1/0.5。
- 作者预测E2E MAPE：QA1.34%、Coding6.36%；适配LLMServingSim的Coding15.21%。这是预测误差，不是降低推理时延。
- **作者实测**：3P1D Coding，8B0.5 req/s、32B0.25 req/s；session affinity较RR少计算48.2%/46.1%未缓存输入，平均E2E却变化+0.44%/+1.32%，每策略从空缓存只测一次。
- **仅模拟**：60s TTL较LRU，时间加权KV slots占用下降86.9%/92.9%，mean TTFT增加7.4%/3.8%。allocated GPU memory不变。
- CPU simulation平均周转15.33×，真实replay含arrival gaps，启动/校准不计；不是GPU提速。Intel Xeon具体SKU未披露，Python3.11。
- 原文披露TTFT MAE与TPOT MAPE；未给汇总P99/总tokens/s。吞吐图是5秒窗口output tokens/s时间序列，不估造单个峰值结论。

## 局限性

验证覆盖同类硬件、两个模型和1P1D/3P1D；L3未实测。Coding数据参与机制开发，32B prefill部分使用已看过的开发数据；KV pool扩大后decode重校准。基线修过capacity/cache处理与admission，比较是整个配置，不能单独归因某个机制。作者代码与固定系统版本缺失，精确复现受限。均值误差不能代表P99、跨卡性能或故障恢复可预测。

## 核心要点

- 测命中率时同时记录实际执行tokens、TTFT、E2E、吞吐与KV占用。
- 分清“副本存在”“目的空间已预留”和“数据已经可用”。
- 用有效交接成本替代标称网络速率，并保留多源竞争。
- 图bucket与缓存池变化可能使旧profile失效。
- TTL占用节省是模拟结果，尚需目标平台的独立真机验证。

