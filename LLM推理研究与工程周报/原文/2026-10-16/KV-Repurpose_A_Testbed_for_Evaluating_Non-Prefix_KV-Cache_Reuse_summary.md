# KV-Repurpose: A Testbed for Evaluating Non-Prefix KV-Cache Reuse

## 论文信息
- **作者**：Taiga Ikeda、Daisuke Miyashita、Jun Deguchi（Kioxia）。
- **年份**：2026，v1提交2026-10-09 06:17:10 UTC。
- **来源**：[原文](https://arxiv.org/abs/2610.13060v1)；[代码](https://github.com/taiga333/eval-kv-repurpose)。
- 11页PDF已用PyMuPDF提取；性能图另渲染核查。本笔记均为作者结果，本报没有独立真机复现。

本地原文：[PDF](2610.13060v1.pdf)、[提取文本](2610.13060v1.txt)；返回[所属周报](../../LLM推理研究与工程周报_2026-10-16.md)。

## 研究背景与动机
精确前缀缓存不能复用出现在不同system prompt、会话历史或timestamp之后的同一文档。扩大缓存也不能消除prefix-dependent副本重复。

非前缀复用必须同时评估质量和系统成本：同一段文字在不同前置内容下的KV不一定相同，仅修位置不能恢复原来的跨段attention依赖。

## 主要贡献
构建vLLM研究testbed，整合分段调度、prompt构建、容量/LRU、伪检索与benchmark。并非首创PIC，也未提出最强质量恢复算法。

## 方法论
分隔符划分文档，每段独立查缓存，前段miss仍可后段hit。key未旋转存储，复用时按新位置RoPE；不重算对新前置prefix的attention。使用无用户私有前缀的专门请求生成共享文档KV，降低跨用户内容混入风险。

## 实验结果
- 单H200、GPT-OSS-120B、NVMe SSD；vLLM0.20.0+patch、LMCache0.4.7、GuideLLM0.6.0+patch、Python3.12。SSD型号、weight/activation/KV dtype未充分披露。
- 2,500条Zipf RAG式请求、8k—128k文档、30GB外存cache；20%/50%固定timestamp。分段hit63.9%，prefix3.3%/16.2%；prefix即使1TB仅17.9%/47.3%。
- Fig4为0.2/0.4req/s、Poisson到达，P50/P95 TTFT曲线；作者文档TTFT定义首个reasoning token。Fig5每context重复100次并扫请求率，含首次cache generation，不估造曲线上精确数字。
- QASPER F1重算/复用0.42/0.42；HotpotQA0.71/0.60、2Wiki0.80/0.50、MuSiQue0.61/0.40。LongBench Pro均值0.45/0.43，3次均值。
- TPOT/ITL/P99和明确output-vs-total TPS口径缺失。

## 局限性
只测一个模型和简单位置修复，跨文档推理明显退化。没有高级PIC修复法完整对照，cache/timestamp分布不能视为所有RAG。外存容量效率不等于已分配GPU显存节省；仓库不保证长期维护。

## 核心要点
- exact prefix和近似segment reuse的正确性契约不同。
- 命中率先过任务质量与隔离门槛才有意义。
- 单文档平均近似不代表多跳推理通过。
- TTFT首reasoning/首answer/首SSE必须分清。
- 先做不同前缀、位置、顺序和用户数据的负例，再测吞吐。

