# PipeAxes: Decoupling Compute and Communication Granularities for Pipeline-Parallel LLM Serving

## 论文信息

- 作者：Xiaoqiang Guo、Yifan Lin、Yang Liu、Jianan Zhang、Yingqi Peng、Jiamei Lv、Yi Gao、Wei Dong；浙江大学，2026 年预印本。
- arXiv:2611.34615v1，2026-11-25 16:03:12 UTC，北京时间11-26 00:03:12。
- [版本记录](https://arxiv.org/abs/2611.34615) · [在线全文](https://arxiv.org/html/2611.34615v1)。作者报告基于 vLLM v0.23.0、commit `0fc695fc`；2026-12-01 已将基线短 SHA 解析为[0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665](https://github.com/vllm-project/vllm/commit/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665)并确认上游提交可读；这不是作者 PipeAxes 实现。原文仍未给出本次可定位的完整 artifact，不宣称复现环境已齐备。
- 阅读日期：2026-11-27；返回[本期周报](../../LLM推理研究与工程周报_2026-11-27.md)。

## 研究背景与动机

传统 prefill chunk size 同时控制计算宽度、占用 GPU 的时间和跨阶段传输大小。缩小 chunk 能缓解 decode 阻塞，却增加反复读取权重的成本；放大 chunk 又可能让短请求等待。低速互连下还需要单独控制网络阻塞。

## 主要贡献与方法论

PipeAxes 独立选择三个量：prefill token 批宽、每次推进的层数、网络 row group 大小。LayerSpool 保留中间激活与 KV 依赖，宽批只执行若干层便让出执行机会，decode 使用独立 CUDA Graph；这不是在任意指令处抢占 GPU。

阶段间先合并 hidden/residual，再按64通道组进行 Hadamard 旋转、INT4 打包，通过多 TCP 流传输，并在32 KiB帧边界插入高优先级流量。含 scale 的有效传输是4.25 bit/channel，相对原来两份BF16张量缩小7.53倍，**不表示权重/KV缩小或端到端加速7.53倍**。INT4传输属于有损路径。调度器依据剩余时延预算、在线带宽与计算模型选择粒度；快速链路可旁路 staging。[机制](https://arxiv.org/html/2611.34615v1#S3)

## 实验条件与结果

**作者真机+软件网络整形**：本地2×A800 80GB，PCIe4，无NVLink/P2P；跨节点为2×RTX4090与2×RTX3090、每卡24GB、1GbE，`tc netem`设置100–1000 Mbps、30ms RTT、5ms jitter及指定丢包。后者是真 GPU 执行配合人工网络条件，不是实际公网长稳，也不是全系统模拟。Ubuntu22.04、CUDA12.8、PyTorch2.11；Qwen3 8B/30B-A3B/32B均BF16，前缀缓存关闭。

WAN PP2 的同一77请求、2.62 req/s、250 Mbps、4090→3090、Qwen3-8B对照：

| 指标 | 最佳静态Fixed-256 | 校准Revisit-PP移植版 | PipeAxes |
| --- | ---: | ---: | ---: |
| 达标请求 | 36/77 | 42/77 | 75/77 |
| goodput，req/s | 0.76 | 0.74 | 1.60 |
| 输出tokens/s | 207.7 | 173.9 | 210.3 |
| P95 TTFT，ms | 2181 | 1984 | 1156 |
| P95 TPOT，ms | 131.0 | 132.3 | 93.2 |
| 尾ITL，ms | 137.5 | 95.1 | 172.8 |

尾ITL是“各请求P95 ITL再取跨请求P90”，不是全token P99。PipeAxes并非每项时延都优于每个基线；此例主要改善达标率。论文未完整列出该77请求的逐条输入/输出长度与固定并发，不能补成4k/1k。三项SLO为短/长TTFT≤2/12秒、TPOT≤100ms、每请求P95 ITL≤200ms；多轮coding负载的TTFT门槛翻倍。[实验与表1](https://arxiv.org/html/2611.34615v1#S7)

混合64K的15个短请求全部达标，但总数仅15/23，8个长请求未全部解决；作者明确60K prefill计算自身已超过12秒目标。Qwen3-8B质量中，GSM8K BF16 90.30%→H-INT4 89.84%，MMLU75.02%→75.08%，不能写成bitwise无损；没有逐样本等价证明。[质量与边界](https://arxiv.org/html/2611.34615v1#S8)

## 局限性

97次回放共5016请求，但若干关键点只有数十请求；缺P99、长期故障恢复和公开完整代码。Revisit-PP为作者移植，WAN基线也使用相同H-INT4优先级传输，不能当原项目默认版本排名。支持仅Qwen3，前缀命中处理尚未整合。国产平台移植还依赖图执行、Triton编解码与主机内存传输。

## 对异构推理测试优化的启发

**建议，未执行**：先测混合长prefill与短decode的阻塞，再分别切换层切片、BF16传输/INT4、row group与流数。锁定同质量、同SLO，联合记录goodput和输出吞吐，避免用尾部违约基线制造巨大倍率。收益预期是提升交互请求达标率，吞吐可持平甚至下降。

## 核心要点

- 计算、让出执行与网络排队可以分开控制。
- goodput提高不代表总吞吐同比提高。
- 量化传输与调度收益应拆开验收。
