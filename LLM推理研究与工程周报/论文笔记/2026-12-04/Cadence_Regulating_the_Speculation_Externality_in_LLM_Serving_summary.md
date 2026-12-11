# Cadence: Regulating the Speculation Externality in LLM Serving

## 论文信息

- 作者：Swapnil Gandhi、Christos Kozyrakis；Stanford University / NVIDIA。
- 版本：arXiv:2612.04294v1，2026-12-02 18:31:39 UTC，即北京时间 12-03 02:31:39；本期新论文。
- [版本记录](https://arxiv.org/abs/2612.04294v1) · [在线全文](https://arxiv.org/html/2612.04294v1)。核对日期：2026-12-04。
- 复现状态：读到方法、主实验及实现附录；未核得作者代码仓库、完整 SGLang commit 或镜像。论文中的上游框架引用不等于 Cadence artifact。未执行实验，未核得独立公开复现。

## 研究背景与动机

同一个 decode batch 的请求共同等待一次验证，但接受到的草稿 token 数不同。某个请求的长草稿增加整个 batch 的时间；低接受率请求可能付出等待而得不到足够 token。只看总吞吐会漏掉这批变慢的请求。

## 主要贡献与方法论

控制器在起草前决定本步的 draft depth、总验证 token 预算以及各请求分配。它根据离线步时延 profile 和逐请求累积的延迟余量限制本步时间，再在可行预算内提高预期效用。接受结果事后更新余量；接受率曲线用于收益排序，不参与延迟上限的安全条件。

每个请求每步至少推进一个 token；有足够空间时，首个草稿 token 按全有或全无原则分配。实现将各请求不同长度的验证序列打包，配合 FA3、CUDA Graph token 档位及 overlap scheduling。延后一轮收到的接受结果也要延后记账。[方法与实现](https://arxiv.org/html/2612.04294v1#S3)

## 实验条件与结果

以下是**作者公开 GPU 实测**，带受控的到达和输出长度构造，不是本项目复现。

| 项目 | 条件或结果 |
| --- | --- |
| 主硬件/模型 | 1×H200 141GB；Qwen3-32B + EAGLE-3，权重/KV BF16，greedy，thinking 关，TP1 |
| revision | 目标 `9216db57`；AngelSlim/Qwen3-32B_eagle3 `74789e1a`，论文只给短 revision |
| 执行 | 修改后的 SGLang；FA3、graphs、overlap 开；radix cache、deterministic inference 关；最多112个在跑请求 |
| 负载 | 四类任务等概率混合；平均输入约700 tokens；输出均值100.6、中位84，截断到16–1024，按分布固定长度 |
| 到达 | 600秒，低/高/中负载各200秒；高负载均值33.8 req/s，突发67.7 req/s；10个种子配对 |
| 高负载吞吐 | Cadence / 无推测=1.30×；/默认推测=1.26× |
| 请求变慢比例 | 默认推测31.4%，Cadence 0.53% |
| 低接受率四分位P99 TPOT | 默认推测50.4ms；Cadence 29.8ms；无推测29.1ms |

吞吐只统计**步开始时队列非空的 decode 步**，分母为这些步的测量时长；主表 TPOT 从准入后计，不能当从到达开始的完整服务时延。主结果不含完整 prefill；TTFT、总 tokens/s 和真实长输出负载不能从这些数反推。[实验与口径](https://arxiv.org/html/2612.04294v1#S4)

## 局限性与易误读处

- 延迟上限相对的是保持 draft 热状态的 AR step，并非完全关闭 drafter 的 SGL-AR。满 batch 下两者为32.9ms与28.8ms；因此 ε=25%不等于对无推测服务只允许25%退化。
- 上限依赖 profile overshoot 条件；overlap 情况可有两步 overshoot。作者记录 host stall 会打破条件，不能解释为无条件 P99 SLA。
- 主结论来自短输入、短输出；未评估长上下文及 EP。附录的其他 TP配置不构成多机故障恢复验收。
- 656组文本一致检查属于早期 eager、确定性实现，不能扩大为最终 graphs+overlap 路径的逐 token 全覆盖证明。[限制](https://arxiv.org/html/2612.04294v1#S6) · [实现附录](https://arxiv.org/html/2612.04294v1#A6)

## 对异构推理测试优化的启发

**以下为建议，未运行。** 先固定目标后端、请求序列和模型版本，比较无推测、固定 draft depth、自适应策略三组；将请求按实际接受长度分组，记录每组 TPOT/P99、完成率和队列等待。异构平台需重新标定 profile，纳入通信、graph档位与 CPU stall，不能直接搬用 H200 的预算。

可先在4k/1k、16k/1k及并发1/8/64筛查，再用真实业务长度和到达流验收。引入低接受率请求作为受扰动组，检查它是否因其他请求而变慢。正确性同时核验位置、KV写入、拒绝链及逐题结果；不能用“保持分布”的理论性质代替实现测试。

## 核心要点

- 接受长度必须与整步耗时一起看。
- 平均吞吐增长不能代替逐请求退化检查。
- 控制器的保证受 profile 误差与基准定义约束。

返回[本期周报](../../LLM推理研究与工程周报_2026-12-04.md) · [阅读目录](../../README.md)。
