# Callo: Serving Cache-Miss Requests with Speculative Decoding on Invalidated KV under Prefill-Decode Disaggregation

## 论文信息

- 作者：Jianjun Ou、Matthew Lentz，Duke University。
- arXiv:2611.18459v1；提交 2026-11-13 17:28:37 UTC，北京时间 11-14 01:28:37；本次核读预印本正文与实现、实验、模拟附录。
- [版本记录](https://arxiv.org/abs/2611.18459) · [在线全文](https://arxiv.org/html/2611.18459v1) · [在线 PDF](https://arxiv.org/pdf/2611.18459v1)。未下载 PDF 或原文文本。
- 代码：本次未找到作者公开的完整 Callo 仓库、固定提交或 artifact；论文所用上游 vLLM 0.29 不能替代 Callo 实现。完整镜像、驱动/NIXL 固定版本未核得。
- 阅读日期：2026-11-20；[关联周报](../../LLM推理研究与工程周报_2026-11-20.md)。以下严格区分作者实测、作者模拟与本文建议，本次未跑实验。

## 研究背景与动机

Agent 将较早的工具输出替换成短占位符后，后续保留 token 的内容可能没变，但位置或前文已变，其 KV 不再是新上下文的精确状态。传统前缀缓存只能复用编辑点之前的连续前缀，D 侧需等 P 重算后缀。

Callo 的出发点是：失效 KV 不能直接作为最终生成依据，却可能仍能产生有用草稿。若 D 侧有闲余容量，便可在 P 重算期间先猜；性能取决于接受率与干扰成本，正确性则由精确 KV 上的验证决定。[背景与设计](https://arxiv.org/html/2611.18459v1#S4)

## 主要贡献

把“编辑导致的缓存失效”变成可推测执行的窗口，组合保留 token 对齐、key 位置修正、逐层 KV 传输和 decode 侧准入/让位。系统利用 vLLM scheduler、connector 扩展点接入。作者给出两卡服务实验、去掉推测的 Callo-Stream 消融，以及经两卡数据校准的 96 卡模拟；后者不是多机部署实测。[贡献与实验](https://arxiv.org/html/2611.18459v1)

## 方法机制

1. **构造临时状态。** 找到前后两轮保留的 token 段，把旧 KV 复制到新位置。key 按位置差做 RoPE 旋转，value 原样复制；这只修正位置，不会修复其旧上下文依赖。新增 token 由 D 分块计算，临时写入 scratch blocks。
2. **同时精确重算。** P 正常执行 re-prefill，按 chunk 内逐层发送 KV；D 用正在更新的临时状态生成草稿。P/D 写入区域隔离，精确数据覆盖旧临时状态。最终通知须代表所有精确 KV 已到齐。
3. **验证并提交。** 用精确 KV 重算最后一个 prompt token 和草稿，接受满足规则的最长前缀，再给 correction/bonus token。拒绝后的状态回滚，未验证 KV 不发布到前缀缓存。
4. **保护普通 decode。** 只有存在可用 slot、可复用失效 KV 和足够暂存预算时才推测。默认至少复用 256 tokens，staging tokens×batch requests≤4096；低置信度停止、普通请求到来时让位。阈值由相应模型校准，不是跨平台通用常数。[第 4 节、附录 C/D](https://arxiv.org/html/2611.18459v1#S4)

**解释性边界：** “无损”约束的是精确验证后的提交规则。不同 batch 组成和浮点路径仍可使两次运行输出不同，不能承诺与另一次独立 greedy 服务逐 token 恒等。取消时仍在被 P 写入的页必须保留到传输结束，不能因请求结束立即回收。[附录 C.6、正确性检查](https://arxiv.org/html/2611.18459v1#S5)

## 实验条件与结果

**作者真机：** 2×H200 NVL 141 GB、NVLink，每卡一个角色、TP1，vLLM 0.29/NIXL。Llama-3.3-70B-Instruct 为 FP8 权重和激活；Gemma-4-31B、Mistral-Small-3.2-24B 为 BF16；**三者 KV 均为 BF16**。基线为同版本原生 NIXL push。P 上限 4 请求/8192 tokens，D 默认 batch 上限 16。

SWE-agent 1.1 在同一组 100 个 SWE-bench Verified 问题上录制轨迹，20 个问题留作校准；性能回放使用已录 prompts、输出长度和工具停顿，不是重新闭环验证 agent 解题率。L5/L10 分别保留最近 5/10 个完整工具结果。会话按种子固定到达，同一会话等待回复和工具时间后再发下一轮。[实验与附录 E](https://arxiv.org/html/2611.18459v1#S5)

| 主负载信息或指标 | 作者报告 |
| --- | --- |
| Llama L5 平均输入/输出 | 13.5k / 117 tokens |
| Llama L10 平均输入/输出 | 15.3k / 121 tokens |
| Llama L5 轻/中/满负载 | 0.005 / 0.021 / 0.040 会话/秒，非请求 QPS |
| 中负载，Llama L5，全请求 / miss 平均时延加速比 | 1.14× / 1.19× |
| 中负载，Llama L10，全请求 / miss | 1.19× / 1.24× |
| 中负载，Gemma L5 / L10，全请求 | 1.05× / 1.08× |
| 中负载，Mistral L5 / L10，全请求 | 1.14× / 1.14× |

比值是基线平均请求时延/Callo 平均请求时延，仅纳入双方完成的相同请求；超容量点另列稳定性结果。没有可直接替代这些比值的 P99 TTFT、TPOT/ITL、输出或总 tokens/s 完整服务表。不同模型轨迹长度和到达容量不同，不能横比模型收益率。[表 1、3、附录 E](https://arxiv.org/html/2611.18459v1)

**收益归因。** 对默认 batch16，相对同样采用新传输路径的 Callo-Stream，推测本身在轻/满负载分别减少约 8%/10% 全请求均值时延；不能把所有收益算给草稿。普通、不推测请求的 P 响应后完成耗时也会被 staging 等工作拖慢。作者正确性专项检查覆盖 1928 次验证、44792 个提交 token，未见 KV 指纹或接受/回滚违规；这不是所有模型和故障组合的证明。[消融与检查](https://arxiv.org/html/2611.18459v1#S5)

**内存。** D 为运行时缓冲留出 0.75 GiB，使主配置 KV 池小 1.5%；中负载 mean slots 占用 27.2%→24.6%，峰值约 75%。slots 使用比例下降不能写成实际分配显存下降。[内存小节](https://arxiv.org/html/2611.18459v1#S5.SS3)

**作者模拟。** 96 卡、不同 P:D 比例，按真机 step 成本和草稿记录驱动，默认假设每实例 400 Gb/s RDMA 接口及非阻塞交换；也考察较低带宽。它说明 D 资源紧张时推测收益可能消失，不能证明真实 96 卡通信、故障恢复或尾时延。两卡校准不自动消除扩展误差。[附录 F](https://arxiv.org/html/2611.18459v1#A6)

## 局限性与复现条件

当前实现要求 TP1、两侧相同 block size，重映射 kernel 要求 BF16 KV。其他 dtype、TP/EP、多机网络不是已验证能力。混合滑窗模型按 KV group 管理，不表示任意线性状态模型都受支持。新聊天模板或编辑策略可能降低接受率。候选草稿可能边读边被精确状态覆盖，最终输出的合法性依赖通知、验证和回滚链条正确。

2026-12-12 至 12-13 重查[版本记录](https://arxiv.org/abs/2611.18459)及[实现附录 C](https://arxiv.org/html/2611.18459v1#A3)，可查版本仍为 v1。按题名、编号、作者与 Callo-Stream 检索论文关联网页及 GitHub 仓库、提交记录，未核得作者的 vLLM 改动、完整环境或两卡服务原始日志。检索范围有限，无法据此确定其他发布渠道的状态。原文 BF16 KV、H200/NVLink 测量不支持推断国产平台的数值收益。

### 第三方离线实现能验证什么

[tatra-labs/stale-kv 固定提交 4e0dd10](https://github.com/tatra-labs/stale-kv/tree/4e0dd1048b6e98236ee432007ae02aec5d0c914d)提供独立的小模型实验。它在单张 RTX 5060 Laptop GPU 上使用 BF16 Qwen3-0.6B 和 1.7B，按 SWE-smith 轨迹模拟观测遮蔽。可对照[临时 KV 构造](https://github.com/tatra-labs/stale-kv/blob/4e0dd1048b6e98236ee432007ae02aec5d0c914d/stale_kv/kv.py)与[离线验证](https://github.com/tatra-labs/stale-kv/blob/4e0dd1048b6e98236ee432007ae02aec5d0c914d/stale_kv/measure.py)，检查 key 重旋转、精确 KV 验证以及固定选择和并列最大值两种接受规则。

本次抽查了 [0.6B L5 的首条逐请求记录](https://github.com/tatra-labs/stale-kv/blob/4e0dd1048b6e98236ee432007ae02aec5d0c914d/results/acceptance/Qwen3-0.6B-L5.jsonl#L1)与[汇总](https://github.com/tatra-labs/stale-kv/blob/4e0dd1048b6e98236ee432007ae02aec5d0c914d/results/summary.json)。仓库报告这组 200 条 miss 请求中，32-token 窗口全部被接受的比例为重旋转后 21.5%、不重旋转 9.0%、用精确 KV 起草 73.0%。提前结束的回复只要求到结束为止全部接受。该对照适合检查位置修正的作用，模型和轨迹均不同于原论文。[服务模拟器](https://github.com/tatra-labs/stale-kv/blob/4e0dd1048b6e98236ee432007ae02aec5d0c914d/stale_kv/sim.py)给出建模结果，不能据此确认双卡传输、回滚或服务时延。本次未重算全量日志，未运行实验。

## 对异构推理测试优化的启发

以下为本文提出的验证方案，尚未执行：

- **先验证资源机会。** 收集编辑后的重算 token、D 空闲窗口、staging 和验证耗时。若 D 已饱和或 KV 迁移代价高，不应从接受率单独预测加速。
- **三个对照臂。** 原生 push、逐层传输且禁推测、传输加推测；固定路由/缓存预算/会话轨迹，以区分传输时机和草稿的贡献。4k/1k、16k/1k 可作基本建议负载，但还需真实上下文编辑流量，不能替代论文 agent 轨迹。
- **输出与生命周期优先。** 验证完整精确 KV 的指纹、接受规则、拒绝后的 hash 和 KV 回滚；注入取消、延迟写、超时、节点退出，确认仍被写入的页不重用。将完成率、未发出的后续请求、P99 和普通请求干扰同时纳入验收。

## 核心要点

- 可用来猜的状态，不一定可直接用来提交答案。
- 精确重算没有被省掉，节省的是可重叠的关键路径时间。
- 传输优化、推测收益、slots 占用与实际显存是四个不同口径。
