# SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference

## 论文信息

- 作者：Lijie Yang、Tri Dao、Ravi Netravali、Rajarshi Saha、Muhammed Fatih Balın；Princeton / Amazon Annapurna Labs。
- arXiv:2612.02036v1，2026-12-01 15:32:00 UTC / 北京时间23:32；本期新论文。
- [版本记录](https://arxiv.org/abs/2612.02036v1) · [在线全文](https://arxiv.org/html/2612.02036v1)。核对日期：2026-12-04。
- 已读方法、实验及实现附录；未核得作者完整代码/artifact及固定 commit。文中的 vLLM 0.16 plugin 是实验栈说明，不是已公开插件下载入口。未执行实验，未核得独立公开复现。

## 研究背景与动机

低比特 KV 既要减少存储，又要保证在线编码足够便宜。单纯减少每个值的位宽可能损伤长程检索；先反量化并写回完整 KV 又会抵消带宽收益。SealKV 把已经完整到达的 token 块封存，让块间共享的通道偏移可被单独表示，并把解码融入 attention。

## 主要贡献与方法论

缓存分为 BF16 sink、近期 BF16 window 和低比特中段。已完成的块做随机 Hadamard 旋转、块均值消除（BMS）、逐 token scale 和短窗口 trellis 编码；attention 在寄存器重建值并恢复均值贡献，不写回完整 BF16 KV。

旋转只重新分配均值的能量，不能将其消除；BMS避免每个 token 都重复用低比特表示相同偏移。封存保证统计量由已到达的完整块计算。论文算法按块描述，实际服务实现采用等价的逐位置编码日程，并检查 reader 可见的每个位置已编码完成。[方法](https://arxiv.org/html/2612.02036v1#S3) · [实现附录](https://arxiv.org/html/2612.02036v1#A8)

## 实验条件与结果

以下均为**作者公开实测**；不同测量的硬件、时间范围分开。

| 测量 | 条件 | 结果与分母 |
| --- | --- | --- |
| Decode serving | Qwen3-8B，1×H100 80GB，vLLM0.16 plugin；同构建BF16/FA3对照；16K/32K/64K | 64K峰值吞吐K4V4=2.81×、K2V2=3.44×，分别扫描各自能装下的batch，不是相同batch |
| 相同batch | 同上，64K | B=1时K4V4/K2V2为0.91×/0.93×；B=4为1.45×/1.51× |
| 含prefill | Qwen3-8B，1×H200；16K或64K输入，1K–16K输出 | K4V4的16K/1K峰值1.03×，64K/1K为1.11×；不能套用decode的2.81× |
| 单请求prefill | 同H200，64K输入 | BF16 3.56s，K4V4 4.53s；此时可对应TTFT，增加约27% |
| 整体KV格式 | K2V2，含BF16 sink/window | 4K/16K/64K压缩比4.35×/5.87×/6.44×；6.6×仅封存中段 |

H100服务计时用同prompt生成616与104 tokens的时间差，隔离512步decode；输入为15,336/31,248/63,144 tokens。编码、旋转、均值与保护区都在decode计时中。64K启用YaRN factor 4。各点交替测两次、保留较好结果；部分配置的显存预算不同，应回到同预算实验再作容量归因。[服务口径与表14](https://arxiv.org/html/2612.02036v1#A3) · [含prefill表17/18](https://arxiv.org/html/2612.02036v1#A3.SS1)

质量侧Qwen3-4B/8B/14B的K2V2六任务均分下降3.81/2.35/0.37分，不能只引用最小值代表全部模型。“3bit及以上 effectively lossless”是作者对已测任务质量的描述，**不是逐bit无损**。质量实验与性能实验不是同一张通用性能表。[质量与完整内存账本](https://arxiv.org/html/2612.02036v1#A8.SS3)

## 局限性

- 低并发可能变慢，prefill编码成本需由足够长输出摊销。没有完整在线到达流、P99、故障恢复与多机SLA证据。
- H100内核使用特定warp、共享内存与指令布局；对国产设备的性能是待验证问题，不能依据有Triton接口就认定可直接迁移。
- 1M×batch32的BF16参考放不进显存，论文采用外推基线；不把该点称为双方同形状真机对照。
- K/V payload、均值、scale、sink/window以及引擎预分配池要分别记账；格式压缩比不等于进程显存同比下降。
- 作者比较其他量化方案时部分方案运行在不同引擎/版本；倍率常对各自BF16归一，不用于直接评价框架优劣。

## 对异构推理测试优化的启发

**建议，未运行。** 先建立同batch、同KV预算的对照，再测各自最大稳定并发。目标平台最小实验应包含BF16、现有FP8 KV、候选低比特路径，使用4k/1k与16k/1k、并发1/8/64；无法容纳时如实记录。长输入短输出同时报告TTFT，避免吞吐掩盖首token退化。

检查完整输出质量、长程检索、页边界、取消/复用与graph replay。性能拆成编码、attention、整个decode和包含prefill的请求；量化收益不得通过相加各阶段倍率计算。实现未公开前，可以先完成测量契约，等待artifact再决定移植。

## 核心要点

- 压缩方法必须包含编码和消费路径。
- 峰值容量收益与同batch速度收益分别验收。
- SealKV是有损量化；与本期KVSeal不是同一种算法。

返回[本期周报](../../LLM推理研究与工程周报_2026-12-04.md) · [阅读目录](../../README.md)。
