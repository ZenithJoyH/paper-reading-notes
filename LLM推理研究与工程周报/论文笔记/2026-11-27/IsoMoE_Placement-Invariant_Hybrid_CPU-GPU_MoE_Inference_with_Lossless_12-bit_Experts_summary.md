# IsoMoE: Placement-Invariant Hybrid CPU-GPU MoE Inference with Lossless 12-bit Experts

## 论文信息

- 作者：Hang Gu、Teng Wang、Zhendong Zheng、Qianyu Cheng、Wenqi Lou、Lei Gong、Xi Li、Xuehai Zhou；中国科学技术大学及苏州高等研究院。
- arXiv:2611.27604v1，2026-11-20 13:33:57 UTC，北京时间11-20 21:33:57，2026年预印本。
- [版本记录](https://arxiv.org/abs/2611.27604) · [在线全文](https://arxiv.org/html/2611.27604v1) · [作者代码入口](https://anonymous.4open.science/r/isomoe-artifact-9C21/)。2026-12-01 复查匿名入口仍仅取得 HTTP 200 页面壳，未读到 README；未确认文件内容、可固定commit或原始日志。此处不能把“作者声称公开”写成“本次已审计代码”。
- 阅读日期：2026-11-27；返回[本期周报](../../LLM推理研究与工程周报_2026-11-27.md)。

## 研究背景与动机

混合CPU/GPU计算MoE专家时，可用显存改变专家位置；两端的浮点归约和激活近似不同，可能进一步改变路由和greedy输出。压缩权重虽然节省带宽，若CPU解码/转置成本过高也会得不偿失。

## 主要贡献与方法论

1. **GPU重放CPU算术。** 保留CPU端KTransformers归约顺序，GPU以显式FMA顺序和舍入重放；CPU近似激活用BF16输入的65536项查表复现。两端返回各专家结果，最终按原路由顺序合并，不能先各自求和再相加。
2. **无损12-bit专家格式。** 保留BF16低字节，用4-bit编码高字节；异常段有旁表，平均约12.1 bit/权重。CPU-order布局直接适配AVX-512点积，避免反复转置。这里压缩的是表示，恢复后仍是原BF16，不是INT12有损量化。
3. **精确双微批流水。** 使用原整批shape/行位置和KV分区；专家搬入先staging、在确定层边界commit，迟到则延至下一步，防止异步时序改变结果。[设计](https://arxiv.org/html/2611.27604v1#S4)

## 实验条件与结果

**作者真机实测**：1×RTX A6000 48GB+48核Xeon Platinum8488C，PCIe4×16；KTransformers0.3.2，CPU C++/AVX-512、GPU CUDA+PTX。模型为Qwen3-30B-A3B-Thinking-2507、DeepSeek-V2-Lite-Chat、Mixtral-8x7B-Instruct；BF16专家转换为无损12-bit。前两类batch分别为Qwen3/Mixtral 8/16，DeepSeek16/32，非在线固定请求率。

作者报告对每条件最快基线的decode吞吐平均1.26倍、最高1.54倍；KTransformers基线被接入作者的专家slots与流水，不是完全未修改上游。Qwen3、batch8、13.5GiB专家预算的消融更容易解释：

| 路径 | 每层GPU专家slots | 专家slots预留GiB | decode tokens/s |
| --- | ---: | ---: | ---: |
| BF16基线 | 32 | 13.5 | 87.7 |
| 压缩、固定slots | 32 | 10.3 | 105.1 |
| 压缩、增加slots | 41 | 13.2 | 118.5 |
| 再启用exact | 41 | 13.2 | 117.9 |

这既包含流量减少也包含GPU命中增益；预留数字只对应专家slots，不能写成进程总显存下降同样大小。[表II](https://arxiv.org/html/2611.27604v1#S6.SS4)

正确性单独用Qwen3的160道题、batch8、greedy、输出上限16K：fast模式改20→41slots仅1/160文本一致，最终答案8.8%改变；exact模式160/160一致。56题在线换入49712次仍一致。输入长度分布和性能主实验的统一输出长度未完整列出；上述16K是正确性实验上限，不应移到性能表。无TTFT、P99或在线请求率性能结论。[实验](https://arxiv.org/html/2611.27604v1#S6)

## 局限性

相同软硬件、相同请求批次内的放置不变，不等于任意batch、跨所有设备都bitwise一致。CPU算术是特定ISA契约；国产GPU/NPU需要重建FMA、denormal、舍入和查表路径。作者在CPU瓶颈条件中得到exact模式低额外开销，不能推断GPU密集场景也免费。未核到独立公开复现或多节点测试。

## 对异构推理测试优化的启发

**建议，未执行**：先比较固定路由下的逐专家输出、逐层hash和logits，再测静态/动态专家放置；性能拆为固定slots压缩、固定显存增加slots、开启exact三步。预期收益是可解释的带宽/命中改善，具体倍率取决于CPU与设备端是否瓶颈。

## 核心要点

- 放置不变性需要算术顺序与异步提交共同保证。
- 无损压缩的算子布局决定实际解码开销。
- 专家缓存预留、进程分配显存和端到端时延应分别测量。
