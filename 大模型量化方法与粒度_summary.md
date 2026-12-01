# 大模型量化方法与粒度

## 资料与阅读范围

本笔记回补 2026-10-22、11-02 的量化分类与粒度讨论，2026-12-01 核对一手资料。它是跨论文的概念笔记，不是某一种量化算法的实验报告。文中数字例子为教学构造，未运行模型或加速器测试。

理解一个量化方案，需要同时回答四个问题：量化什么、何时量化、用什么数值表示、如何控制误差。`W4A16`、PTQ、per-group、AWQ 分别回答其中不同部分，可以出现在同一个配置里。

## 量化什么

| 对象 | 常见描述 | 主要改变什么 |
| --- | --- | --- |
| 权重 | W8A16、W4A16 | 权重存储和读取量；计算时可能解量化或使用混合精度内核 |
| 权重与激活 | W8A8、W4A8、W4A4 | 两侧表示与矩阵计算路径，收益依赖硬件、布局和内核 |
| KV cache | KV8、KV4、KV2 | 历史状态的容量、读取流量及解量化成本，可与前两类组合 |

W 是权重，A 是运行中产生的激活。AWQ 的典型路径只量化权重，“Activation-aware”指利用激活统计指导权重量化；SmoothQuant 通过等价缩放把异常值压力从激活转移到权重，服务于 W8A8。两者的名字不能代替实际存储与执行 dtype。[AWQ v6](https://arxiv.org/abs/2306.00978v6)、[SmoothQuant v7](https://arxiv.org/abs/2211.10438v7)

## 量化粒度决定谁共享参数

设激活矩阵 `X[T,C]`，每行是一个 token，每列是一个特征通道。量化参数通常包含缩放因子 scale，以及可选的零点 zero-point。

| 粒度 | 在这个矩阵里的分组 | 常见 scale 逻辑形状 |
| --- | --- | --- |
| Per-tensor | 全部元素共用一套 | 标量 |
| Per-channel | 同一列跨 token 共用 | `[C]` |
| Per-token | 同一行的特征共用 | `[T]` |
| Per-group | 沿指定轴，每 G 个元素一组 | 例如沿 C 分组时为 `[T,ceil(C/G)]` |

“Per-group”必须同时给出轴和 group size；例如沿 token 轴分组与沿特征轴分组，布局和含义不同。对权重 `W[O,I]`，常见 per-output-channel 是每行一套，scale 为 `[O]`。因此“per-channel 就是每列”只适用于前面定义的激活矩阵，不能脱离张量形状推广。

### 同一组数看 per-tensor 和 per-token

教学矩阵为

```text
X = [[ 0.1,  0.3,  0.8],
     [10.0, 30.0, 80.0]]
```

为便于计算，使用对称 INT8 的 `[-127,127]`，令 `q=clip(round(x/s),-127,127)`、重建值 `x_hat=s*q`。这里采用绝对最大值定 scale，仅用于解释粒度。

| 方式 | scale | 第一行的整数表示及重建 |
| --- | --- | --- |
| Per-tensor | `80/127≈0.629921` | `[0,0,1]` → `[0,0,0.629921]` |
| Per-token | 第一行 `0.8/127≈0.006299`，第二行 `80/127` | 第一行 `[16,48,127]` → 约 `[0.100787,0.302362,0.8]` |

Per-token 让两个数量级不同的行各用自己的范围，第一行因而保留更多信息；代价是更多 scale、运行时统计和适配的计算。粒度更细通常有更大误差控制空间，却不保证整体方案一定更快或下游分数一定更高。

KIVI 进一步说明 K、V 不一定采用相同粒度：作者根据分布为 Key 采用 per-channel、Value 采用 per-token，并以分组和高精度 residual 处理在线增长的缓存。这是该算法的设计，不能直接套到所有缓存布局。[KIVI v2](https://arxiv.org/abs/2402.02750v2)

## 量化流程与数值格式

| 流程 | 含义 |
| --- | --- |
| PTQ 训练后量化 | 面向已训练模型，使用校准统计、舍入优化或其他离线步骤；不等于完全没有参数优化 |
| QAT 量化感知训练 | 训练或微调时纳入量化影响，让参数适应低精度误差 |
| 原生低比特训练 | 从预训练流程设计低比特参数表示；不是把现成模型改一下存储就得到相同模型 |

INT4、NF4、NVFP4 都使用短编码，但数值集合、scale 和计算支持不同。INT4 通常表示均匀整数等级；NF4 使用针对权重分布设计的非均匀标量编码；NVFP4 使用低精度浮点及块缩放，另有缩放元数据，因此实际字节数高于只按 4 bit/元素估计。低精度存储也不自动说明累加精度。[QLoRA](https://arxiv.org/abs/2305.14314)、[NVIDIA NVFP4 说明](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)

静态/动态量化描述 scale 是提前校准还是运行时估计，与 PTQ/QAT 属于不同维度。对称量化通常令零点为 0；非对称量化允许偏移，常写成 `q=clip(round(x/s)+z)`、`x_hat=s*(q-z)`，有符号范围、舍入和裁剪规则要按实现确认。

## 常见算法各自在解决什么

| 名称 | 主要机制 | 需要避免的混淆 |
| --- | --- | --- |
| RTN | 按范围直接舍入，常作基础对照 | 同样位宽也可能采用不同粒度和裁剪 |
| GPTQ | 用近似二阶信息逐步补偿权重量化误差 | 不是所有 INT4 模型都采用 GPTQ |
| AWQ | 由激活统计识别重要通道，通过缩放减小误差 | Activation-aware 不等于激活也量化 |
| SmoothQuant | 等价缩放缓解激活 outlier，面向 W8A8 | 缩放变换与真正低精度执行要分开核对 |
| QuaRot | 通过等价旋转分散 outlier，再执行低比特量化 | 等价旋转不表示随后量化也无损 |
| AQLM | 使用多个码本向量之和表示一组权重 | 码本与均匀标量量化的布局、内核不同 |

来源：[GPTQ v2](https://arxiv.org/abs/2210.17323v2)、[AWQ v6](https://arxiv.org/abs/2306.00978v6)、[SmoothQuant v7](https://arxiv.org/abs/2211.10438v7)、[QuaRot v2](https://arxiv.org/abs/2404.00456v2)、[AQLM](https://arxiv.org/abs/2401.06118)。这是算法定位，没有跨条件汇总性能倍率。

BitNet b1.58 的三值权重是 `{-1,0,1}`，“1.58”对应 `log2(3)` 的信息量口径；文件打包、scale 和其他参数仍有开销。QLoRA 是冻结量化底座、训练 LoRA 增量的微调方案；GGUF 是可以容纳多种张量类型的文件格式，二者都不是一个通用推理 GEMM 后端。[BitNet b1.58](https://arxiv.org/abs/2402.17764)、[QLoRA](https://arxiv.org/abs/2305.14314)、[GGUF 规范](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)

## 如何记录一个可复查的部署方案

例如“权重 INT4、per-group、沿输入维每 128 元素一组、GPTQ；激活 BF16；KV BF16”才比单说“4-bit 模型”更具体。实际记录还要包含 checkpoint revision、张量布局、scale/zero-point 的 dtype、累加精度、引擎提交、目标硬件与实际选择的内核。

位宽压缩先影响数据量，速度还受解量化、scale 读取、矩阵形状、batch、图执行及通信影响。质量应与同模型的参考精度配对比较，性能分别记录 prefill/decode、实际输入输出长度、吞吐和时延；不能用模型体积下降比例替代端到端加速。

相关笔记：[vLLM 计算与通信库](vLLM_推理计算与通信库清单.md)、[LoRA](LoRA_Low-Rank_Adaptation_of_Large_Language_Models_summary.md)、[DeepSeek FP4 KV 账本](DeepSeek-V4.1-Flash_Pushing_the_Limits_of_KV_Cache_Compression_summary.md)。
