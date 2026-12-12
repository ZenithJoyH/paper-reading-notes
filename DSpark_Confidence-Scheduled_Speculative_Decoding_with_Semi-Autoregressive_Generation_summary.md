# DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation

## 论文信息

- 作者为 Xin Cheng、Xingkai Yu、Chenze Shao、Jiashi Li、Yunfan Xiong 等，署名机构为北京大学和 DeepSeek-AI。
- 2026 年 7 月发布的 arXiv 预印本。本文按 v1 解读。[论文全文](https://arxiv.org/html/2607.05147v1) · [DeepSpec 官方训练与评测代码](https://github.com/deepseek-ai/DeepSpec)

2026-12-01 重新核对部署例子的 ModelScope 配置与权重索引：固定 revision 为 `6df7a9b0309e530094e29b2a6ced3e21bed6c16d`，45 层主干、1 层 nextn 和第 45 层 1,760 条索引记录均与原说明一致；这是本次复核，不是补造 11-19 的读取快照。[配置、索引哈希与摘要](sources/2026-12-01/model_metadata.json)、[核验脚本](scripts/capture_model_metadata.py)。

## 研究背景与动机

投机解码（speculative decoding）先由低成本草稿模块提出候选 token，再用目标模型的一次前向并行验证。每条请求只能接受连续前缀。前面一旦拒绝，后续候选即使已经通过目标模型前向，也无法在这一轮被接受。草稿变长可以提高每轮输出，但低质量后缀会占用高并发下的验证容量。[论文第 2 节](https://arxiv.org/html/2607.05147v1#S2)

## 主要贡献

DSpark 将草稿分为并行计算和轻量串行采样两段，兼顾草稿速度和块内 token 的一致性。它还用置信度头估计草稿前缀通过验证的概率，结合目标模型实际负载动态安排每条请求的验证长度。[论文第 3 节](https://arxiv.org/html/2607.05147v1#S3)

## 方法论

1. **并行骨干。** 论文构建于 DFlash。锚点 token 加上若干 mask 位置，经过一次草稿骨干前向，产生整个块的 hidden states 与基础 logits。锚点占用的输入位置也用于预测第一个草稿 token。
2. **轻量串行头。** 按从左到右的顺序采样。Markov head 根据上一个实际采样的 token 给当前位置的基础 logits 加一个低秩转移偏置。论文还给出通过递归状态利用更长块内前缀的 RNN head。串行依赖在轻量头内完成，草稿骨干每块只跑一次。
3. **验证调度。** 置信度头估计第 $k$ 个候选在此前候选全部通过的条件下被接受的概率。逐位置条件概率的乘积给出前缀生存概率。调度器用它估算多验证一个位置能带来的预期输出，并结合预先测得的验证 batch 大小与每秒执行轮数关系，为不同请求分配验证长度。论文的准入判定遵守因果顺序，并沿用目标模型的实际验证规则。
4. **独立训练草稿。** 训练期间冻结目标模型，共享并冻结其 embedding 和 LM head。训练更新草稿骨干、串行头和置信度头，目标包含交叉熵、草稿与目标分布匹配及置信度损失。[论文第 3 节](https://arxiv.org/html/2607.05147v1#S3)

#### 五个位置如何并行计算与逐位置采样

以论文的 DSpark-5 为例。设 $x_0$ 是上一轮目标模型已给出的锚点。草稿骨干同时接收 `[锚点, MASK, MASK, MASK, MASK]` 五个输入位置，并使用从目标模型 hidden states 得到的已知上下文特征。五个位置具有不同的位置索引，可以在块内 attention 中互相看到占位表示。未来草稿 token 的具体取值此时尚未产生。一次块前向输出五行 hidden states，经共享 LM head 得到五行基础 logits。若词表大小为 $V$，输出形状是 $5\times V$。锚点位置的输出对应第一个草稿 $x_1$，第一个 mask 位置的输出对应 $x_2$，以此类推。[DSpark 论文第 3.1 节](https://arxiv.org/html/2607.05147v1#S3.SS1) · [DFlash 骨干文档](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dflash/)

采样从左到右。对于最简单的一阶 Markov head，上一 token 的 ID $x_{k-1}$ 用来从 $W_1\in\mathbb R^{V\times r}$ 中取一行。用这个 $r$ 维向量乘 $W_2\in\mathbb R^{r\times V}$，得到给整个词表加分或减分的一行偏置。第 $k$ 步的草稿分布为

$$q_k=\operatorname{softmax}\bigl(U_k + W_1[x_{k-1}]W_2\bigr).$$

其中第一步使用已知的 $x_0$，该步选出的 $x_1$ 随即用来修正 $U_2$。论文默认秩 $r=256$，参数量为 $2Vr$，概念上的完整转移矩阵则有 $V^2$ 个元素。采样链保持串行，反复计算只涉及偏置和采样，草稿骨干预先算好的 $U_k$ 可以直接读取。一阶头直接读取上一个草稿 token，较早的草稿可以通过采样链间接影响当前位置，已知长前缀的信息仍由并行骨干提供。论文另给出带递归状态的 RNN head，用来直接保留更长的块内历史。[DSpark 论文式 4–6](https://arxiv.org/html/2607.05147v1#S3.SS1)

**教学例子。** 假设第 2 个位置的基础 logits 对「灯」「水」分别是 `0.2、0.4`。如果第 1 个位置选了「关」，Markov 偏置假设为 `+1.2、−0.6`，相加后是 `1.4、−0.2`，更偏向「灯」。如果第 1 个位置选了「喝」，偏置假设为 `−0.6、+1.2`，相加后是 `−0.4、1.6`，更偏向「水」。这是只展示两个候选的合成数字。最终候选仍由目标模型按完整因果前缀验证。

### 与 DeepSeek 原生 MTP 的关系

MTP（Multi-Token Prediction）是一类训练目标，要求模型在每个位置预测多个未来 token。DeepSeek-V3 的实现中，主干预测常规的下一个 token，MTP 模块融合前一深度的表示和前一 token 的 embedding，再预测更远一个位置。其训练预测深度设为 1，每个位置提供一个额外预测。推理引擎启用 MTP 投机解码时，会复用训练好的 MTP 模块提出草稿，由主模型验证。普通自回归推理可以只运行主模型。[多 token 预测研究](https://proceedings.mlr.press/v235/gloeckle24a.html) · [DeepSeek-V3 技术报告第 2.2 节](https://arxiv.org/html/2412.19437v2#S2.SS2)

从推理角度看，MTP 投机解码和 DSpark 都属于先起草、再由目标模型验证的投机解码。DSpark 是 DeepSeek-AI 与北京大学作者提出的一套具体推理方案，同时定义了草稿怎么生成及送多少草稿位置去验证。[投机解码早期论文](https://arxiv.org/abs/2211.17192) · [DSpark 论文](https://arxiv.org/html/2607.05147v1)

| 维度 | DeepSeek 原生 MTP 草稿 | DSpark 草稿与调度 |
| --- | --- | --- |
| 训练 | 与主模型联合训练，提供额外预测监督 | 冻结目标模型，单独训练匹配它的草稿 |
| 块内因果依赖 | 多步草稿有逐步的模块计算依赖 | 一次并行计算基础 logits，由轻量头按序注入依赖 |
| 线上验证长度 | 论文的 MTP-1 基线每轮固定提议 1 个草稿 token | 线上 DSpark-5 每轮最多提议 5 个，按置信度和负载分配验证前缀 |

两者在推理系统中承担相同的草稿角色。DeepSeek-V4-preview 先使用 MTP-1，后来用 DSpark 接替。MTP-1 中的 `1` 是草稿 token 数，论文中的目标模型验证输入口径还包含一个锚点，因此固定验证宽度为 2。DSpark-5 的 `5` 是草稿上限，实际送验的草稿前缀长度可能更短。[DSpark 论文第 5.4 节](https://arxiv.org/html/2607.05147v1#S5.SS4)

#### 同为 5 个草稿 token 时的开销

| 阶段 | 固定长度 MTP5，以 GLM 的单层实现为例 | 启用置信度调度的 DSpark-5 |
| --- | --- | --- |
| 草稿生成 | 同一 MTP 层串行前向 5 步，每一步用前一步的 token 和 hidden state | 草稿骨干一次并行计算 5 个位置的基础 logits，保留轻量串行头逐位置采样 |
| 目标模型验证 | 一次前向验证全部 5 个草稿位置 | 用前缀生存概率和当前验证容量给每条请求分配长度，仍由目标模型一次前向验证选中的前缀 |

**教学例子。** 假设草稿为 `[A, B, C, D, E]`，高并发时 DSpark 调度器只分给这条请求前两个草稿位置。固定长度验证的输入包含 1 个锚点和 5 个草稿位置，共 6 个。动态验证只处理锚点和 `A、B`，共 3 个位置。这里减少的是目标模型处理的位置数，草稿骨干仍完成整个块的计算。如果 `A` 被拒绝，`B` 也无法从当前草稿中被接受。实例中的位置数用于解释调度，实际耗时还取决于后端如何打包可变长度批次。[DSpark 论文第 3 节和第 5 节](https://arxiv.org/html/2607.05147v1#S3)

DSpark 把较重的草稿计算从逐步串行变成块并行。实际 draft latency 仍取决于草稿大小、算子和硬件。端到端耗时按每轮草稿、调度和验证总用时除以平均每轮实际输出 token 数衡量。裁掉低置信后缀可能少接受一些 token，只有节约的时间足以抵消输出减少时才会更快。MTP 在兼容的 vLLM 版本和 attention 后端上也能启用自适应验证，所以比较时应注明调度是否开启。DSpark 原论文的真实流量数据以 MTP-1 为主要线上基线，当前资料未给出这份 GLM-5.3-Flash-W8A8 在 MetaX 上与 DSpark-5 的同条件对照。[vLLM 自适应验证文档](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/adaptive_verification/) · [DSpark 论文第 5.4 节](https://arxiv.org/html/2607.05147v1#S5.SS4)

#### MTP-1 如何减少主模型前向轮数

以 greedy 解码为例。设主模型刚在上一轮输出 `A`，并已缓存 `A` 之前的前缀。MTP 模块复用上一轮的主模型 hidden state 和 `A` 的 embedding，先猜一个接在 `A` 后的 token `B`。下一次主模型前向把 `[A, B]` 一起送入。在因果掩码约束下，`A` 位置预测应接在 `A` 后的 token，`B` 位置预测假如接受了 `B`，它后面接什么。[DeepSeek-V3 技术报告第 2.2 节](https://arxiv.org/html/2412.19437v2#S2.SS2) · [投机解码论文第 2 节](https://arxiv.org/html/2211.17192#S2)

- 如果主模型在 `A` 位置也预测 `B`，本轮接受 `B`，再直接输出 `B` 位置预测的 `C`。一次主模型前向产出两个新 token。
- 如果主模型在 `A` 位置预测 `X`，本轮只输出 `X`，丢弃基于 `B` 得到的后续结果。随机采样时按投机采样的接受与校正规则处理。

对每轮只提议一个草稿的情况，设草稿通过率为 $p$，平均每轮新增 $1+p$ 个 token。教学数值取 $p=80\%$、普通解码一轮 10 ms、草稿加验证一轮 12 ms，则 MTP 平均约 6.7 ms/token，速度约为原来的 1.5 倍。这是示例，实际收益取决于接受率、草稿开销和主模型一次处理多个位置的代价。[投机解码论文第 3 节](https://arxiv.org/html/2211.17192#S3)

#### GLM-5.3-Flash 的单层 MTP 如何起草多个 token

`num_nextn_predict_layers=1` 表示 checkpoint 提供一层 MTP 权重，`num_speculative_tokens` 控制推理时一轮起草的 token 数。vLLM 的 GLM5Next 实现用 `spec_step_idx % num_mtp_layers` 选择草稿层，因此单层时每一步都复用同一层，也就是这份权重的 `layers.45`。第一步接收主模型的 hidden state 和已确定的锚点 token。下一步用上一步 MTP 产生的 hidden state 和刚选出的草稿 token，再运行同一层。按这种自回归方式，5 个草稿 token 对应 5 步 MTP 计算，随后主模型一次并行验证整条草稿链。若中间某个草稿被拒绝，只保留此前已接受的草稿前缀，由主模型给出该位置的 token。[GLM5Next MTP 源码](https://docs.vllm.ai/en/v0.31.0/api/vllm/models/glm5next/common/mtp/) · [vLLM 自回归草稿循环](https://docs.vllm.ai/en/v0.31.0/api/vllm/v1/worker/gpu/spec_decode/autoregressive/speculator/)

vLLM 的 GLM-5.3-Flash 官方 recipe 使用 `{"method":"mtp","num_speculative_tokens":5}`。对 `metax-tech/GLM-5.3-Flash-W8A8` 也有具体的公开运行记录，Foretoken 在两台 MetaX C500 节点上使用 V2 runner 和 MTP5。该记录对应其适配运行环境与有限请求验证，草稿长度的最优值需按实际负载测量。[vLLM recipe](https://github.com/vllm-project/vllm/blob/main/recipes/models/zai-org/GLM-5.3-Flash.yaml) · [MetaX W8A8 运行记录](https://github.com/shiweijiezero/foretoken/issues/212#validation)

#### 权重与部署

**权重命名。** DSpark 可以以独立草稿 checkpoint 发布，也可以与目标权重一起打包。以 NVIDIA 的 DeepSeek-V4-Flash NVFP4 DSpark checkpoint 为例，模型卡将 `mtp.0/1/2` 明确列为 DSpark 的三层草稿。判断算法应结合权重结构及引擎实际选择的 drafter。[DeepSpec 发布清单](https://github.com/deepseek-ai/DeepSpec#released-checkpoints) · [DeepSeek 官方模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-DSpark) · [NVIDIA 模型卡](https://huggingface.co/nvidia/DeepSeek-V4-Flash-nvfp4-DSpark/blob/main/README.md)

**Checkpoint 核对实例。** 2026-11-19 读取 ModelScope 上 `metax-tech/GLM-5.3-Flash-W8A8` 的 `master` 版配置和索引。配置中 `text_config.num_hidden_layers=45`，`text_config.num_nextn_predict_layers=1`。索引在主干 `model.language_model.layers.0` 至 `44` 之后列出 `model.language_model.layers.45` 的 1,760 个张量条目，其中包括 `eh_proj.weight`、`enorm.weight`、`hnorm.weight` 和 `shared_head.norm.weight`，全部指向 `model-language_model-layers-00045.safetensors`。因此这份量化权重随包提供一层原生 MTP。这个例子中的 MTP 采用主干后续层编号。是否启用投机解码取决于推理引擎配置，本例核对范围为发布文件元数据。[ModelScope 配置](https://www.modelscope.cn/api/v1/models/metax-tech/GLM-5.3-Flash-W8A8/repo?Revision=6df7a9b0309e530094e29b2a6ced3e21bed6c16d&FilePath=config.json) · [ModelScope 权重索引](https://www.modelscope.cn/api/v1/models/metax-tech/GLM-5.3-Flash-W8A8/repo?Revision=6df7a9b0309e530094e29b2a6ced3e21bed6c16d&FilePath=model.safetensors.index.json)

**GLM-5.3-Flash-W8A8 使用 DSpark 的条件。** 第 45 层可以供原生 MTP 路径使用，无法直接加载为 DSpark 草稿。DSpark 需要块并行草稿骨干、目标模型中间层 hidden states 的输入投影、串行头和用于调度的置信度头。推理配置要为 DSpark 指定兼容的草稿。Red Hat 已发布适配 `zai-org/GLM-5.3-Flash` 的独立 BF16 草稿 `RedHatAI/GLM-5.3-Flash-speculator.dspark`，包含 5 层草稿骨干、Markov head 和 confidence head。模型卡在兼容的 vLLM 开发版上报告了智谱原版目标模型的运行与接受长度结果。[Speculators DSpark 文档](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dspark/) · [Red Hat 草稿模型卡](https://huggingface.co/RedHatAI/GLM-5.3-Flash-speculator.dspark#deployment)

公开草稿可作为沐曦 W8A8 的验证候选。量化目标本身可以搭配 DSpark，但需要该引擎版本能为 `Glm5NextForConditionalGeneration` 提供草稿要求的 hidden states，并能在 MetaX 上执行草稿和验证路径。截至 2026-11-19，所查资料未找到该公开草稿与这份 W8A8 权重在 MetaX 上的运行结果。换用 W8A8 后，草稿接受长度与端到端收益须实测。已有草稿兼容且效果足够时，可以直接复用。接受长度偏低时可考虑用实际 W8A8 目标的 hidden states 微调草稿。引擎缺少模型或后端支持时，需要适配推理路径。[Speculators 算法选择文档](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/decision_guide/) · [Red Hat 评测配置](https://huggingface.co/RedHatAI/GLM-5.3-Flash-speculator.dspark#acceptance-results)

## 实验结果

- **离线草稿质量。** Qwen3 系列与 Gemma4-12B 采用非思考模式，采样温度为 1.0。离线实验关闭置信度调度，DSpark 和 DFlash 的草稿块长为 7，Eagle3 的训练预测范围（TTT horizon）也设为 7。表 1 的平均接受长度 τ **计入目标模型给出的 1 个 bonus token**。以 Qwen3-4B 为例，GSM8K 上 DSpark、DFlash、Eagle3 分别为 6.11、5.40、5.14，Alpaca 分别为 3.54、2.96、2.26。这里的 6.11 表示一轮平均输出 6.11 个 token，其中约 5.11 个来自被接受的草稿。下文线上 DSpark-5 的草稿上限为 5，两个实验的配置不同。[论文 §4.1、脚注 4 与表 1](https://arxiv.org/html/2607.05147v1#S4.SS1)
- **线上服务。** DeepSeek-V4-preview 的真实流量中，DSpark-5 对比原先的 MTP-1，在相近系统总吞吐下，Flash 的单用户生成速度提高 60%–85%，Pro 提高 57%–78%。这是草稿架构与验证调度一起上线后的系统级结果。[论文第 5.4 节](https://arxiv.org/html/2607.05147v1#S5.SS4)

## 局限性

- 缩短目标模型的验证前缀会减少目标侧开销，草稿骨干仍需承担整个块的并行计算。高熵任务的接受长度与性价比也可能更低。[论文第 5.4 节](https://arxiv.org/html/2607.05147v1#S5.SS4)
- 线上对照对应各自的实际部署配置，DSpark-5 与 MTP-1 的草稿上限也不同。性能数值适用于论文测量的流量与引擎配置。调度收益依赖引擎能否以可变长度验证实际减少无效计算。[论文第 5 节](https://arxiv.org/html/2607.05147v1#S5)

## 核心要点

- 原生 MTP 是辅助训练目标，也能提供推理草稿模块。DSpark 是面向推理的草稿架构与验证调度方案。
- 两者都把草稿交给目标模型验证。DSpark 用一次并行骨干前向和轻量串行头生成较长草稿，再动态决定每条请求送验多少。
- checkpoint 的 `mtp.*` 可能承载 DSpark 权重。区分两者时应看草稿结构和推理路径。可对照 [V4.1-Flash 的三层 DSpark 草稿](DeepSeek-V4.1-Flash_Pushing_the_Limits_of_KV_Cache_Compression_summary.md)和 [Cadence 的多请求调度实验](LLM推理研究与工程周报/论文笔记/2026-12-04/Cadence_Regulating_the_Speculation_Externality_in_LLM_Serving_summary.md)。
