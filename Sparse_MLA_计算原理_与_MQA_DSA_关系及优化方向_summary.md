# Sparse MLA 计算原理与 MQA DSA 关系及优化方向

## 资料与核对范围

本笔记回补“Sparse MLA 优化总结”的持续讨论，2026-12-01 只读核对[飞书《Sparse MLA》](https://jwolpxeehx.feishu.cn/docx/KSoCdF9Kio9h2Px9Mydc6c6Mnuc)的计算原理与优化章节，并补查全部 13 个历史回合。以 V3.2 式共享 latent、解耦位置分支、给定稀疏索引的路径解释；V4.1 的差异单独说明。公式和数值例子用于理解机制，本轮未执行设备实验。

一手依据：[MLA 原论文 v5](https://arxiv.org/html/2405.04434v5#S2.SS1)、[V3.2 DSA 报告 v1](https://arxiv.org/html/2512.02556v1#S2.SS1)、[FlashMLA 兼容旧版](https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7)。2026-09-30 后 FlashMLA 主线已改变缓存格式与硬件/模型支持，不能用当前主线接口替代旧版。[当前版本的兼容性说明](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/README.md)

## 从 1000 个历史位置到选中 500 个

MLA 压缩每个历史 token 的 KV 表示，Sparse 限制当前 query 参与主 attention 的位置集合。假设当前有 1000 个合法历史位置，上游评分和 Top-k 选出 500 个，那么主 attention 对这 500 个位置归一化并聚合。下一次 query 可以选另一组；500 只是例子，不能任意修改模型规定的 K。

接口仍可接收完整 KV cache，再由 indices 访问选中行或物理槽，无需先复制出只有 500 行的小张量。V3.2 式路径通常仍保留完整历史的压缩 KV，且 indexer 要检查全部因果有效候选。主 attention 的 N/K 规模比不是端到端加速比，也不是缓存容量节省比例。

## 先把符号与形状对齐

| 符号 | 本文含义 |
| --- | --- |
| B、L、d_model | 请求数、每请求本轮 token 数、输入特征维度 |
| T | 本轮有效 query token 总数，等长时 T=B×L |
| H | 当前 rank 的主 Query 头数，采用按头切分 TP 时未必等于全局头数 |
| r、p | KV latent 维度、解耦 RoPE 分支维度 |
| N、K | 可访问历史范围、每 query 选中条目数 |

一条请求本轮送入 10 个 token、每个 token 20 维，输入是 `[1,10,20]`。十条请求各送一个 token 则是 `[10,1,20]`；展平后都可能有 10 行，但请求边界和可见历史不同。

吸收投影后的逻辑形状可写成 `q[T,H,r+p]`、`kv[N,r+p]`、`indices[T,K]`。某些接口称 T 为 M、称 H 为 HQ；内部 GEMM 的 M 又可能表示头分组或 token×head，因此必须检查具体 reshape 和有效长度。Graph padding 还可能使物理行数大于有效 token 数。`d_model` 与单个 Query 头的维度也不同。

## MLA 缓存与投影吸收

用 `x_j` 表示位置 j 的输入特征，h 表示头编号。简化为列向量记法：

$$
c_j=\operatorname{Norm}(W_D x_j),\qquad
k^C_{j,h}=A_hc_j,\qquad v_{j,h}=B_hc_j.
$$

Norm 是否存在及具体方式由模型决定。多个头共享缓存的 `c_j`，但各头投影 `A_h/B_h` 可以不同。另缓存位置 Key `k^R_j`，query 有对应位置分支 `q^R_{t,h}`。

内容匹配满足

$$
(q^C_{t,h})^T A_h c_j
=(A_h^Tq^C_{t,h})^Tc_j.
$$

因此可先算 `q_tilde=A_h^T qC`，直接读取 latent 点积，避免为全部历史展开多头 Key。Value 投影也能移到聚合之后：`Σ_j a_j B_h c_j=B_h(Σ_j a_j c_j)`。解耦 RoPE 是保持这种变换的重要条件；不能把任意带位置旋转的投影都直接吸收。[MLA 低秩压缩与位置分支](https://arxiv.org/html/2405.04434v5#S2.SS1)

## 给定 indices 后怎样计算

对当前 query 的合法选集 `S_t`，主 attention 执行：

$$
\ell_{t,h,j}=\alpha\bigl(\widetilde q_{t,h}^Tc_j+(q^R_{t,h})^Tk^R_j\bigr),\quad
a_{t,h,j}=\frac{e^{\ell_{t,h,j}}}{\sum_{u\in S_t}e^{\ell_{t,h,u}}},\quad
z_{t,h}=\sum_{j\in S_t}a_{t,h,j}c_j.
$$

随后执行 Value 与输出投影，示意为 `y_t=Σ_h W_O,h B_h z_t,h`。主 Sparse MLA kernel 常输出加权 latent，后续投影不必包含在同一 kernel 中。`α` 必须沿用模型的 attention scale 和长上下文修正，不能因吸收后维度变成 r+p 就擅自改为 `1/sqrt(r+p)`。

Query 不是查字典的键。它会与多个历史 Key 计算匹配，再按权重聚合对应 Value。例如权重为 `[0.2,0.3,0.5]` 时，聚合为 `0.2V0+0.3V1+0.5V2`。Sparse 的 softmax 分母只包含选集，一般不等于先做 dense softmax 再丢掉未选项。

按一次乘加计两次 FLOP，忽略投影、softmax 和选择开销，上述 QK 与 latent 聚合约为 `2THK(2r+p)` FLOP。dense 同类路径用 N 替换 K；真实耗时还包含不连续 gather、分页映射、解量化和调度。

## MQA 与 DSA 放在哪里

| 名称 | 描述什么 | 不应混同的对象 |
| --- | --- | --- |
| MQA | 多个 Query 头共享一组 K/V 的注意力结构 | 不是仅输出分数的 `mqa_logits` |
| MLA | 用共享 latent 和头相关投影表示/计算 KV | 吸收后有 MQA 式数据流，但模型不等同于普通 MQA |
| Sparse MLA | 依据已有 indices，对选中 KV 计算主 attention | 通常不负责生成 indices |
| DSA | V3.2 中经训练的评分、Top-k 和稀疏计算机制 | 是完整机制，kernel 边界可以不同 |

```text
合法历史范围 → indexer 评分 → Top-k → indices
                                      ↓
主 Query + MLA 缓存 ───────────────→ Sparse MLA → 后续投影
```

Indexer 有独立的 Query、Key 与头权重；典型过程为点积、ReLU、逐头加权求和。`mqa_logits` 输出选择分数，不执行主 attention 的 softmax 和 Value 聚合。评分 `[0.1,0.9,0.2,1.2]` 的 Top-2 可输出 `indices=[3,1]`，表示位置编号，而非 KV 向量。分页接口可能还要转换为物理槽。[DSA 原文](https://arxiv.org/html/2512.02556v1#S2.SS1)、[DeepGEMM indexer 说明](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/README.md)

V4.1 CSA2 进一步共享 main-KV 与 indices，并在 decoder 中使用层次候选池；有的全局条目还压缩多个 token。不能概括为每层都扫描全部原始历史。详细流程沿用[DeepSeek-V4.1 笔记](DeepSeek-V4.1-Flash_Pushing_the_Limits_of_KV_Cache_Compression_summary.md)，GLM 的跨轮双路 KV 见[GLM-5.4](GLM-5.4_Toward_Generalized_Coding_with_Our_First_Loop_Transformer_summary.md)。

## 优化方向与代价

| 方向 | 希望减少的开销 | 需要验证的代价或边界 |
| --- | --- | --- |
| 去掉重复准备 | indices 搬运、分页映射、cast、contiguous、workspace 分配 | 元数据有效期、请求重排、实际后端派发 |
| KV gather 与复用 | 离散加载、QK/PV 重读、重复解量化 | 向量对齐、真实内存事务；重排不得改变重复条目数 |
| Online softmax 与 QK/PV 融合 | scores/prob 中间张量写回和 kernel 提交 | latent 累加器的寄存器压力、spill、occupancy |
| Tile 与流水线 | 加载、解量化、矩阵计算间等待 | 缓冲区、同步、布局转换与目标后端原语支持 |
| Split-KV | 小 query 批次并行度不足 | scratch、merge 及额外读取，K 小或 batch 大时可能退化 |
| 低精度缓存路径 | 缓存读取字节 | scale/解量化开销与误差；更换量化方案应独立验收 |
| Indexer 与 Top-k 组合 | 完整评分矩阵落地、选择与主计算等待 | 精确全局选集、相等分数语义、端到端收益 |

Split-KV 不能直接平均各段输出。有效段保留 `m_s`、`l_s` 和未归一化加权和 `u_s`，令 `m=max_s(m_s)`，再算

$$
z=\frac{\sum_s e^{m_s-m}u_s}{\sum_s e^{m_s-m}l_s}.
$$

空段须按接口排除，整行无有效键时沿用目标接口的输出与 LSE 约定，避免 `-inf-(-inf)`。对应推导见[FlashAttention online softmax](FlashAttention_全版本演进_v1_v4_从_IO_感知到算法-硬件协同设计_summary.md)。

## 能否合成一个大 DSA 算子

可以提供统一接口，但一个接口可以调用多个 kernel。全链路单 kernel 需要解决全历史 Top-k 的跨块合并、各阶段并行划分差异，以及候选、softmax 和 latent 的片上资源压力。扫描中选集还会变化，不能直接用固定选集的 online softmax 替代全局选择。

优先比较“评分＋局部 Top-k 后合并”以及“主 Sparse MLA 内部融合”，再按小 shape 评估全融合。减小 K、近似检索、跨 query/层复用选集属于算法变更，应与保持相同选集的 kernel 优化分开。

PPU 的 [FlagTree #1502](https://github.com/flagos-ai/FlagTree/pull/1502) 与 [FlagGems-vllm #1049](https://github.com/flagos-ai/FlagGems-vllm/pull/1049)提供了布局、预取、同步和 warp 分工参考。2026-12-01 官方 API 仍显示两者 open、未合并，head 分别为 `5761314bbb50bfbd9923667f88dd704c020a07ac`、`eaffe7d33a92eff29ae2259c7a0703385767aee6`。

**12-12 至 12-13 复核版本配对。** 两个 PR 均仍开放。保留以下三类证据，分别用于选择版本、构造回归和判断能否沿用性能数据。

| 证据 | 可确认的结果 | 适用边界 |
| --- | --- | --- |
| [FlagTree #1502 测试说明](https://github.com/flagos-ai/FlagTree/pull/1502) | 明确写出 PPU-ZW810E、SDK 2.1.0、编译器 `5761314bb`。两套 KV 环形缓冲测试合计 887 通过，普通 Triton 路径 444 通过 | 12-12 可见的[编译器 head](https://github.com/flagos-ai/FlagTree/commit/bc89832ba15adeeea8d9d573ccead41170681256)已合入主线分支的更新。测试说明仍针对原编译器，不能据此认定新 head 通过 |
| [算子 #1049](https://github.com/flagos-ai/FlagGems-vllm/pull/1049) | [算子 head](https://github.com/flagos-ai/FlagGems-vllm/commit/eaffe7d33a92eff29ae2259c7a0703385767aee6)与 12-01 相同，测试夹具切换默认手写环与 tle.pipe。性能表使用 BF16、HQ64、HKV1、DV512，图回放中位数，不清 L2 | 正文以当时两个 PR 的 head 描述组合，未给出每行对应的完整双 SHA。应固定算子，分别构建两版编译器，检查实际走到两套路径的形状、误差与完整调用耗时 |
| [12-07 的性能反馈](https://github.com/flagos-ai/FlagTree/pull/1502#issuecomment-7475813151) | 反馈针对[另一算子 #911](https://github.com/flagos-ai/FlagGems-vllm/pull/911) 的 V32 通用 scale 分支。batch 64、prompt 16384，完整调用 0.559 → 1.095 ms，恢复局部指针加载重建行为后为 0.530 ms | 仅作为编译器回归用例。没有证据把这个降幅、回退或根因归给 #1049 |

本次核对了 PR 正文、评论和 head 提交范围，未在设备上构建这两种组合。能力声明见 [TLE 笔记](TLE-Lite_TLE-Struct_and_TLE-Raw_summary.md)。

跨平台实验继续归档在[相邻工程项目的 MLA 分析](../端到端推理优化/skills/key-operator-opt/references/operators/mla_attention/FEISHU_SUMMARY.md)，该链接需两份仓库位于同一父目录。PPU 的实现经验不能直接证明 MetaX 支持相同原语或具有相同收益。

验证时固定 Q、KV、indices、scale 和数值契约，覆盖因果边界、分页、重复/无效索引、空段、尾块及不同头数。然后区分 Prefill/Decode/Mixed，测包含准备、主计算与 merge 的总延迟，再检查实际服务的 TTFT、TPOT/ITL、吞吐和图执行；本轮没有新增性能结论。
