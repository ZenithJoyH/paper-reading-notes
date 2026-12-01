# Fused Moe

这份笔记对应飞书《Fused Moe》，整理从 Router 到加权 Combine 的逻辑流程，并用 vLLM v0.11.2 的单卡 BF16 Triton 路径说明张量形状、路由索引和实际融合边界。逐 expert 启动 kernel、中间张量读写、小 GEMM 及 scatter/gather 是理解该实现的基线开销。[飞书原文第 1.2 节](https://jwolpxeehx.feishu.cn/docx/K7FRdL98DoDqiPxJcGpcOhOqnOb#J9sXdJ7wqoFcp6xpMd0ctQ6wn9c)

2026-12-01 已只读回读飞书第 1.2.1 节及 Top-2 示例，确认融合流程、张量形状和索引示例仍在正文中。本地保持同一单卡 BF16 Triton 范围；下文性能与正确性部分是验证建议，不是实测记录。

## 1.1 路由的输入输出

设 `T` 为 token 数，`H` 为 hidden size，`I` 为单个 expert 的中间维度，`E` 为 routed expert 数，`K` 为每 token 选择的 expert 数。Router 从 `X[T,H]` 得到 logits `[T,E]`。路由阶段产出 `topk_ids[T,K]` 和 `topk_weights[T,K]`，分别决定每条路由去哪一个 expert，以及结果以哪个权重参与合并。打分、选择和重归一化规则由模型决定。下面的公式对应采用输出加权的 SwiGLU expert。

```text
f_e(x) = W_down[e] (SiLU(W_gate[e] x) ⊙ (W_up[e] x))
y[t]   = Σ_j topk_weights[t,j] × f_{topk_ids[t,j]}(x[t])
```

第 1.1.1 节的基线可以明确写成「按 expert 循环启动独立 GEMM 的朴素实现」。单个 expert 的 GEMM 行数取决于它在当前批次收到的路由数。单卡上的 dispatch 可以通过复制激活实现，也可以生成索引让 GEMM 间接读取激活。开启 Expert Parallel（EP）后，还要交代 expert 所在 rank、跨卡 dispatch/combine 以及本地专家计算各自的边界。[vLLM 模块化 Fused MoE 设计](https://docs.vllm.ai/en/latest/design/fused_moe_modular_kernel/)

## 1.2 Triton 路径的融合边界

以下选用 **vLLM v0.11.2 的普通 Triton 路径**举例，假设单卡、BF16、SwiGLU、router 权重在 expert 输出端施加。形状以一次处理的 token 为单位。`fused_experts` 阶段接收现成的 `topk_ids` 和 `topk_weights`。[Triton 路径调用顺序](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/model_executor/layers/fused_moe/fused_moe.py)

| 阶段 | 输入与输出 | 这一实现的融合边界 |
| --- | --- | --- |
| 路由整理 | `topk_ids[T,K]` → `sorted_token_ids`、每个 M tile 的 `expert_ids`、对齐后的路由数 | `moe_align_block_size` 按 expert 对路由索引分组并对齐。 |
| GEMM1 | `X[T,H]` 与 `W13[E,2I,H]` → `[T,K,2I]` | 同一次 GEMM kernel launch 调度多个 expert 的 tile。每个 M tile 对应一个 expert，依照路由索引直接读 `X`。Gate 和 Up 沿输出维拼接到一次 GEMM。 |
| SwiGLU | `[T,K,2I]` → `[T*K,I]` | 单独的 `silu_and_mul` kernel 将 SiLU 和逐元素乘法合在一起。 |
| GEMM2 | `[T*K,I]` 与 `W2[E,H,I]` → `[T,K,H]` | 继续使用同一组 expert 调度元数据，在 Down GEMM 写回前乘各路由的权重，按原始路由槽位写出。 |
| Reduce | `[T,K,H]` → `[T,H]` | 单独的 `moe_sum` 沿 Top-K 维规约。 |

因此可以明确列出这条路径节省的开销。两次 GEMM 各自把多个 expert 的 tile 放进同一个 launch。GEMM1 间接读原始激活，GEMM2 直接写回原路由槽位，省去这条路径中的独立激活重排和结果逆重排。GEMM1、SwiGLU、GEMM2 和最终规约之间仍有中间缓冲区读写。其他后端可能采用显式 permute、不同的权重乘法位置或不同的规约方式。[Triton GEMM 读写与权重乘法](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/model_executor/layers/fused_moe/fused_moe.py) · [vLLM 模块化设计](https://docs.vllm.ai/en/latest/design/fused_moe_modular_kernel/#topkweightandreduce)

### 一个 Top-2 索引例子

设 `T=3`、`E=3`、`K=2`，三行 `topk_ids` 为 `[[2,0],[2,1],[0,2]]`。令路由槽位 `r = t*K+j`，对应 token `t` 的第 `j` 个 expert。为了演示，取 `BLOCK_SIZE_M=4`，用 `T*K=6` 表示无效槽位。一种合法的分组顺序如下，同一 expert 内的路由顺序可以由具体实现决定。[对齐函数与 padding 语义](https://raw.githubusercontent.com/vllm-project/vllm/v0.11.2/vllm/model_executor/layers/fused_moe/moe_align_block_size.py)

| M tile 对应 expert | 对齐后的 `sorted_token_ids` |
| --- | --- |
| 0 | `1, 4, 6, 6` |
| 1 | `3, 6, 6, 6` |
| 2 | `0, 2, 5, 6` |

例如 expert 2 的 `r=5` 在 GEMM1 读取 `X[5//2]`，也就是 token 2。GEMM2 读取该路由自身的中间结果，在写回 `[2,1,:]` 前乘 `topk_weights[2,1]`。每个 token 的两个槽位最后相加。这个例子只有 6 条有效路由，占 12 个对齐槽位的一半。这个比例描述 M 维槽位利用率，实际耗时还取决于 tile、掩码和 kernel 调度。[Triton GEMM 索引实现](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/model_executor/layers/fused_moe/fused_moe.py)

## 性能与正确性验证建议

- **性能**。分别取小批 decode 和大批 prefill 的实际路由，记录 `T`、`E/K/H/I`、dtype、每个 expert 的路由计数。分段统计路由整理、GEMM1、SwiGLU、GEMM2、规约耗时，并报告 MoE 总耗时。比较均匀和偏斜路由时同时给出 M 维对齐前后的有效行数。跑 EP 时再记录通信耗时和各 rank 的负载。
- **正确性**。固定同一组 `topk_ids`、`topk_weights` 和专家权重，以逐 expert 计算再按 token 加权求和作为参考。至少覆盖 `K>1`、同一 token 的两条路由权重不同、空 expert、尾块 padding 以及路由偏斜。扩到量化时补上权重及两段激活 scale 的布局、累加 dtype 和误差口径。
