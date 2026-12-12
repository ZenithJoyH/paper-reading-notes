# DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression —— 模型结构分析

> 分析对象为 DeepSeek-AI 于 2026-09-10 发布的 DeepSeek-V4.1-Flash，开放权重采用 MIT 许可。2026-10-17 发布的 1017 更新沿用本文涉及的公开结构配置。 [首发公告](https://api-docs.deepseek.com/news/news260910/) · [1017 更新公告](https://api-docs.deepseek.com/news/news261017/) · [1017 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/raw/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json)
> 架构、配置和参考代码于 2026-11-26 复核，参数账本沿用此前核对的 safetensors 头信息与 Hugging Face 元数据。 [技术报告](https://arxiv.org/html/2609.19969v1) · [模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [原版配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/raw/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json) · [参考实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py)
> 2026-12-01 补核模型配置与参数元数据：原版 revision `314113f8a7dadb388215396ba5fbee2c610a04d6`、1017 revision `08c8657f02291e11b6f6b63e0e16014f8e748518`。两份配置响应哈希相同，HF 逻辑参数元数据均为 763,205,315,794；不能由此推断权重值相同。固定来源、配置快照和可重跑脚本见[版本记录](资料来源与版本记录.md)。早期头信息提取的完整分项输出未保存，近似模块账本不冒充本次逐张量重算。
> 文中标注：【原文】为报告/配置直接给出的结论；【解读】为依据公式或参考实现推导；【推断】为本文分析、未经官方确认。

---

## 1. 一句话定位

DeepSeek-V4.1-Flash 是一个支持图文输入、文本输出的**多模态 MoE**。语言骨干有 40 层，分为 20 层因果编码器和 20 层解码器，最大上下文为 1,048,576 tokens。官方口径为 **552B 骨干 + 196B Engram**，约 748B。计入独立的 DSpark 草稿模块后，公开检查点的参数量约 763B，见第 14 节。【原文 + 解读】

对输入密集型负载，**CED 减少 prompt 要经过的层数**，官方活跃参数口径为 prefill 8B/token、decode 16B/token。**CSA2 与 FP4 分别减少要保留的全局缓存份数和单条目的字节数**，达到 890 B/token，约为 V4-Flash 的 1/4。层次化索引和 Top-K 复用进一步减少索引计算。SWA Bounded Replay 则用有限重算恢复局部状态，长期持久化缓存约为 V4-Flash 的 1/8。【原文】

```text
图像 → DeepSeek-ViT → 视觉投影 ┐
文本 → Token Embedding ──────┴→ 20 层因果编码器 → 20 层解码器 → 文本 logits
                                    └─ 末层隐状态 → 解码器唯一的全局 KV 源层（L20）
```

## 2. 核心规格

| 项目 | 取值 |
| --- | --- |
| 架构类 | `DeepseekV41ForCausalLM` / `deepseek_v41`（多模态，image-text-to-text） |
| 语言层数 | 40（encoder 20 + decoder 20） |
| 隐藏维 / Q 头数 / KV 头数 / head_dim | 5120 / 64 / 1 / 512（其中 RoPE 维 64） |
| 词表 | 129,280（图像占位 token id 129264） |
| 注意力 | SWA（窗口 128）+ CSA2（压缩比 2 或 1；Full / Reindex / Reuse 三种静态模式） |
| MoE | 每层 1 个共享专家 + 384 个路由专家，每 token 激活 6 个路由专家；专家中间维 2304 |
| 路由 | `sqrtsoftplus` 打分、`noaux_tc` 无辅助损失负载均衡、`route_scale` 1.5、文本/图像两套 bias |
| 残差 | mHC（4 条残差流），Single-Pass 变体 + Mega-mHC 融合核 |
| 条件记忆 | Engram，196B 参数，放在第 1、14 层 |
| 投机解码 | DSpark，3 个 draft Transformer 块（层号 40–42），块大小 5 |
| 视觉 | DeepSeek-ViT：32 层、d=1024、16 头、patch 14、2D-RoPE、3×3 pixel-unshuffle |
| 位置编码 | RoPE + YaRN（factor 16，原长 64K，外推到 1M；压缩 KV 用独立的 `compress_rope_theta`=160000） |
| 权重精度 | FP8 E4M3（32×32 block，E8M0 scale）；路由专家以 FP4 E2M1 打包存储 |
| 激活参数 | prefill 8B / decode 16B |
| 训练 | 45T 多模态 token；64K 序列预训练，34T token 处扩到 1M |

## 3. 逐层布局

【原文】第 0–1 层是纯滑窗注意力；第 2–19 层是压缩比 m=2 的 CSA2，每 6 层一组、每组首层 Full、其余 5 层 Reuse；第 20–39 层是压缩比 m=1 的 CSA2，每 4 层一组：第 20 层 Full、第 24/28/32/36 层 Reindex、其余 Reuse。Engram 在第 1、14 层。DSpark 三个 draft 块对应层号 40–42，读取目标模型第 37–39 层的 hidden states。

| 层号 | 注意力 | CSA2 模式 | 全局主 KV 与索引 K | Top-K 位置 | 备注 |
| --- | --- | --- | --- | --- | --- |
| 0–1 | SWA(128) | — | 否 | 否 | 纯局部注意力，无压缩 KV |
| 2 | CSA2, m=2 | Full | ✅ | ✅ | encoder 第 1 组源头 |
| 3–7 | CSA2, m=2 | Reuse | 复用 | 复用 | 整组共享 KV 与 top-k |
| 8 | CSA2, m=2 | Full | ✅ | ✅ | encoder 第 2 组源头 |
| 9–13 | CSA2, m=2 | Reuse | 复用 | 复用 | |
| 14 | CSA2, m=2 | Full | ✅ | ✅ | 第 3 组源头；同层挂 Engram |
| 15–19 | CSA2, m=2 | Reuse | 复用 | 复用 | encoder 末层 H₂₀ 供 CED 使用 |
| 20 | CSA2, m=1 | Full | ✅ | ✅ | decoder 首层、候选池源头（candidate source） |
| 21–23 | CSA2, m=1 | Reuse | 复用 | 复用 | |
| 24 | CSA2, m=1 | Reindex | 复用（层 20） | ✅ | 用自己的 query 重打分、产生新 top-k |
| 25–27 | CSA2, m=1 | Reuse | 复用 | 复用 | |
| 28 | CSA2, m=1 | Reindex | 复用（层 20） | ✅ | |
| 29–31 | CSA2, m=1 | Reuse | 复用 | 复用 | |
| 32 | CSA2, m=1 | Reindex | 复用（层 20） | ✅ | |
| 33–35 | CSA2, m=1 | Reuse | 复用 | 复用 | |
| 36 | CSA2, m=1 | Reindex | 复用（层 20） | ✅ | |
| 37–39 | CSA2, m=1 | Reuse | 复用 | 复用 | DSpark 读取这三层 hidden states |
| 40–42 | DSpark draft | — | — | — | 3 个 draft 块，窗口 128，128 专家 top-3 |

【解读】`kv_source_layers=[2,8,14,20]` 与 `index_source_layers=[2,8,14,20,24,28,32,36]` 描述的是全局分支。**40 层各自计算局部 SWA KV**，只有 4 个 Full 层生成全局主 KV；索引 K 也只有这 4 个 KV 源层拥有（参考实现中 `Indexer.owns_k = layer_id in kv_source_layers`），24/28/32/36 只是**重打分**、复用层 20 的索引 K 缓存。第 20 层同时是层次化索引器的候选池源头。[报告图 4 与 §2.3.1](https://arxiv.org/html/2609.19969v1#S2.SS3)

## 4. CSA2：把 KV 从三个维度同时压缩

【原文】长上下文 KV 成本可沿三个维度相乘地压缩：**条目大小**（GQA/MLA 一类的 head 压缩）、**序列长度**（每 m 个 token 压成一个条目）、**层维度**（跨层复用缓存与选择结果）。CSA2 三个维度一起用：

- **Full 模式**：本层自己压缩出 main KV、从 main KV 投影出 indexer K，运行索引器得到新的 Top-K（512 条）。
- **Reindex 模式**：复用最近一次 Full 层的 main KV 与对应的 indexer K，但用本层 query 重新打分，产生自己的 Top-K。既省缓存又保留"不同层看不同位置"的自由度。
- **Reuse 模式**：连 Top-K 选择也直接复用，不计算 indexer Q、不做打分。

压缩器本身也被简化：CSA 的压缩比 m 会把 2m 个原始 KV 重叠地压成一条并带绝对位置嵌入；CSA2 去掉重叠和绝对位置嵌入，并改为"indexer K 由 main KV 投影得到"（而不是另起一条从 hidden state 压缩的路径）【原文】。

**层次化 Sparse Indexer（仅 decoder）**：decoder 第一个 Full 层（第 20 层）先对全部可见压缩位置打分，按 8 个位置一块、取块内最大分选出最多 2048 个块（最多 16,384 个候选位置）组成共享候选池；后续 Reindex 层只在这个池内打分选 Top-512。这样后续索引器每 query 的代价与上下文长度无关，只有第一个 Full 层仍需全量扫描【原文】。候选池限制在训练（后训练阶段）与推理时完全一致，保证"训练所见即推理所用"。

### 4.1 四种共享状态（实现视角）

三种模式能"协作"，靠的是层间按顺序传递的几份共享状态。官方参考实现把状态放在 `SharedAttentionRuntime` 里，每个通道只有一个槽位，源层先写、消费层后读，不复制、不按层保存：

| 通道 | 写入者 | 内容 | 读取者 |
| --- | --- | --- | --- |
| `compress_kv` | 层 2、8、14、20（KV 源层） | 512 维 main KV latent，生产格式为 RoPE 后 FP4 | 其所在组内所有层（本层也读自己刚写的） |
| `index_k` | 同上（仅 `owns_k` 的层） | 128 维 indexer K，生产格式为 FP4、块大小 32 | 源层自身及使用该缓存的 Reindex 层 |
| `topk_idxs` | 索引源层 2、8、14、20、24、28、32、36 | 每个 query 的 Top-512 位置（已加 SWA 偏移，-1 表示不可达） | 紧随其后的 Reuse 层 |
| `candidates` | 仅层 20 | 每个 query 最多 16,384 个有效候选位置，参考实现用与打分张量同形的布尔掩码表示 | 解码器所有 Reindex 层 |

两个实现细节值得注意：

1. **偏移量**。参考实现将局部 KV 张量与压缩 KV 张量拼接后调用 `sparse_attn`。全局条目的下标加上局部 KV 张量的长度 `offset`。Prefill 的局部 KV 张量可以覆盖整个输入块，每个 query 的局部索引仍受 128 窗口约束。Decode 使用长度 128 的环形缓冲区。不可达的下标用 -1 表示。
2. **单槽位意味着严格的层序依赖**。Reuse 层读到的就是"最近一个源层写下的东西"，所以分组必须连续：2→(3–7)、8→(9–13)、14→(15–19)、20→(21–23)、24→(25–27)……这也是为什么逐层布局表里模式是成组出现的。

### 4.2 Prefill 的逐层数据依赖

以下按公开参考实现的完整逐层前向说明数据依赖。生产 CED 对 prompt 的执行范围见第 6 节。

**层 0–1（SWA only）**
- 计算：own Q（低秩 `wq_a → wq_b`）、own KV latent（`wkv` + RMSNorm + RoPE）→ FP8 量化。
- 注意力：每个 query 只看含自身在内的最近 ≤128 个位置（因果滑窗）。
- 不碰任何共享通道。

**层 2（Full，m=2）**
1. 压缩器：每 2 个 token 的 hidden state 经 `wkv`/`wgate` 得到两组向量，softmax 权重加权求和 + RMSNorm → **1 条 pre-RoPE latent**。从空前缀开始，N 个 token 形成 ⌊N/2⌋ 条完整条目，奇数长度的末位等待配对。
2. 索引器（owns K）：把 latent 经 `wk → k_norm → 尾部 64 维 RoPE → FP4` 写成 indexer K；用本层 query 的 32 个索引头做批量打分（ReLU × 头权重）。因果掩码使第 i 个 query（i 从 1 起）只看见前 ⌊i/2⌋ 条，选出至多 512 条，加 offset 后写入 `topk_idxs`。
3. 主 KV：给 latent 的尾部加 RoPE，按 16 通道一组 FP4 量化，写入 `compress_kv`。
4. 注意力：本层 Q 对 **[SWA 的 ≤128 条  ‖  自己选中的 ≤512 条压缩条目]** 做一次 sparse attention（K 与 V 共用同一 latent），输出经分组低秩 `wo_a → wo_b`。

**层 3–7（Reuse）**
- 不建压缩器、不建索引器：直接读层 2 的 `compress_kv` 和 `topk_idxs`。
- 仍计算 own Q 与 own SWA KV（保留逐层局部表达），注意力范围 = 自己的 128 滑窗 + 层 2 选中的同一批至多 512 条。
- 报告的生产实现中，这几层是 kernel 最少的路径（prefill 15 个、decode 11 个）。

**层 8–13、14–19**：重复"1 个 Full + 5 个 Reuse"的组结构。层 8、14 各自重新压缩、重新建 K、重新选 Top-512，覆盖共享槽位；层 14 额外挂 Engram。编码器的最后一层（0-indexed 层 19，即论文 1-indexed 的第 20 层）输出 H_{L/2}；CED 下解码器的全局 KV 正是由这份 hidden state 投影得到。

**层 20（Full，m=1，decoder 首层）**
- 压缩比 1：压缩器退化为逐 token 的线性投影 + RMSNorm，每个 token 一条 latent。
- 索引器：own K 写入 `index_k`；每个 query 在因果可见范围内选出至多 512 个位置。同时按每 8 个位置一块取块内最大分，选最多 2,048 块。单条长度为 N 的完整 prefill 中，参考实现的 `candidates` 掩码末维长 N，16,384 是每个 query 可选中的位置数上限；最后写入 `topk_idxs`。
- 主 KV：写 `compress_kv`，这是解码器唯一的全局 KV 源。按报告，L20 的压缩器输入来自编码器末层。参考代码逐层调用 `Block.forward`，L20 将该块的注意力输入传给压缩器，见第 6 节的实现说明。

**层 21–23（Reuse）**：读层 20 的 KV 与索引；自己算 Q 与 SWA KV。

**层 24（Reindex）**
- 复用层 20 的 `compress_kv` 与 `index_k`，只更新本层自己的局部 SWA KV。
- 生产算法用自己的索引 Q 只给 `candidates` 池内位置打分。参考代码先计算全量分数，再把池外分数置为 −inf。两条路径都在候选池内选 Top-512，写入 `topk_idxs`。
- 注意力用层 20 的 KV + 自己选的位置 → 与层 21–23 看到同一份 KV，但选的位置可以不同。

**层 25–27（Reuse）**：复用层 20 的 KV + **层 24 的** Top-512。

**层 28、32、36（Reindex）+ 各自后 3 层（Reuse）**：重复同样节奏。于是解码器呈"1 Full → 3 Reuse → 4×(1 Reindex → 3 Reuse)"的波浪结构。

**层 37–39（Reuse）**：正常解码；这三层的**注意力输入** hidden state 同时被 DSpark 收集，供投机解码草稿使用。

### 4.3 一次 decode step 的时序

以下按普通自回归解码说明，每步处理 1 个新 token。两处缓存行为取决于已处理的序列长度。

1. **压缩器有跨步状态**。m=2 的 L2、L8、L14 在已处理 token 总数为奇数时保留未配对状态，凑齐一组才追加 1 条压缩条目。缓存长度为 `(start_pos+1)//2`。m=1 的 L20 每步追加 1 条。
2. **单条 query 的索引**。按生产算法，L20 扫描包括当前 token 在内的全部可见全局条目，L24、L28、L32、L36 各扫最多 16,384 个候选位置，Reuse 层跳过索引计算。第 6.1 节用首个 decode step 展示两种复用。

一个 decode step 的读写顺序可概括为：

```
L0–39  各层更新本层 SWA 环形缓冲区，以下仅列全局分支
L2     凑成一对时追加 index K 与 main KV，每步都对已有完整条目打分
L3–7   读 L2 缓存与索引
L8/14  同 L2，L9–13 复用 L8
L15–19 读 L14
L20    每步产出 1 条 latent → 扫全量 → 建/更新候选池 → 写 KV、索引
L21–23 读 L20
L24    读 L20 KV/index K，池内重打分 → 新 Top-512
L25–27 读 L20 KV + L24 索引
L28/32/36 + 后 3 层：同上
```

### 4.4 这样的分工在省什么

下面按报告的生产算法计算每个 query 的索引打分位置数，取 200,000 个因果可见 token，仅计索引器。

| 层 | 模式 | 每 query 打分位置数（N=200K, m=2 压缩后 100K；m=1 为 200K） |
| --- | --- | --- |
| 2、8、14 | Full | 各 100K |
| 3–7、9–13、15–19 | Reuse | 0 |
| 20 | Full | 200K（并建 16,384 候选池） |
| 24、28、32、36 | Reindex | 各 16,384 |
| 其余解码层 | Reuse | 0 |
| **合计** | | 100,000×3 + 200,000 + 16,384×4 = 565,536 |
| 对照：保留两层纯 SWA 和各层压缩比，其余层都独立全量打分 | | 18×100,000 + 20×200,000 = 5,800,000 |

这约是同压缩比逐层全量打分的 9.75%。公开参考代码的 4 个 Reindex 层各先给 200,000 个位置打分，实际合计 1,300,000 个位置。该计数只衡量候选位置数量，运行时间还取决于数据布局、低精度 kernel、Top-K 和通信。 [技术报告 §2.3.2](https://arxiv.org/html/2609.19969v1#S2.SS3) · [参考实现 Indexer](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L508)

三种模式的分工本质上是**把"缓存共享"与"选择复用"解耦**：
- 只共享 KV、不共享选择（Reindex）→ 每层仍有自己的稀疏视野，精度损失小；
- 两者都共享（Reuse）→ 最便宜，承担大部分层；
- 两者都自产（Full）→ 只留给 4 个源头层，负责建缓存与建候选池。

对比相关工作是：IndexCache 只复用 Top-K 索引（不省 KV），HySparse 让稀疏层复用稠密层 KV（选择仍各自算），YOIO 用一次路由共享所有层（限制表达）。CSA2 把两个维度拆开，才同时得到"KV 少"与"每层选择可不同"。【推断】编码器只用 Full+Reuse、解码器才引入 Reindex 与候选池，合理的解释是：候选池机制依赖层 20 的全量首扫，且生成阶段对多层选择多样性更敏感；这只是设计意图的推测，论文未给出该消融。

## 5. KV cache 为何是 890 字节/token

【解读】按配置中的条目数和生产端的量化格式逐项相加。Main KV 用 FP4 E2M1，每 16 通道一个 E4M3 scale。Indexer K 为 128 维，每 32 通道一个 E8M0 scale。

| 缓存项 | 来源层 | 压缩比 | 单条目字节 | 每 token 字节 |
| --- | --- | --- | --- | --- |
| main KV（512 维 latent，FP4+scale） | 2, 8, 14 | 2 | 512×0.5 + 32 = 288 | 3 × 144 = 432 |
| main KV | 20 | 1 | 288 | 288 |
| indexer K（128 维，FP4+scale） | 2, 8, 14 | 2 | 128×0.5 + 4 = 68 | 3 × 34 = 102 |
| indexer K | 20 | 1 | 68 | 68 |
| **合计** | | | | **890** |

因此，每个原始 token 平均占有 \((3/2+1)\times(288+68)=890\) B 的全局缓存。512 维 latent 已含 64 维 RoPE，整条 latent 都在 RoPE 后量化。公开参考实现用 `fp4_act_quant(..., inplace=True)` 模拟量化后的数值，缓存张量存放反量化后的值。要得到 890 B/token 的存储量，需要引擎真正打包 FP4 数据与 scale。 [技术报告 §2.4.4](https://arxiv.org/html/2609.19969v1#S2.SS4) · [参考实现量化函数](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/kernel.py#L171)

1,000,000 tokens 对应 890 MB 全局缓存。配置上限 1,048,576 tokens 对应 890 MiB（约 933 MB）。这是单序列全局缓存的逻辑大小。完整显存占用还需计入 FP8 SWA KV、权重、草稿缓存、分页与临时张量。生产端将用于前缀复用的编码器 SWA KV 放在短 TTL 的主机 DRAM 池。

## 6. CED：为什么 prefill 只激活 8B

【原文】CED（Causal Encoder-Decoder，受 YOCO 启发）把底部 L/2=20 层当因果编码器。对 CED 的一般形式，顶半部的全局 KV 及压缩权重可由编码器末层输出 H₂₀ 经对应投影得到。

$$C_l = H_{L/2} W^{KV}_l,\qquad Z_l = H_{L/2} W^{Z}_l,\quad l > L/2$$

其中 C 是 KV 条目，Z 是压缩权重。落到 V4.1-Flash 的 CSA2 配置，解码器只有 L20 是 Full 源层，m=1 时每个 token 对应一个条目，L21–39 共享该层全局 KV。每个解码层依然用自己的隐状态计算主 Q、局部 KV 和 MoE，因此保留逐层计算。

对长度为 N 的全新 prompt，生产路径分两步。

1. 20 层编码器处理全部 N 个 token，用末层输出投影出解码器的全局 KV。
2. 20 层解码器只对末尾 min(N, 128) 个 token 执行 Bounded Replay。回放片段内的 query 使用逐层 SWA 和可见的全局 KV，生成首步输出并为后续 decode 建好局部 KV。

【解读】例如 N=32,768，主干前向从 40×32,768 降到 20×32,768 + 20×128 个 token-层，约为 50.2%。这个比例不含全局 KV 投影、注意力随长度变化的代价和系统开销，不能换算为 TTFT。8B/16B 是报告给出的每 token 活跃参数口径。

SWA Bounded Replay 将局部注意力截断在最后 128 个回放 token 内，用近似状态换取小规模重算。解码器在每次 prefill 后建立局部状态。编码器在**全局前缀 KV 命中、局部 SWA KV 缺失**时，回放缓存前缀最后 128 个 token 补局部状态，复用前缀已有的全局 KV，并为未缓存后缀照常生成两种 KV。后训练会模拟回放以适应该路径，更详细的缓存语义见报告 §3.2。 [CED](https://arxiv.org/html/2609.19969v1#S2.SS2) · [SWA Bounded Replay](https://arxiv.org/html/2609.19969v1#S3.SS2)

**公开参考实现**的 `Transformer.forward` 逐层处理传入的 prefill token，`Attention._compress_kv` 从块内传入的 `x` 构造全局缓存。它能用于核对四个全局 KV 源层和跨层数据依赖。复现报告的计算节省需要引擎支持全局 KV 投影和解码器后缀回放，直接运行参考脚本会让整个 prefill 块经过 40 层。 [Transformer.forward](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1140) · [Attention._compress_kv](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L680)

### 6.1 示例：用一段 32,768-token 的数据库排障 prompt 走一遍

> 下面是过去一小时的数据库监控、慢查询日志和执行计划。请判断 09:42 的 p99 延迟突增最可能由什么引起，并给出三条证据。
> [监控、慢查询日志和执行计划]

【教学例子】假设完整 prompt 有 32,768 个 token，前缀缓存未命中。层号从 L0 开始，token 位置从 p1 开始。按技术报告的生产路径演示普通自回归解码。

```mermaid
flowchart TD
    subgraph PF["Prefill · 32,768 个 prompt token"]
        P["p1–p32768"] --> E["L0–19 跑全部 token"]
        E -->|"全部位置的 L19 输出"| K[("L20 全局主 KV + 索引 K<br/>32,768 个位置")]
        E -->|"送入末尾 128 个位置的 L19 输出"| D["L20–39 回放 p32641–p32768"]
        K -->|"全局注意力可按因果范围读取"| D
        D --> Y["用最后一个 prompt 位置的 logits 采样 y1"]
    end
    subgraph DC["首个 decode step · 处理 y1"]
        E1["y1 跑 L0–19"] -->|"y1 的 L19 输出"| D1["y1 跑 L20–39"]
        E1 -->|"同一份 L19 输出"| K1[("L20 追加 y1 的主 KV 与索引 K<br/>共 32,769 个位置")]
        K1 -->|"全局注意力读取"| D1
        D1 --> Y2["采样 y2"]
    end
    Y --> E1
    K -.->|"保留历史条目"| K1
```

**Prefill。** p1–p32640 只完整运行 L0–19，它们的 L19 输出仍为 L20 生成全局缓存条目。靠后的 128 个 query 可通过全局分支读取更早的历史。每个回放 query 都受因果掩码约束，例如 p32641 的可见全局范围是 p1–p32641。滑窗分支的起点另外截断在 p32641，借回放建立解码器各层的局部 KV。

**首个 decode step。** Prefill 已从 p32768 的输出采样出 y1。下一次前向把 y1 放在 p32769，使它独自经过 L0–39，再采样 y2。L20 从 y1 的 L19 输出得到一个新位置的主 KV 和索引 K，原有 32,768 个位置继续有效。由于编码器 L2、L8、L14 每两个 token 才形成一条，y1 暂存在未配对状态，y2 被送入模型时才补齐这一组。 [技术报告 §2.2、§3.2.2](https://arxiv.org/html/2609.19969v1#S2.SS2) · [官方配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/raw/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json)

**候选池的实际大小。** 在[固定参考实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py)中，`select_candidate_blocks` 强制保留最新可见位置所在的块。处理 y1 时，L20 已有 32,769 个位置，最后一块仅有 1 个位置。若其余块分数均有效，选出的 2,048 块包含 `2,047 × 8 + 1 = 16,377` 个位置，布尔掩码却要覆盖 32,769 个位置。此例只说明参考实现的布局。

**固定看 y1 这个 query。** L20 全量打分后，一边选自己的 Top-512，一边按块生成供四个 Reindex 层共用的候选池。L24 用自己的索引 Q 重新给池内位置打分，L25–27 直接沿用 L24 的选择。L28、L32、L36 分别为下一组重新选择，整段仍使用 L20 的缓存。

```mermaid
flowchart TD
    K[("L20 共享缓存<br/>主 KV 供注意力读取，索引 K 供打分")]
    K -->|"索引 K"| F["L20 用 y1 的索引 Q 做全量打分"]
    F --> T["L20 的 Top-512<br/>L20 使用，L21–23 复用"]
    F --> C["按块选出最多 16,384 个候选位置"]
    C --> R["L24、28、32、36 各用自己的索引 Q 重打分"]
    K -.->|"共用同一份索引 K"| R
    R --> G["L24 的 Top-K → L25–27<br/>L28 的 Top-K → L29–31<br/>L32 的 Top-K → L33–35<br/>L36 的 Top-K → L37–39"]
    T --> A["每层用自己的主 Q 和滑窗 KV<br/>按本组 Top-K 读取 L20 主 KV"]
    G --> A
```

假设 L20 的 Top-512 选中了靠前的 p801（延迟告警）和 p4610（查询切换到全表扫描）。同一个候选池还含 p12100（统计信息未刷新）。假设 L24 把 p801 换成 p12100，那么 L21–23 仍读取 p801，L25–27 则读取 p12100，两组都从 L20 主 KV 取数据。日志位置和选择结果均为教学设定。每层仍用自己的主 Q 和逐层 SWA KV，最终注意力输出可不同。处理下一个 query 时，L20 重建候选池与本组 Top-K，四个 Reindex 层再各自选择本组的 Top-K。 [技术报告 §2.3](https://arxiv.org/html/2609.19969v1#S2.SS3)

## 7. MoE 与路由

【原文】沿用 DeepSeekMoE 的"1 共享 + 细粒度路由"结构：每层 1 个共享专家 + 384 个路由专家，专家中间维 2304，SwiGLU 激活并在训练中做 clamp（阈值 10.0）。路由用 `sqrtsoftplus` 打分、`noaux_tc` 无辅助损失均衡、`norm_topk_prob` 归一化、`routed_scaling_factor=1.5`。

多模态带来一个结构性改动：**文本与图像 token 各维护一套 expert-wise 修正 bias**，路由选择时按模态取对应 bias，但权重仍用未加 bias 的原始分数；每步训练后两套 bias 按各自模态的专家负载独立更新。这避免了"图文混合负载互相掩盖、导致某一模态内部专家失衡"【原文】。

## 8. mHC：4 条残差流与单遍实现

【原文】mHC（Manifold-Constrained Hyper-Connections）维护 n=4 条并行残差流 X∈R^{n×d}，每块的更新为

$$X_{l+1} = B_l X_l + C_l F_l(A_l X_l),\quad (A_l,B_l,C_l)=H(X_l)$$

A、B、C 是由当前流预测的 token 级系数（B 为 n×n 混合矩阵，经 Sinkhorn 归一化为双随机）。原实现串行执行残差更新、系数预测和输入混合三个 kernel，计入输入 pre-norm 后，激活访存为理想下界的 2 倍。 [mHC 论文](https://arxiv.org/abs/2512.24880) · [V4.1 技术报告 §2.4.1](https://arxiv.org/html/2609.19969v1#S2.SS4)

**Single-Pass mHC** 把输入混合系数错位一个块（用 A_{l−1} 而不是 A_l），消除了"输入混合要等全维归约完成"的依赖，使每块 X_l 一次读入即可同时完成残差更新、输入混合与系数预测；部署侧融合成 **Mega-mHC** 单核，访存降到 (2n+2)d，达到理想下界。系数错位带来可忽略的质量损失，且只改变"哪组系数被哪块使用"，预训练仍可用多核实现【原文】。

代价是每层多出约 1M 参数（hc_fn 24×20480 ×2 组等），40 层共约 39M，占比很小。

## 9. Engram：196B 的"条件记忆"

【原文】Engram 是条件记忆模块，把"记忆"从"计算"中解耦：对输入 token 做 tokenizer 压缩后，用多头哈希查 N-gram 表，经上下文感知门控后以多分支接入残差流。V4.1 相对原始设计做两处修改：去掉短因果卷积（收益不抵推理栈复杂度）；embedding 更新改为 momentum + Sinkhorn 平衡（见第 12 节）。

配置：196B 参数**均分到两个模块**（第 1、14 层）；每个模块 N-gram 阶数 {2,3,4}、8 个哈希头、每阶总 embedding 维 2048；每个头一张约 16M 条目的表，表长为互不相同的素数；表与 key/value 投影都用 FP8。查找索引只依赖输入 token 序列，因此推理时可**确定性寻址、后台 RDMA 预取**，第一个模块的预取与第一个 Transformer 块的计算重叠。

## 10. DSpark：分离训练的投机解码

【原文】DSpark 由 3 个 draft Transformer 块组成（窗口 128）：一次前向并行给出 5 个草稿位置的基础 logits，轻量 **Markov head** 建模草稿 token 间依赖，**confidence head** 预测逐位置条件接受概率并估计前缀存活概率；调度器结合这些估计与引擎吞吐曲线，为每个请求动态选择验证长度，以最大化系统级 token 吞吐。

与 DeepSeek-V3 的 MTP 的关键区别：MTP 在预训练中与骨干联合训练；**DSpark 在预训练之后单独训练，骨干冻结**；后训练阶段继续训练 DSpark，但梯度不回传骨干，从而跟上策略演化，同时服务在线推理与 RL/OPD 的 rollout。参考实现里 3 个 draft 块挂在 `mtp.*` 命名空间，第 0 块有 `main_proj`（把第 37–39 层 hidden 拼起来投到 d），最后一块有 markov/confidence head 和共享 embedding/head。

DSpark 本身约 14B 参数（3 块 × 约 4.7B，draft 层用 128 个路由专家、每 token 激活 3 个），因此不计入 552B 骨干，但包含在 763B 总参数里。更细的算法与验证调度推导见本项目的 [DSpark 论文笔记](DSpark_Confidence-Scheduled_Speculative_Decoding_with_Semi-Autoregressive_Generation_summary.md)。

## 11. 视觉通路

【原文】DeepSeek-ViT 从零训练：ViT 结构 + **2D-RoPE**（支持任意分辨率）、patch embedding 用线性投影（兼容 Muon）、RMSNorm、SwiGLU、3×3 pixel-unshuffle（token 数降为 1/9，支持约 1344×1344 输入）。训练分两段：SigLIP sigmoid 对比学习（约 47B 图文对，分辨率限 224²）→ 接一个 4B MoE LLM 做自回归微调（236B token，分辨率 544²–1344²），之后丢弃 LLM 只保留视觉编码器。

接入语言模型时：32 层 ViT（d=1024）输出经 2 层 MLP projector（`aligner.w1: [5120, 9216]`，即 9×1024 → 5120；`w2: [5120, 5120]`）映射到 5120 维，替换图像占位 token；图像起止/换行用三个可学习 embedding。多模态从语言模型预训练一开始就联合训练。

## 12. 量化与训练配方

**量化**（weight 头信息核对）：
- 线性层权重以 FP8 E4M3 存储，32×32 block，E8M0 scale，动态激活量化。
- 路由专家以 **FP4 E2M1 打包**存储在 I8 容器中：例如 `layers.6.ffn.experts.0.w1.weight` 形状 `[2304, 2560]`（逻辑 5120 输入的一半字节），scale `[2304, 160]`（5120/32）。共享专家保持 FP8。
- **main KV 用 FP4**：QAT 在后训练阶段引入，量化发生在 RoPE 之后；格式为 E2M1 + 每 16 通道一个 E4M3 scale（NVFP4 去掉第二级 global scale），量程足够（最大幅值约 10，理论上界 22.6）。SWA KV 因对量化敏感保留 FP8。相对 V4 的 FP8 main KV，存储再减半。
- FP4 indexer Q/K（V4 已有）继续保留，加速索引计算。

**训练**：45T 多模态 token；batch 恒为 100.6M token；学习率 2.6e-4 预热后保持到 28T，28T–40T 余弦衰减到 2.6e-5，之后恒定；64K 序列预训练，34T token 起扩到 1M。优化器：线性层用 Muon（Query/Key 用 **head-wise Muon**，不同头不同预条件器），RMSNorm 等非矩阵参数用 AdamW，Engram 表 / token embedding / 预测头用 **momentum + Sinkhorn 平衡更新**（只需 momentum buffer，实测优于 Adam）；Engram 学习率 ×5。负载均衡 bias 更新速度 0.001（图文各一套），并保留 1e-4 的序列级均衡损失防止单序列极端失衡。

**推理系统**：Reuse 模式层在 prefill 只需 15 个 kernel、decode 11 个；关键融合核包括 FlashMLA 的 fused-RoPE-attention-RoPE-cast、DeepGEMM 的 Mega-Gate/Mega-mHC/Mega-MoE、TileKernels、DeepSelect 的 TopK。部署用 Encoder–Prefill–Decode（EPD）分离，视觉编码/prefill/decode 独立扩缩并重叠执行。

## 13. 与 DeepSeek-V4-Flash 的结构对比

【原文 + 配置对比】

| 维度 | DeepSeek-V4-Flash | DeepSeek-V4.1-Flash |
| --- | --- | --- |
| 语言层数 | 43（42 主干 + 1 MTP） | 40（20 encoder + 20 decoder）+ 3 DSpark |
| 隐藏维 | 4096 | 5120 |
| 路由专家 / 激活 | 256 / 6，专家中间维 2048 | 384 / 6，专家中间维 2304 |
| 注意力 | CSA/HCA 交替（压缩比 4 与 128） | CSA2，压缩比 0/2/1，Full/Reindex/Reuse 三模式 |
| 索引头 | 64 | 32 |
| 跨层复用 | 无 | main KV、indexer K、Top-K 选择、候选池 |
| KV 精度 | FP8 main KV + FP4 indexer | **FP4 main KV** + FP4 indexer |
| 全局 KV/token | 约 3.6 kB（依据报告的近似倍数） | **890 B**（约 1/4） |
| 持久 KV | SWA KV 也持久化 | 不存 SWA KV，约 1/8 |
| 骨干参数 / 激活 | 284B / 13B | 552B / 8B(prefill)、16B(decode) |
| 记忆模块 | 无（有 hash 层） | Engram 196B |
| 投机解码 | 原生 MTP-1 | DSpark 3 层、块 5 |
| 多模态 | 无（纯文本） | DeepSeek-ViT 32 层 + aligner |

V4.1-Flash 增大了隐藏宽度、单专家宽度和专家总数，骨干参数由 284B 增至 552B。用 CED 跳过大部分 prompt 在解码器的计算后，其 prefill 活跃参数从 13B 降到 8B，decode 则从 13B 升到 16B。前缀缓存未命中且输入占比高时，CED 的收益更有机会反映在请求成本上。【解读】

## 14. 参数账本

【解读】以下按主要矩阵估算数量级。官方骨干、条件记忆的标称规模和 HF 检查点统计分开列出。保留到小数位是为了复算各项，整表没有逐张量对账。

**视觉分项复算（2026-12-12）。** 按[固定的 vision.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/vision.py)和[配置快照](sources/2026-12-01/model_metadata.json)，令视觉宽度 d=1024、MLP 中间维 m=2816、语言宽度 h=5120。每个视觉块含 QKV 和输出矩阵、SwiGLU 的三个矩阵、注意力的 4d 偏置及两组 RMSNorm 权重。计入 patch 投影、末端 RMSNorm 和两层带偏置的 aligner，不含独立的图像特殊 token embedding。

```text
ViT     = (3 × 14² + 1)d + 32 × (4d² + 3dm + 6d) + d = 411,842,560
aligner = (9d + 1)h + (h + 1)h                       =  73,410,560
合计    = 485,253,120 个参数
```

| 组件 | 参数量 | 说明 |
| --- | --- | --- |
| 注意力（40 层） | ≈5.1B | q_a/q_b、wkv、分组 wo_a/wo_b，约 126.6M/层 |
| mHC（40 层） | ≈39M | 约 0.98M/层 |
| MoE（40 层） | ≈545B | 384 路由 × 35.4M + 共享 35.4M + gate，约 13.63B/层 |
| Compressor + Indexer | ≈62M | 仅 4 个 KV 源层 / 8 个索引源层 |
| Token embedding + 输出头 | ≈1.3B | 129,280 × 5120 ×2（不绑定） |
| 视觉编码器 + aligner | ≈0.485B | 32 层 ViT 与两层投影，见上式 |
| **骨干小计（含视觉，不含 Engram/DSpark）** | **≈552B** | 上面各行显示值之和约 551.986B，与官方标称规模相符 |
| Engram | 标称 196B | 按配置仅查表权重 `(384006168 + 384016682) × 256` 约 196.614B，另有投影等 |
| DSpark（3 块） | ≈14.1B | draft 专用，128 专家 top-3 |
| **检查点总量（HF 元数据）** | **763,205,315,794** | 独立读取的统计值，不能用取整后的各模块数字精确还原 |

激活量估算：每层约 377M（6 个路由专家约 212M + 共享专家约 35.4M + 注意力约 126.6M + mHC 等）。乘以主要执行的层数得到 decode 约 15.1B、prefill 约 7.5B，为报告的 16B/8B 提供数量级解释。参数小计按主要矩阵近似，公开模型卡显示 763B。 [原版模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [1017 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)

## 15. 设计取舍与边界（【推断】，需实测验证）

1. **解码器共享全局记忆**。L20 从编码器末层投影出一份全局 KV，其余 19 个解码层共用。逐层主 Q、局部 SWA 和间歇 Reindex 允许各层用不同方式读取。公开材料尚未给出针对多层全局推理的单项消融。
2. **全局缓存容量随上下文线性增长**。一条百万 token 长请求需要约 890 MB 的全局缓存，高并发下仍需按活跃序列及实际分片、分页方式估算 HBM。
3. **FP4 KV 的精度边界**：官方称去掉 NVFP4 第二级 global scale 后无可测精度下降，依据是量程分析（最大幅值约 10 vs 上界 22.6）与实验结果；对分布外/极端激活的稳健性需要独立复现。
4. **Engram 只读取哈希定位的表项**。报告的生产系统可从主机内存用 RDMA 预取。公开参考脚本把模型建在 CUDA 设备上，Engram 表使用按词表分片的 `ParallelEngramEmbedding`，延迟与容量需要结合实际放置、带宽和预取实现估算。 [报告 §2.4.2](https://arxiv.org/html/2609.19969v1#S2.SS4) · [参考脚本](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/generate.py#L122)
5. **DSpark 的收益受引擎与负载影响**。独立 DSpark 论文在 V4-Flash-preview 真实流量上，对照 MTP-1 并匹配系统总吞吐时，报告单用户生成速度提高 60%–85%。V4.1-Flash 的实际生成收益需用其部署路径验证。 [DSpark 论文 §5.4](https://arxiv.org/html/2607.05147v1#S5.SS4)
6. **层次化索引器的收益依赖候选池命中**：第一个 Full 层仍全量扫描；若后续层的真实 Top-K 大量落在候选池外，质量与成本之间需要重新权衡（论文称训练与推理同分布以缓解）。

## 16. 官方评测及其口径

- 报告图 2 按 BF16、FP8、FP4 的相对权重 1、0.5、0.25 折算 FLOPs。上下文从 4K 增至 1M 时，单 token decode 的这一估算上升约 25%。四个 Full 层仍扫描因果可见的全局条目，decode 用时取决于内核、权重与缓存带宽等因素。 [技术报告图 2](https://arxiv.org/html/2609.19969v1)
- 报告表 1 在同一评测设定下比较 Base 检查点。V4-Flash-Base → V4.1-Flash-Base 的 HumanEval 为 69.5 → 79.4，LongBench-V2 为 44.7 → 45.2，MGSM 为 85.7 → 80.2。评测比较的是整模型，训练数据、容量和架构均有变化。 [技术报告 §4.3](https://arxiv.org/html/2609.19969v1#S4.SS3)

## 17. 参考资料

- 技术报告：[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf)（51 页；架构见 §2，KV/部署见 §3.2，预训练配置见 §4.2）
- 模型卡与权重：[deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
- 配置：[config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/raw/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json)；推理参考实现：`inference/model.py`、`inference/kernel.py`、`inference/engram.py`、`inference/vision.py`
- 前代对照：[DeepSeek-V4-Flash config](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/main/config.json)
- 项目内相关笔记：[DSpark 论文笔记](DSpark_Confidence-Scheduled_Speculative_Decoding_with_Semi-Autoregressive_Generation_summary.md)、[vLLM 推理计算与通信库清单](vLLM_推理计算与通信库清单.md)
