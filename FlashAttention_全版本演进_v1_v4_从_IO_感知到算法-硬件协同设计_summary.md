# FlashAttention 全版本演进：v1 → v4，从 IO 感知到算法-硬件协同设计

本笔记以 chengenbao 的文章为主线，按 FlashAttention 版本持续整理。v1 记录符号、标准 attention 对照、HBM 读写、tile 和 online softmax 基础。v2 从减少非矩阵乘法运算入手，对照两版 online softmax 的状态与归一化时机。后续问题继续整合到对应版本章节。[技术文章](https://chengenbao.github.io/notes/flashattention/)、[官方代码仓库](https://github.com/Dao-AILab/flash-attention)

## FlashAttention v1

本节以 Dao 等人 NeurIPS 2022 论文 Algorithm 1 的前向计算为主，结合标准 attention 解释计算量与数据搬运。符号说明与教学例子服务于本节推导，循环顺序、状态读写及复杂度以 v1 论文为准。[FlashAttention v1 论文](https://arxiv.org/html/2205.14135)

### N、d 与矩阵形状

| 符号 | 含义 | 由什么决定 |
| --- | --- | --- |
| $N$ | 当前这次 self-attention 的序列长度，即有多少个 token 位置参与计算 | 输入经过 tokenizer 后的 token 数，以及模型本轮实际处理的序列范围 |
| $d$ | 单个 attention head 中一个 query/key 向量的长度，论文也令 value 向量具有相同长度 | 模型的 attention 结构配置 |

一个 token 在每个 head 中各有一个 query 向量 $q_i$、key 向量 $k_i$ 和 value 向量 $v_i$，每个向量包含 $d$ 个数。把 $N$ 个 token 的向量逐行放在一起，就得到 $Q,K,V\in\mathbb R^{N\times d}$。$N$ 数的是行数，$d$ 数的是每一行有多少个分量。token 数应按实际分词结果计，中文字符、英文单词与 token 的对应关系依赖 tokenizer。[论文 §2.2](https://arxiv.org/html/2205.14135#S2.SS2)

**形状教学例子。** 假设输入有 4 个 token，一个 head 的向量长度为 3，即 $N=4,d=3$。

$$
Q=
\begin{bmatrix}
q_{11}&q_{12}&q_{13}\\
q_{21}&q_{22}&q_{23}\\
q_{31}&q_{32}&q_{33}\\
q_{41}&q_{42}&q_{43}
\end{bmatrix}_{4\times3},
\qquad
\underbrace{Q}_{4\times3}
\underbrace{K^\top}_{3\times4}
=\underbrace{QK^\top}_{4\times4}.
$$

第 $i$ 行对应第 $i$ 个 token。分数 $s_{ij}=q_i\cdot k_j/\sqrt d$ 表示第 $i$ 个 query 与第 $j$ 个 key 的匹配程度。例如 $q_1=[1,2,3]$、$k_2=[4,5,6]$ 时，点积为 $1\times4+2\times5+3\times6=32$，缩放后的 $s_{12}=32/\sqrt3$。每对 query–key 输出一个分数，4 个 query 各对应 4 个 key，所以 $S$ 和 $P$ 各有 $4\times4=16$ 个元素。$P$ 的一行给出该 query 对各 value 的权重，再计算 $(4\times4)(4\times3)$ 得到 $O\in\mathbb R^{4\times3}$。因此，$Nd$ 是一个输入或输出矩阵的元素数，$N^2$ 是一张分数或权重矩阵的元素数，而 $N^2d$ 来自 $N^2$ 次长度为 $d$ 的点积。

在常规多头注意力中，常见配置关系为 $d=d_{\mathrm{model}}/h$，其中 $h$ 为 query heads 数。例如隐藏维度 4096、32 个 query heads 时，常见 head 维度为 128。这个关系依赖模型配置，实际阅读配置时应核对 head dimension。本笔记采用 query 长度与 key/value 长度都为 $N$ 的 self-attention 情形。decode 等场景可以有不同的 query 与 KV 长度，此时分数矩阵的形状为 $N_q\times N_{kv}$。

### 标准 attention 的计算量与 HBM 访问量

以单个 attention head 为例，序列长为 $N$，每个 head 的维度为 $d$。标准的三阶段实现先计算分数 $S=QK^\top/\sqrt d$，再计算 $P=\operatorname{softmax}(S)$，最后计算 $O=PV$。如果每个阶段各用一个 kernel，$S$ 和 $P$ 都要经过一次 HBM 写出和一次读回。两者各有 $N^2$ 个元素，合计有 $4N^2$ 次中间元素读写，另有 $Q,K,V,O$ 的读写。这是论文 Algorithm 0 的两级内存模型。[论文附录 C，Theorem 2 的证明](https://arxiv.org/html/2205.14135#A3)

文章将标准 attention 的 HBM 访问量写为 $\Theta(N^2d)$，与 v1 论文 Theorem 2 的口径不一致。对 $QK^\top$，有 $N^2$ 对 query–key，每对计算一个长度为 $d$ 的点积，所以计算量为 $\Theta(N^2d)$。每个点积最终产生一个分数，分数矩阵总共有 $N^2$ 个元素。矩阵乘法的分块复用让一次加载的输入参与多个乘加，乘加次数与 HBM 读取次数之间没有一一对应关系。[论文 §2.2 与 §3.2](https://arxiv.org/html/2205.14135#S3.SS2)

论文对标准三阶段实现做如下逻辑数据流计数，单位为元素。这里暂时忽略实际 GEMM 的分块重复加载和缓存效应。

| 阶段 | 读入 | 写出 | 元素搬运量 |
| --- | --- | --- | --- |
| $S=QK^\top/\sqrt d$ | $Q,K$ 各 $Nd$ | $S$ 有 $N^2$ | $2Nd+N^2$ |
| $P=\operatorname{softmax}(S)$ | $S$ 有 $N^2$ | $P$ 有 $N^2$ | $2N^2$ |
| $O=PV$ | $P$ 有 $N^2$，$V$ 有 $Nd$ | $O$ 有 $Nd$ | $N^2+2Nd$ |
| 合计 | | | $4Nd+4N^2=\Theta(Nd+N^2)$ |

如果每个 query–key 对都重新从 HBM 读取两个长度为 $d$ 的向量，确实可以得到 $\Theta(N^2d)$ 量级的读取。这描述一种缺乏输入复用的执行方式。论文 Algorithm 0 则按上表统计三阶段输入输出的访问量。真实设备上的 HBM 字节数还取决于 GEMM 分块、L2 命中率、数据类型和实现，测量时应说明这些条件。[论文附录 C，Theorem 2 的证明](https://arxiv.org/html/2205.14135#A3)

### Tiling、HBM 读写与 tile 生命周期

v1 把这三个阶段融合进同一个 kernel。每次用 $Q_i,K_j$ 先在片上算出 $B_r\times B_c$ 的分数块 $S_{ij}$，再把该块的临时指数权重乘上 $V_j$，立即并入当前输出。在线 softmax 把已处理分数对最终输出的贡献归并到每个 query 行的最大值 $m$、指数和 $\ell$、部分输出向量 $O$。分数块和临时权重用完即可释放片上空间，完整的 $S,P$ 无需进入 HBM。[论文 §3.1，Algorithm 1](https://arxiv.org/html/2205.14135#S3.SS1)

| 对象 | 位置与生命周期 |
| --- | --- |
| 尚未加载的输入块 $Q_i,K_j,V_j$ | 已作为原始输入张量的一部分存在 HBM。逻辑切块只决定加载哪些行。 |
| 尚未处理的分数块 $S_{ij}$ | 还没有生成。轮到该组合后在片上计算。 |
| 当前块的临时指数权重 | 在片上生成，用来更新 $\ell_i$ 和 $O_i$，本次合并后即可释放。全局归一化的概率矩阵 $P$ 无需显式生成。 |
| 尚未完成的输出块 $O_i$ | 论文 Algorithm 1 将 $O_i,m_i,\ell_i$ 初始化在 HBM。每轮固定一对 $K_j,V_j$，内层依次加载各 $Q_i$ 及其状态，更新后写回，供下一轮 K/V 继续使用。整组跨轮状态共有 $Nd+2N$ 个元素。 |

**两块 Q × 两块 K/V 的教学例子。** 第一轮把 $K_1,V_1$ 加载到片上，先后计算 $S_{11}$ 和 $S_{21}$，更新并写回 $Q_1,Q_2$ 各自的部分输出和统计量。此时 $K_2,V_2$ 还在 HBM，$S_{12},S_{22}$ 尚未生成。第二轮把 $K_2,V_2$ 加载到片上，再分别读回两组部分状态，合并 $S_{12},S_{22}$ 对应的贡献，得到最终 $O_1,O_2$。[论文 Algorithm 1，第 5–13 行](https://arxiv.org/html/2205.14135#S3.SS1)

文章第 2 节以单个 $Q_i$ 为视角描述它如何遍历 K/V，适合看递推关系。分析 v1 的搬运顺序时，以论文 Algorithm 1 的 K/V 外循环、Q 内循环为准。表中的位置是论文两级内存模型的描述，实际 kernel 的寄存器、共享内存和 L2 流量取决于具体实现与硬件。[文章 §2](https://chengenbao.github.io/notes/flashattention/)、[论文 Algorithm 1](https://arxiv.org/html/2205.14135#S3.SS1)

### Online softmax 的逐块更新

先固定一行 query。设它对各 key 的缩放后分数为 $s_1,\ldots,s_N$，对应的 value 向量为 $v_1,\ldots,v_N$，softmax 与 attention 输出满足

$$
p_k=\frac{e^{s_k-m}}{\sum_t e^{s_t-m}},\qquad
O=\sum_k p_kv_k=
\frac{\sum_k e^{s_k-m}v_k}{\sum_k e^{s_k-m}},
\qquad m=\max_k s_k.
$$

减去最大值让所有指数的输入小于等于零，可以避免很大的正数取指数导致溢出。分子与分母都乘上了相同的 $e^{-m}$，所以比值保持不变。分块计算时，尚未处理的 key 还可能带来更大的最大值和更多分母项，需要逐块修正已处理部分的贡献。[论文 §3.1](https://arxiv.org/html/2205.14135#S3.SS1)

对每行 query 保留三个状态，$m$ 为已处理分数的最大值，$\ell=\sum_{\mathrm{old}}e^{s_k-m}$ 为当前指数和，$O$ 为只考虑已处理 key 时归一化得到的部分输出。$\ell O$ 就是旧的加权分子。令新块为 $j$，并计算

$$
m'=\max(m,\max_{k\in j}s_k),\qquad
\alpha=e^{m-m'},\qquad
w_k=e^{s_k-m'}\quad(k\in j).
$$

随后更新分母和部分输出

$$
\ell'=\alpha\ell+\sum_{k\in j}w_k,\qquad
O'=\frac{\alpha\ell O+\sum_{k\in j}w_kv_k}{\ell'}.
$$

这一步的依据是 $e^{s_k-m'}=e^{s_k-m}e^{m-m'}$。全部旧项都乘同一个 $\alpha$，所以可以直接缩放旧分母 $\ell$ 和旧分子 $\ell O$，再加入新块的贡献。旧分数及其指数权重用完即可释放。处理完所有 key 块，最后的 $O$ 就是完整输出。这里的 $w_k$ 是相对当前最大值的未归一化指数权重，最终每个 key 的概率由完整分母确定。FlashAttention 直接得到加权输出，因此完整概率矩阵无需显式保存。[论文 Algorithm 1](https://arxiv.org/html/2205.14135#S3.SS1)

#### 两个 key 的教学例子

设一个 query 对两个 key 的分数分别为 1 和 3，value 为标量 10 和 20，每块只放一个 key。这个例子用标量简化输出向量，向量情形对每个分量做同样的缩放和累加。

| 步骤 | $m$ | $\ell$ | 部分输出 $O$ |
| --- | --- | --- | --- |
| 处理第一个 key | $1$ | $e^{1-1}=1$ | $10$ |
| 处理第二个 key | $3$ | $e^{-2}\times1+1\approx1.135335$ | $(e^{-2}\times10+20)/(e^{-2}+1)\approx18.807971$ |

第二块到来时最大值从 1 增至 3，旧指数权重从 1 修正为 $e^{1-3}=e^{-2}\approx0.135335$。把两个 key 一起做 softmax，会得到概率约 $[0.119203,0.880797]$，加权输出 $0.119203\times10+0.880797\times20\approx18.807971$，与逐块更新一致。第一块的部分输出 10 会随着新块加入而被修正。

论文 Algorithm 1 先基于新块自身的最大值计算临时指数权重，再把新旧两部分换算到 $m'$，与上述递推代数等价。论文保存的是归一化后的部分 $O$。也可以为讲解定义加权分子 $A=\ell O$，写成 $A'=\alpha A+\sum w_kv_k$、$\ell'=\alpha\ell+\sum w_k$，最后 $O=A/\ell$。这一改写有助于理解分子分母如何合并，v1 的状态保存仍按 Algorithm 1 描述。[论文 §3.1 与 Algorithm 1](https://arxiv.org/html/2205.14135#S3.SS1)

### tile 大小的容量约束与选择

主要由可用于当前计算块的片上容量、head 维度 $d$ 和 kernel 的执行效率共同决定。先定义两条切块轴，$B_r$ 是本次处理的 query 行数，$B_c$ 是本次处理的 key/value 行数。于是 $Q_i,O_i$ 的形状为 $B_r\times d$，$K_j,V_j$ 为 $B_c\times d$，分数块与临时权重块为 $B_r\times B_c$。例如 $d=64,B_r=64,B_c=128$ 时，一次计算 64 个 query 对 128 个 key 的分数，共 8192 个分数。这只是形状示例。[论文 Algorithm 1](https://arxiv.org/html/2205.14135#S3.SS1)

论文附录 C 从三类同时需要的工作数据得到容量约束

$$
B_cd=O(M),\qquad B_rd=O(M),\qquad B_rB_c=O(M).
$$

前两项分别限制输入和输出块，最后一项限制分数及临时权重块。合计工作空间还要考虑各缓冲区的份数、统计量和复用时机。由此可选择 $B_c=\Theta(M/d)$，再令 $B_r=\Theta(\min(M/d,M/B_c))=\Theta(\min(M/d,d))$。Algorithm 1 的具体写法是

$$
B_c=\left\lceil\frac{M}{4d}\right\rceil,\qquad
B_r=\min\left(\left\lceil\frac{M}{4d}\right\rceil,d\right).
$$

其中常数 4 属于论文的容量分配与渐近分析。落实到 CUDA kernel 时，必须按实际数据类型、存储位置和数据生命周期核算字节数。比如 FP16 输入与 FP32 累加需要不同的每元素字节数，寄存器上限和共享内存上限也要分别满足。[论文 Algorithm 1 与附录 C](https://arxiv.org/html/2205.14135#A3)

在 v1 的 K/V 外循环中，增大 $B_c$ 能减少外层轮数 $\lceil N/B_c\rceil$，从而减少 $Q,O,m,\ell$ 的反复读写。增大 tile 同时会占用更多片上资源，影响能同时执行的工作块数量。实际选择还需要考虑矩阵乘法指令的分块与对齐、warp 分工、流水线缓冲、序列长度和 mask。工程上通常在满足容量与布局约束的若干候选形状间实测选择。论文 Figure 2 也显示，块增大到一定程度后，耗时会转由计算等因素限制。[论文 §3.2，Figure 2](https://arxiv.org/html/2205.14135#S3.SS2)

### v1 的 HBM 访问量与计算量

按论文 Theorem 2，$M$ 以可容纳的元素数计，在 $d\le M\le Nd$ 的范围内，v1 的 K/V 每个元素只加载一次。取 $B_c=\Theta(M/d)$，$T_c=\lceil N/B_c\rceil=\Theta(Nd/M)$，每轮扫描所有 $Q$ 并读写 $O,m,\ell$，花费 $\Theta(Nd)$，因此总计

$$
\Theta(Nd+NdT_c)=\Theta(N^2d^2/M).
$$

在常见的 $N\gg d$、$M\gg d^2$ 条件下，搬运量大幅减少。稠密前向的计算量仍为 $\Theta(N^2d)$。论文给出的额外 HBM 空间为 $O(N)$，这项空间口径排除了输入和输出，因而部分 $O$ 的 $Nd$ 个元素计入输出缓冲区。[论文 §3.2 与附录 C](https://arxiv.org/html/2205.14135#S3.SS2)

稠密前向中，两次大矩阵乘法的主导计算量保持 $\Theta(N^2d)$。v1 增加了逐块维护统计量、缩放旧输出等操作，具体 FLOP 数会随实现与 tile 配置变化。它通过 tiling、在线 softmax 和 kernel 融合，大幅减少完整 $S,P$ 的 HBM 搬运及存储，取得加速。按实数代数递推与完整 attention 等价，有限精度下的运算顺序变化会带来舍入差异。训练反向还会重算分数与权重，从而增加部分计算量并节省读写。[论文 §3.1，Theorem 1 与 Figure 2](https://arxiv.org/html/2205.14135#S3.SS1)

论文 Figure 2 的 A100 测量用于佐证 IO 对耗时的影响。在 GPT-2 medium、序列长 1024、head dim 64、16 个 heads 和 batch size 64 的条件下，attention 前向加反向的 HBM 读写由 40.3 GB 降至 4.4 GB，耗时由 41.7 ms 降至 7.3 ms。这组数字同时包含反向实现的收益。[论文 Figure 2](https://arxiv.org/html/2205.14135#S3.SS2)

## FlashAttention v2

本节当前聚焦前向中的非矩阵乘法运算优化，结合 v1 的 online softmax 继续推导。主要依据 FlashAttention-2 论文 §3.1.1，以及官方 v2.0.0 实现的输出累加与最终归一化代码。[FlashAttention-2 论文](https://arxiv.org/html/2307.08691#S3.SS1.SSS1)、[官方 v2.0.0 前向 kernel](https://github.com/Dao-AILab/flash-attention/blob/v2.0.0/csrc/flash_attn/src/flash_fwd_kernel.h)

### 减少非矩阵乘法运算

v2 在处理 K/V 块的循环中维护加权分子，等所有块处理完后再统一除以分母。v1 的递推维护已归一化的部分输出，每处理一个块就需要对它归一化。这一状态表示的改变减少了输出向量上的逐元素缩放。两次大矩阵乘法仍然承担分数计算与 value 加权，online softmax 中的最大值、指数和等统计量继续逐块更新。[论文 §3.1.1](https://arxiv.org/html/2307.08691#S3.SS1.SSS1)

#### 从加权平均理解分子和分母

固定一个 query，设已经处理的 key 集合为 $\mathcal K$。它们的缩放后分数为 $s_k$，value 为 $v_k$，定义

$$
m=\max_{k\in\mathcal K}s_k,\qquad
w_k=e^{s_k-m},\qquad
\ell=\sum_{k\in\mathcal K}w_k,\qquad
A=\sum_{k\in\mathcal K}w_kv_k.
$$

那么部分 attention 输出为 $O=A/\ell$。$\ell$ 表示权重总和，$A$ 表示 value 的加权和，$O$ 表示加权平均。$m,\ell$ 每行各是一个标量，$A,O$ 每行各是一个 $d$ 维向量。下面的标量 value 例子用于简化算术，向量情形逐分量计算即可。v2 累加的 $A$ 对应论文中的未归一化输出累加器。[论文 §2.3.1 与 §3.1.1](https://arxiv.org/html/2307.08691#S3.SS1.SSS1)

#### 新块改变最大值后，怎样继续合并？

新块的最大分数可能超过旧最大值。统一采用新的最大值

$$
m'=\max(m,\max_{\mathrm{new}}s_k),\qquad
\alpha=e^{m-m'}.
$$

旧权重原来按 $m$ 计算，改用 $m'$ 后，每个旧项满足

$$
e^{s_k-m'}=e^{s_k-m}e^{m-m'}=\alpha w_k.
$$

所有旧权重都乘同一个 $\alpha$，因此旧分母和旧加权分子也都乘它。新块中的权重直接用 $w'_k=e^{s_k-m'}$ 计算，合并得到

$$
\ell'=\alpha\ell+\sum_{\mathrm{new}}w'_k,\qquad
A'=\alpha A+\sum_{\mathrm{new}}w'_kv_k.
$$

这个递推在每轮结束时保持 $A'=\sum_{\mathrm{all\ processed}}e^{s_k-m'}v_k$ 和 $\ell'=\sum_{\mathrm{all\ processed}}e^{s_k-m'}$，即两者始终使用同一个指数缩放基准。因为 $m'\ge m$，$\alpha\le1$，旧贡献随最大值上升而缩小。减最大值与除分母有不同作用，前者保持指数计算的数值稳定，后者把加权和转换为加权平均。[官方 v2.0.0，softmax_rescale_o](https://github.com/Dao-AILab/flash-attention/blob/v2.0.0/csrc/flash_attn/src/flash_fwd_kernel.h#L64)

#### v1 与 v2 在哪里分开？

v1 维护 $O=A/\ell$，所以在合并新块时，旧分子可写为 $\ell O$，更新公式为

$$
O'=\frac{\alpha\ell O+\sum_{\mathrm{new}}w'_kv_k}{\ell'}.
$$

v2 直接把分子保留为累加器 $A$。将上式两边乘以 $\ell'$，可见

$$
A'=\ell'O'
=\alpha\ell O+\sum_{\mathrm{new}}w'_kv_k
=\alpha A+\sum_{\mathrm{new}}w'_kv_k.
$$

于是循环中只更新 $m,\ell,A$。所有 K/V 块处理完，再执行一次 $O=A/\ell$。

| 项目 | v1 的归一化部分输出表示 | v2 的加权分子表示 |
| --- | --- | --- |
| 每轮保留的输出状态 | $O=A/\ell$ | $A$ |
| 旧贡献的表示 | $\alpha\ell O$ | $\alpha A$ |
| 输出除以当前分母 | 每处理一个块时执行 | 所有块处理完后执行一次 |
| 最大值与指数和 | 逐块更新 | 逐块更新 |
| 最大值变化引起的旧贡献缩放 | 需要 | 需要 |

从代数上看，v1 中间得到的 $O$ 在下一轮要以 $\ell O$ 的形式参与合并，v2 把这部分分子直接保留下来。实际 kernel 可以合并缩放系数，具体指令不会与公式中的每个乘除符号逐一对应。[论文 §3.1.1](https://arxiv.org/html/2307.08691#S3.SS1.SSS1)

#### 同一组数值走完 v1 和 v2

设一个 query 对 4 个 key 的分数为 $[1,1,3,3]$，对应的标量 value 为 $[10,20,30,40]$。每块包含两个 key。

第一块的两个分数都是 1，所以 $m_1=1$，指数权重为 $[1,1]$，得到

$$
\ell_1=2,\qquad A_1=10+20=30,\qquad O_1=30/2=15.
$$

第二块到来后，$m_2=3$，旧权重的修正系数为 $\alpha=e^{1-3}=e^{-2}\approx0.135335$。旧权重一起缩放为 $[e^{-2},e^{-2}]$，新权重为 $[1,1]$，所以

$$
\ell_2=2e^{-2}+2\approx2.270671,\qquad
A_2=30e^{-2}+30+40\approx74.060058.
$$

| 时刻 | v1 的输出状态 | v2 的输出状态 |
| --- | --- | --- |
| 第一块结束 | $O_1=30/2=15$ | $A_1=30$，同时保留 $\ell_1=2$ |
| 第二块结束 | $O_2=(e^{-2}\times2\times15+70)/(2e^{-2}+2)$ | $A_2=e^{-2}\times30+70$，同时保留 $\ell_2=2e^{-2}+2$ |
| 全部块结束 | 已得到 $O_2\approx32.615942$ | 执行 $A_2/\ell_2\approx32.615942$ |

v1 第一轮形成加权平均 15，第二轮按 $2\times15$ 恢复旧分子参与合并。v2 第一轮保留加权和 30，第二轮直接修正它。把四个 key 一起计算时，最终权重与 $[e^{-2},e^{-2},1,1]$ 成比例，同样得到 32.615942。以上为教学计算，与性能实测分别看待。

#### 减少的工作为什么影响速度？

在一个 $B_r$ 行、每行 $d$ 维的输出块上，按分母归一化涉及 $B_r d$ 个元素。若共处理 $T$ 个 K/V 块，逐轮归一化对应 $T$ 轮输出元素缩放，推迟到最后对应一轮。只对这项操作做简化计数，工作量由 $O(TB_r d)$ 降为 $O(B_r d)$。例如一行 $d=128$、$T=64$，这项缩放对应的元素处理次数可由 $64\times128=8192$ 降到 128。指数、最大值、指数和、最大值变化带来的 $\alpha A$ 缩放，以及矩阵乘法仍需执行，整体稠密 attention 的主导计算量保持 $\Theta(N^2d)$。

论文以 A100 的 FP16/BF16 Tensor Core 矩阵乘峰值 312 TFLOPs/s 和 FP32 非矩阵运算峰值 19.5 TFLOPs/s 说明，少量非矩阵运算也可能消耗明显时间。实际归一化通常按行计算倒数，再乘到向量各分量上。官方 v2.0.0 在块循环内调用 softmax_rescale_o 缩放旧累加器并更新指数和，循环结束后的 epilogue 才计算 inv_sum 并缩放 acc_o。这说明输出最终归一化被移到了循环外。[论文 §3.1](https://arxiv.org/html/2307.08691#S3.SS1)、[官方前向 kernel 第 64–92 行及第 427–438 行](https://github.com/Dao-AILab/flash-attention/blob/v2.0.0/csrc/flash_attn/src/flash_fwd_kernel.h#L427)

#### 保存给反向的归一化统计量

论文还把保存给反向的两个统计量 $m,\ell$ 合成一项 $L=m+\log\ell=\log\sum_k e^{s_k}$。反向重算分数后，用 $p_k=e^{s_k-L}$ 恢复概率。前向处理块的过程中仍然维护 $m,\ell$，循环结束才生成要保存的 $L$。[论文 §3.1.1–3.1.2](https://arxiv.org/html/2307.08691#S3.SS1.SSS1)

## FlashAttention v3

待后续阅读与讨论补充。

## FlashAttention v4

待后续阅读与讨论补充。
