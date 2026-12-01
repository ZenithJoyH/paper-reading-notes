# MultiAlloc: Budget-Aware Precision Allocation for KV Cache Quantization

## 论文信息
- **作者**：Yangchengyu Zhou、Zhiping Wu等。
- **年份**：2026；v1提交2026-10-13 16:10:45 UTC。
- **来源**：[论文](https://arxiv.org/abs/2610.18642v1)；[代码](https://github.com/RL-MIND/MultiAlloc)，本次页面commit ae2451cff712224223defd701d8423ebc72d4fed，早于论文。
- 20页PDF已提取。为本期备选阅读笔记，没有列为周报主项，也没有独立真机复现。

本地原文：[PDF](2610.18642v1.pdf)、[提取文本](2610.18642v1.txt)；返回[所属周报](../../LLM推理研究与工程周报_2026-10-16.md)。

## 研究背景与动机
KV量化的有限预算可以用于提高敏感层bit-width，也可以保留少量重要tokens。只比较平均bit数可能忽略scale、保留tokens与residual的开销。

固定内存预算下比较质量更公平，但预算模型必须与真实packed存储、峰值内存和runtime分别核验。

## 主要贡献
离线profiling估计层敏感性与token保留价值，再联合分配8/4/2-bit与每组高精度tokens额度；策略固定用于在线推理，不进行在线allocation search。

## 方法论
层敏感性使用量化扰动与KV梯度的加权一阶代理；token重要性使用key范数等统计。按目标任务校准，探索层精度与token保留的预算分割并固定策略。代理用于配置间相对偏好，不预测绝对下游准确率。

## 实验结果
- A10080GB，具体卡数按实验未明确；batch1；Python3.10/PyTorch2.5.1/Transformers4.49.0/Datasets3.3.2。
- Llama3-8B、Mistral7B、DeepSeek-Qwen7B/14B、QwQ32B。GPQA198题、GSM8K1319、LongBench-v2 503。greedy，GPQA/GSM输出cap1024；LongBench-v2为128或64并禁显式thinking，QwQ constrained-choice；不可与长CoT成绩横比。
- Llama3-8B，423MB预算：MultiAlloc GPQA32.83/GSM80.36/LB-v2 25.85；PM-KVQ30.30/79.98/24.56；FP16参考预算1024MB，32.83/80.89/24.79。
- runtime同423MB、batch1、warmup后5次均值，不含一次性profiling。input轴2k/8k、generation轴64/128；作者称较KVmix decode throughput约1.25—1.26×、不同generation长度1.13—1.41×。未给完整逐点机器可读绝对值与每轴固定另一长度，不估造。
- 仓库明确预算为analytical KV memory，不是nvidia-smi峰值。未披露serving并发、TTFT/P99或多机收益。

## 局限性
任务特定校准有开销和分布迁移问题。静态策略不等于零runtime开销，mixed precision kernels/metadata仍需实现核验。论文内存模型与真实KV packed分配需要单独测量，不可据预算宣布实际显存节省。

## 核心要点
- 比较要同完整KV预算，而非同平均bit。
- 质量、真实bytes/token、峰值显存与速度分列。
- 离线校准时间应摊入部署成本。
- 用保留的独立任务测策略泛化。
- 缺少生产serving证据，优先级低于主周报条目。

