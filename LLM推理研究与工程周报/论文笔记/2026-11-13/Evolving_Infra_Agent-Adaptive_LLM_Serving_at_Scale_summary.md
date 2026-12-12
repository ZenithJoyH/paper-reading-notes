# Evolving Infra: Agent-Adaptive LLM Serving at Scale

**论文信息**　Hao Kang、Weili Xu、Ziyang Li、Zheng Du、Hanchen Li、Tian Xia、Song Bian、Tushar Krishna、Huizi Mao、Ion Stoica、Song Han。预印本 [arXiv:2611.12304v1](https://arxiv.org/abs/2611.12304v1) 于北京时间 2026-11-09 20:26:02 提交。11-13 期按 [v1 全文](https://arxiv.org/html/2611.12304v1)记录，初读时只确认了 [Trie 回放工具](https://github.com/Applied-Compute/trie)、[Claude Code 原始轨迹](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126)和 [Dynamo v1.5.1](https://github.com/ai-dynamo/dynamo/releases/tag/v1.5.1) 等入口。[v2](https://arxiv.org/abs/2611.12304v2) 于北京时间 11-12 16:20:30 提交，摘要已列出作者系统仓库。下文保留原实验口径，另列本次核实的实现与配置差异。

## 动机与方法

数学 agent 长时间生成答案，桌面 agent 每一步追加截图，编码 agent 会分叉、等待工具并压缩历史。固定的 prefill/decode 节点比例难以同时适配三者。按完整输入长度估算 prefill 又会把已经缓存的 token 重复计入。若切换节点角色还要重启或丢弃已有 KV，则一次错误的资源调整会同时损失计算能力和缓存命中。

1. **角色与缓存分别管理。** 每个引擎预备 P、D 两种角色。切换前重新分配排队请求，正在执行的请求原地完成，主机共享池中的 KV 在切换期间仍然可读。全局目录记录分支对各副本的引用，压缩后被替换的历史、已结束子任务的数据可以优先淘汰。
2. **把数据准备提前到请求排队期。** P 节点拉取对端主机缓存，在本机把数据恢复到设备并广播，尽可能在启动 prefill 前完成。D 直接接收 P 的设备 KV，并将生成的 KV 写回主机供下一轮使用。设备复制引擎与 NVLink 有助于减轻计算资源争用。
3. **在线估算每种角色的负载。** 规划器用迭代实测拟合成本，区分已缓存和待算 token，再根据一段时间内的需求重选 P/D 数量。主实验规划窗口 600 秒，划分为 10 段。[第 4–5 节](https://arxiv.org/html/2611.12304v1)

## 真机结果与模拟边界

主实验为 9 节点 × 4 张 GB300，每节点 TP4，NVFP4 权重、FP8 KV、MTP。主机缓存按 token 可容纳设备缓存的 4 倍。GLM-5.2 跑 Putnam（224/256/288 个并发 agent）及 Claude Code（90/108/126）；Kimi K2.6 跑 OSWorld（128/144/160）。稳态测试预热 30 分钟再测 1 小时。Claude Code 按轨迹固定每轮输出长度、工具停顿与共享前缀，各请求长度变化。基线含 Dynamo v1.5.1 动态规划与离线挑选的 SGLang 最佳固定配比。对 Dynamo，各场景请求吞吐为 1.10–2.73 倍；最低并发档与最佳固定配比相比为 0.98–1.38 倍。基线选择会改变结论。[第 6 节与附录 D.1](https://arxiv.org/html/2611.12304v1)

附录表 D.5 最适合拆解原因。固定 GLM-5.2、36 卡、4P5D、126 个编码 agent、相同路由和去重主机缓存。两臂各运行一次，均取第 30–85 分钟。

| 作者真机指标 | 上游 SGLang | Evolving Infra 数据路径 |
| --- | ---: | ---: |
| 吞吐（请求/秒） | 4.62 | 5.18 |
| TTFT 均值 / P95（秒） | 15.7 / 56.4 | 12.1 / 42.8 |
| 端到端均值 / P95（秒） | 20.2 / 64.5 | 16.5 / 50.7 |
| TPOT 均值 / P95（毫秒） | 4.4 / 8.1 | 4.5 / 8.2 |
| P 侧有请求时 GPU 空闲时间占比 | 23.6% | 14.4% |
| 实际 KV 命中率 | 95.1% | 94.9% |

这一组里命中率接近，首 token 改善伴随回载等待下降，逐 token 时延略升。数据路径同时改变了恢复传输和 D 侧写回；表中没有分别测出两处改动的贡献，也没有两臂的 P99、输出与总 tokens/s、重复方差或完整引擎构建号。作者另在 36、64、128、256 张 GB300 上按每卡 10 个 agent 做真机扩展；3,072 卡结果来自分区模拟。表 D.5 的时延只适用于 36 卡那组。[附录 D.2、D.6](https://arxiv.org/html/2611.12304v1)

## 作者实现与复现边界（2026-12-12 至 12-13 核查）

已沿 v2 的链接核对 [mit-han-lab/EvolvingInfra 固定提交 5312a68](https://github.com/mit-han-lab/EvolvingInfra/tree/5312a6809652c7562b36ffdcb36546f6ddf030c1)。这是 12 月的代码快照，未确认对应最初实验构建。[引擎改动说明](https://github.com/mit-han-lab/EvolvingInfra/blob/5312a6809652c7562b36ffdcb36546f6ddf030c1/evolving_infra/engine/CHANGES.md)标明其基础为 SGLang v0.5.23。

- **角色切换。** [规划器决策函数](https://github.com/mit-han-lab/EvolvingInfra/blob/5312a6809652c7562b36ffdcb36546f6ddf030c1/evolving_infra/planner/policy/split_policy.py)逐时间片计算候选配比相对当前配比的预计请求吞吐差。默认只有平均增益超过两倍标准误才参与选择，均值相同时优先少切节点。历史负载下的估计误差与切换后的真实吞吐应分别记录。[缓存实现](https://github.com/mit-han-lab/EvolvingInfra/blob/5312a6809652c7562b36ffdcb36546f6ddf030c1/evolving_infra/memory/unified_radix_cache.py)还能查到会话引用跟踪与淘汰路径。
- **配置差异。** [论文 v2 §6.1](https://arxiv.org/html/2611.12304v2#S6.SS1)统一描述 600 秒规划窗口及 4 倍主机 KV 容量。[仓库复现实验说明](https://github.com/mit-han-lab/EvolvingInfra/blob/5312a6809652c7562b36ffdcb36546f6ddf030c1/benchmarks/reproduce/README.md)列出 Putnam、Claude Code 用 600 秒，OSWorld 用 300 秒，主机层配置为 4.445 倍。[Kimi 配置](https://github.com/mit-han-lab/EvolvingInfra/blob/5312a6809652c7562b36ffdcb36546f6ddf030c1/examples/gb300/kimi-k26.yaml#L65-L68)也显式写了 300 秒。对齐实验前要查当次启动参数、实际可缓存的 token 数和切换日志。
- **逐次汇总。** [Claude Code](https://github.com/mit-han-lab/EvolvingInfra/blob/5312a6809652c7562b36ffdcb36546f6ddf030c1/benchmarks/claude-code/README.md)在 126 个 agent 下两次动态规划测得 5.89、5.76 请求/秒，计分区间为第 30–90 分钟。上文表 D.5 固定 4P5D、取第 30–85 分钟，两组不能混算。[Putnam](https://github.com/mit-han-lab/EvolvingInfra/blob/5312a6809652c7562b36ffdcb36546f6ddf030c1/benchmarks/putnam/README.md)在 256 个 agent 的第一轮记录了 572 个失败请求，需同时报告完成量与失败量。
- **评分边界。** [评分脚本](https://github.com/mit-han-lab/EvolvingInfra/blob/5312a6809652c7562b36ffdcb36546f6ddf030c1/benchmarks/replay/score.py#L44-L92)按窗口内准入且非预热的请求取样，再统计有完成事件的请求，允许在窗口外完成。TTFT 从客户端发起请求计到首个解析出的 token。[作者指定的回放数据集](https://huggingface.co/datasets/crmsndu/evolving-infra-traces)本次未能读取元数据，未独立核对文件哈希，也未取得原实验逐请求日志或执行设备测试。

## 异构部署启发

在已有 P/D 服务上，可先固定路由和角色数，只改变 KV 回载开始时刻。同步记录回载字节、排队时长、传输完成到 prefill 启动的空隙、D 侧 ITL 尾部。目标后端需要可观察的 DMA/集合通信事件和已校验的远端 KV 布局。在短队列中，回载可被隐藏的时间变少；在共享链路上，预取还有可能挤占 decode 通信。这两点是待验证推断。跨节点调角色需另测排空、取消及重试时的副本有效性。尚未核到该系统的独立复现。[回到当期周报](../../LLM推理研究与工程周报_2026-11-13.md)
