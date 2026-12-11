# MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving

## 论文信息

- 作者：Weiqi Xu、Weiwei Chen、Xunhao Lai等，MiniMax及合作机构。
- arXiv2612.09588v1，2026-12-06 10:15:44 UTC，北京时间12-06 18:15:44；核对日期2026-12-11。
- [版本页](https://arxiv.org/abs/2612.09588v1) · [在线全文](https://arxiv.org/html/2612.09588v1) · [固定公开代码](https://github.com/MiniMax-AI/MFlashKV/tree/bb41d635687cb3e2e5ae3ab09d13bcba4e5e1ae8)。代码快照提交于12-10 13:56:49 UTC，包含Linux6.12+构建修复。
- 证据：作者真机系统实验，其中服务回放的推测接受率为模拟；另有局部测量外推。没有本轮设备实验或独立公开复现。

## 研究背景与动机

多轮agent在工具调用期间仍保留很长的KV历史。稀疏attention减少每步读取，不能删除未来可能选到的历史。SSD能提供容量，但小块远程读取延迟容易出现在decode关键路径上。

MFlashKV的核心是让模型更早给出**实际将被消费的KV选择**，再用存储系统在计算窗口内取回数据。它需要模型、cache planner、执行图和I/O路径共同设计；不是把任意模型的KV文件换到SSD即可得到相同效果。

## 主要贡献

两层lookahead、学习式index压缩、4KiB对齐KV、GPU全局LRU规划，以及GPU发起远端NVMe访问组合成HBM–SSD层次。论文完整系统与公开仓库范围不同：本轮目录、README、DESIGN和CUDA API核查表明，公开部分是I/O transport及示例，没有完整cache planner、训练好的lookahead模型和serving集成复现包。

## 方法论

### 提前计算真实选择

第ℓ层indexer使用第ℓ−2层attention之后、MoE之前的残差，stop-gradient后用第ℓ层自身的归一化和index投影，产生第ℓ层的最终选择。不是复用第ℓ−2层的top-k，也不是猜错后再补读的预测。index计算与源MoE重叠，读取与中间层重叠，约形成1.5层窗口。

长历史仍会让index扫描变慢。Softmax Pool用可学习probe对连续4个index key池化，并采用低精度表示，让完整index驻留HBM并缩短扫描。模型shared FP8 KV每token256B，每16token为4096B，恰好一个4KiB SSD块；这使一次miss对应一页读取，避免布局转换和读放大。

### 池化和生命周期

每GPU有跨请求、跨层的exact-LRU池，利用prefill选择预热。planner对推测query和共享前缀的重复选择去重，为miss分配槽；按层顺序更新LRU，结合仍在途的层约束保证不提前驱逐。历史generation变化可使旧块失效。论文用256-slot descriptor组织LRU顺序，避免逐slot链表指针追踪。

池化关键是让不同时刻、不同层的峰值共享容量；不能仅用保留slot比例宣称实际分配HBM同比减少。建议同时记有效KV、预留池、index、元数据、staging和进程总显存。

### I/O提交与完成分开

初始化时CPU注册NVMe队列、staging、doorbell及RDMA区域；数据通路由GPU生成命令，通过RDMA写SQ，再readback/fence保证可见性后敲doorbell。SSD独立工作，后续finish核验CQ和数据可见性，再把页面提供给attention。CPU仍负责初始化、注册和恢复，“无CPU”仅指每次I/O数据路径。

issue与finish之间释放GPU计算资源，避免常驻polling抢占模型。公开[DESIGN](https://github.com/MiniMax-AI/MFlashKV/blob/bb41d635687cb3e2e5ae3ab09d13bcba4e5e1ae8/DESIGN.md)明确：submit发第一波，finish完成第一波并继续余下波；不能假设submit返回表示全部读取已完成。动态descriptor/count可在同一graph中变更。

已读[CUDA API](https://github.com/MiniMax-AI/MFlashKV/blob/bb41d635687cb3e2e5ae3ab09d13bcba4e5e1ae8/include/mflashkv/cuda.hpp)：调用者负责payload、注册与graph生命周期，unregister前需完成DMA，关闭错误时资源可能仍被持有。这些是取消/回收验证的重要边界。

## 实验结果

### 服务回放条件

MiniMax-M4，3T参数级；3个prefill实例流水，decode实例16个attention DP rank、MoE EP，5层draft每步提出7token；所有系统权重与KV共用90% HBM。完整GPU型号、prefill总卡数、权重精度、serving固定commit、驱动/网络/SSD型号未在已读服务设置中明确披露，不能据仓库支持范围反推。

32块SSD分布4节点，QD1024、round-robin仲裁。回放429条DeepSWE会话、51,225请求，各10份副本；闭环按记录think time进入下一轮，输出为记录token。均值输入114.4K（历史113.8K、新增0.65K），输出0.77K。

**推测接受模拟：** 每draft token以0.8概率接受，遇首次拒绝停止，平均每decode步4.16token，所有组相同。因此这是带模拟接受的真机系统回放，不是完整自然agent生成吞吐，也不是纯软件模拟。

| 口径 | 作者公开结果 | 解读 |
| --- | --- | --- |
| 768会话，HBM能容纳历史 | SSD38.5K、all-HBM38.8K输出tok/s | 99.3%是这个负载下的接近程度 |
| 1152会话 | SSD47.6K、DRAM变体42.9K、HiCache38.6K、all-HBM2.1K输出tok/s | HBM组因重算发生容量崩塌，非SSD介质更快 |
| 1152会话SSD时延 | median TPOT17.1ms，read stall0.8% | 相对768时延增20.3%，容量并非免费 |
| 各自最高、median TPOT≤25ms | SSD53.8K、DRAM42.9K、HiCache38.6K、all-HBM38.8K | 不同并发峰值；25ms约束是中位数，不是P99或goodput |
| 固定每rank batch | SSD为all-HBM吞吐95.1%–97.5% | 区分容量扩大与同batch步成本 |

来自[全文§8、图13–14、表2–3](https://arxiv.org/html/2612.09588v1)。DRAM变体保留MFlashKV lookahead/cache，仅把SSD换为每decode节点1.4TB host池；它不是未经改动的HiSparse。正文图有TPOT P90/P99，本轮未读取各柱精确值；TTFT和总tokens/s未形成可核完整数值，不补造。

### 正确性、代价与外推

早期32K checkpoint直接加两层lookahead，RULER multi-key81.8%→70.2%；再加Softmax Pool则为32.8%。经过继续训练和SFT才有后续质量恢复，不能称training-free无损。长上下文index压缩恢复使用约420B训练token；post-SFT指标接近不代表逐请求输出相同。

把cache quota从64K减到12K，读取约增6倍而step增加≤1.7%；缩到4K则step增3.8–5.6倍，说明工作集下限。延迟finish的单层改善外推到66层得到2.7%–4.4%整步节约，是**作者估计**，不能当独立整步实测。

另有1–32 GPU/SSD的paced I/O测试，522万次调用未见I/O或数据校验错误；计时从准入后开始、错过的发起周期会跳过。这验证该负载下的服务延迟与数据结果，不能证明线性持续吞吐、模型deadline或故障恢复可靠性。

## 局限性与复现条件

- 模型需适配训练；完整模型、planner和serving artifact缺失，公开I/O代码不能复现整模53.8K。
- [固定README](https://github.com/MiniMax-AI/MFlashKV/blob/bb41d635687cb3e2e5ae3ab09d13bcba4e5e1ae8/README.md)要求CUDA SM90+、Toolkit≥12.2；远端RoCE依赖DOCA3.4/GPUNetIO与GPUDirect RDMA。Ascend后端为950 AIV，经UDMA访问同主机CPU URMA target，不能当成已验证跨机NPU方案。
- README称Ascend构建验证CANN9.2.0、hcomm9.2.2头文件；构建检查不等于性能与版本兼容验证。
- target独占NVMe控制器，写示例绕过文件系统；将来验证需专用离线盘。本轮未执行任何设备或写盘操作。
- 介质寿命、长期尾部、断网/设备复位、图取消回收、跨厂商迁移均需补证。

## 核心要点与异构推理启发

- SSD“接近HBM”依赖提前知道真实读集、较低miss率和足够重叠窗口。
- 先固定batch比较HBM/DRAM/SSD，再固定设备资源增加会话测容量；同时报告TPOT尾部、完成率和端到端时延。
- 国产平台最小验证先聚焦4KiB batch I/O、issue/finish可见性和graph生命周期；在模型适配与planner齐备前不预估整模收益。建议未执行。

回到[本期周报](../../LLM推理研究与工程周报_2026-12-11.md)。
