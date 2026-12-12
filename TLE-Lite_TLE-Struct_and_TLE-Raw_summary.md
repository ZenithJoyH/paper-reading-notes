# TLE-Lite, TLE-Struct, and TLE-Raw

## 资料信息

- **维护者**：FlagOS Community。
- **资料类型**：FlagTree 官方技术文档；本文为工程入门解读，不对应独立论文。
- **阅读日期**：2026-12-04。
- **原文**：[三层设计](https://docs.flagos.io/projects/FlagTree/en/latest/FlagTree_overview/compilation_architecture/features-tle.html)、[Lite](https://docs.flagos.io/projects/FlagTree/en/latest/user_guide/use-tle-lite.html)、[Struct](https://docs.flagos.io/projects/FlagTree/en/latest/user_guide/use-tle-struct.html)、[Raw](https://docs.flagos.io/projects/FlagTree/en/latest/user_guide/use-tle-raw.html)。
- **版本边界**：初读依据当日 `latest` 文档；本轮已将原语盘点固定到公开仓库 `main` 的 commit `aebed78849f43eb428303472125a956dd118e404`。未进行设备编译或性能验证；实际安装包、构建选项和厂商分支仍需单独核对。

## 研究背景与动机

TLE 是 Triton Language Extensions（Triton 语言扩展）。它是 FlagTree 在 Triton 基础上提供的一组编程扩展，让开发者逐步表达更多硬件相关的优化意图。

传统 Triton 的 block 编程方式让开发者描述一块数据上的运算，并由编译器决定许多布局、搬运及同步细节。复杂算子有时需要主动安排片上存储、数据复用和流水线；不同 GPU 与领域专用架构（DSA）的存储层次也有差异。TLE 的三层设计给不同经验的开发者提供不同程度的控制。[来源：三层设计](https://docs.flagos.io/projects/FlagTree/en/latest/FlagTree_overview/compilation_architecture/features-tle.html)

## 主要贡献

| 层级 | 编程方式 | 典型控制内容 |
| --- | --- | --- |
| TLE-Lite | 小幅修改已有 Triton 算子 | 异步加载意图、tile 操作等 |
| TLE-Struct | 显式描述数据与计算的结构映射 | 片上 buffer、数据搬运、布局与分工 |
| TLE-Raw | 接入更底层的语言或 IR | MLIR 操作、CUDA 代码及线程级控制 |

三层是控制粒度的划分，不是三个性能排名，也不是每个算子必须逐层改写的固定流程。官方分别面向快速优化、熟悉目标硬件的开发者和性能专家。[来源：三层设计](https://docs.flagos.io/projects/FlagTree/en/latest/FlagTree_overview/compilation_architecture/features-tle.html)

## 方法论与例子

### TLE-Lite：保留 Triton 主体，补充优化表达

官方示例 `tle.load(..., is_async=True)` 表达异步加载意图；另有 `extract_tile` 和 `insert_tile` 用于子块操作。这里的省略号表示接口片段，不能直接运行。其价值在于增量修改；是否有效隐藏延迟，要看后端如何实现以及周围是否有可重叠的计算。[来源：Lite 指南](https://docs.flagos.io/projects/FlagTree/en/latest/user_guide/use-tle-lite.html)

### TLE-Struct：把片上存储和搬运显式写出来

GPU 接口包括 `tle.gpu.alloc`、`tle.gpu.copy` 和 barrier 等。例如，`alloc` 分配共享内存 buffer，`copy` 描述全局内存与共享内存之间的数据移动。DSA 路径提供 `tle.dsa.alloc`、`tle.dsa.copy`；昇腾示例暴露 UB、L1、L0A/B/C 等地址空间。因此，两类路径表达的是各自的硬件结构，不能把 GPU shared memory 的安排直接照搬到所有 NPU。[来源：Struct 指南](https://docs.flagos.io/projects/FlagTree/en/latest/user_guide/use-tle-struct.html)

**教学例子：Attention 的双缓冲。** 假设 Q 保持可复用，K/V 按 tile 从显存读入，两个片上 buffer 交替使用：

```text
先加载 K/V tile 0 到 buffer A
计算 tile 0（读 A）  ||  加载 tile 1（写 B）
计算 tile 1（读 B）  ||  加载 tile 2（写 A）
计算 tile 2（读 A）  ||  加载 tile 3（写 B）
```

`||` 表示期望重叠。必须保证数据搬完才能读，旧数据消费完才能覆盖。显式 buffer、搬运与同步让开发者表达这些约束；TLE-Lite 的 pipe 抽象也可与 Struct 的 buffer、warp 分工组合使用，层间能力并非互斥。

这是机制示意，不是官方性能数据或已运行的 kernel。理想情况下，稳态单步从“搬运时间＋计算时间”接近两者较大值；实际还受到同步、带宽争用、额外片上内存和占用率影响。仅增加第二个 buffer 不保证加速。

### TLE-Raw：在 Triton kernel 内接入底层实现

官方提供 MLIR 与 CUDA 集成路径。CUDA 路径通过 clang 生成 LLVM IR，再由相关 pass 完成内联与参数衔接。这意味着某些低层实现可以接入同一个 kernel 的编译流程，而不必都变成单独的 Python 侧 kernel 调用。使用硬件专属操作时，移植性取决于相应实现和工具链；CUDA 代码不会因此自动变成各厂商均可执行的代码。[来源：Raw 指南](https://docs.flagos.io/projects/FlagTree/en/latest/user_guide/use-tle-raw.html)

## 编译关系

TLE 包含前端语言接口和编译器支持：Python 接口位于 `python/triton/experimental/tle/`，对应 MLIR dialect 和 pass 位于 `third_party/tle/`。各后端在自身编译流程中接入扩展，因此“接口有定义”与“某个后端已完整实现”需要分别核实。[来源：可扩展框架](https://docs.flagos.io/projects/FlagTree/en/latest/FlagTree_overview/compilation_architecture/flagtree-extensible-framework.html)

## 当前源码中的 TLE 原语清单（2026-12-04）

### 核查口径与版本

本轮固定公开仓库 `main` 的 commit [`aebed78849f4`](https://github.com/flagos-ai/FlagTree/commit/aebed78849f43eb428303472125a956dd118e404)（提交时间 2026-12-03 20:34:17，北京时间）。下表依据 [原语注册表](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/python/triton/experimental/tle/language/primitives.py)、前端导出和实现，以及各后端 `tle_supported.py`。

注册表基础集合有 **92 个名称**；数量包含描述对象和 pipe/buffer 方法，不等于 92 条硬件指令。在特定构建条件下，另加入 `gpu.to_tensor`、`gpu.store_tensor` 两个兼容名称。下文还列出未纳入这 92 个名称的部分公开扩展。

下表的 `tle` 指 `from triton.experimental.tle import language as tle`。注册 Raw 函数的 `dialect` 则来自 `triton.experimental.tle.raw`，不要把语言调用接口 `language.raw.call` 与 runtime 注册模块混淆。查询支持范围的辅助函数位于顶层包 `triton.experimental.tle`。

这里的“支持”分为：已注册、前端已导出、后端白名单声明支持，以及特定参数/硬件上能否编译执行。本次核查前三类证据，没有执行设备测试。主线源码不等于用户机器当前安装的包，也不等于所有厂商分支和发行 wheel。

### 1. 通用加载、切片与扫描

[主要源码](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/python/triton/experimental/tle/language/core.py)。以下名称均省略共同前缀 `tle.`。

| 原语/方法 | 用途与边界 |
| --- | --- |
| `load` | 扩展 tl.load，以 is_async 提供异步加载提示；返回值仍是张量值，不是可手动 wait 的 future。 |
| `extract_tile`、`insert_tile` | 按子 tile 网格坐标提取或更新一个子块。 |
| `range` | 扩展 tl.range；reorder 配合循环展开，将后续迭代的加载提前，以增加在途访存。调用者须满足跨迭代无相应别名依赖的约定。 |
| `cumsum` | 同时返回排他前缀和与总和；reverse 可反向扫描。适用于直方图偏移、分桶和压缩写出。教学例：[2,3,1] → ([0,2,5],6)，与只返回包含当前位置前缀和的接口不同。 |

### 2. 显式 producer/consumer 流水线

[主要源码](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/python/triton/experimental/tle/language/pipe.py)。以下名称均省略共同前缀 `tle.`。

| 原语/方法 | 用途与边界 |
| --- | --- |
| `pipe` | 定义带容量和 payload field 的数据流边；常用于分阶段环形 buffer，也可构造无 payload 的控制边。默认通用 GPU 路径限制 scope='cta'，不能据名称推断任意跨 CTA/跨设备 pipe 都可用。 |
| `pipe.writer`、`pipe.reader` | 取得生产者和消费者端点；支持命名的多个消费者。 |
| `pipe.writer.acquire` | 等待并取得可写 stage，避免覆盖尚未消费的数据。 |
| `pipe.writer.commit` | 发布当前 stage，通知消费者数据可用；底层数据可见性依赖后端生成的同步。 |
| `pipe.reader.wait` | 等待 stage 就绪；通用 GPU 返回的 wait result 携带 slot 和 closed 信息。 |
| `pipe.reader.release` | 释放消费完的 stage，允许生产者复用。 |
| `pipe.writer.close` | 发布流水线结束标记，供 drain/提前终止协议使用；one_shot 不支持该操作。 |

### 3. 网格、分片和分布式同步

[主要源码](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/python/triton/experimental/tle/language/distributed.py)。以下名称均省略共同前缀 `tle.`。

| 原语/方法 | 用途与边界 |
| --- | --- |
| `device_mesh` | 描述 node、device、block_cluster、block 等拓扑层级，支持 reshape、切片和子网格等元数据操作。它本身不是数据搬运。 |
| `sharding` | 声明各 tensor 维的 split、partial 和隐含 broadcast 状态；通用路径当前主要是元数据，不自动完成集合通信。 |
| `shard_id` | 查询 mesh 轴对应的当前分片编号，用来确定工作分配或通信对端。 |
| `remote` | 取得指定远端分片的指针或 buffer 视图；实际路径可能是 cluster、跨设备或跨节点，受后端及 runtime 限制。 |
| `distributed_barrier` | 对指定参与组进行同步；通用实现可分派 cluster、子 mesh、cooperative grid 或显式 FlagCX 通信组，不是只支持跨卡的 barrier。 |
| `signal` | 原子更新远端 FlagCX peer 的同步槽（inc/add），用于单向通知；它本身不搬运 payload，也不等同于全组 barrier。 |
| `signal_wait` | 等待同步槽满足条件，与 signal 组成定向 producer/consumer 同步。 |

### 4. GPU 片上存储、布局、同步与矩阵乘法

[主要源码](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/python/triton/experimental/tle/language/gpu/core.py) · [buffer 与布局类型](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/python/triton/experimental/tle/language/gpu/types.py)。以下名称均省略共同前缀 `tle.`。

| 原语/方法 | 用途与边界 |
| --- | --- |
| `gpu.alloc` | 分配片上 buffer，常用 SMEM；还可指定布局、初始化、alias 和对齐等参数，具体组合受后端限制。 |
| `gpu.copy` | 显式 GMEM ↔ buffer 搬运；支持普通指针路径和适用硬件上的 descriptor/TMA 路径。is_async、mask、barrier 等参数并非每种后端/路径都支持。 |
| `gpu.local_ptr` | 为本地或可访问的远端 buffer 构造指针视图，让 tl.load/store/atomic 等操作访问片上数据。 |
| `gpu.memory_space` | 给张量附加目标存储空间标记，供后续 pass 处理；不是独立的数据复制。 |
| `gpu.buffered_tensor.load`、`gpu.buffered_tensor.store` | buf.load() 读出整个 buffer 为 tensor 值，buf.store(value) 将 tensor 写回整个 buffer。 |
| `gpu.buffered_tensor.slot` | 选取首维对应的流水 stage；通常从 [STAGES,M,N] 取得 [M,N] 的共享内存别名视图。 |
| `gpu.buffered_tensor.reshape` | 创建不同静态形状的别名视图；元素总数必须一致，不复制底层数据。 |
| `gpu.buffered_tensor.subslice` | 创建共享内存子视图，保留 rank；支持的范围、对齐和布局组合要按实现验证。 |
| `gpu.set_layout` | 显式指定 block tensor 的分布布局，即元素到线程、warp 等执行资源的映射。 |
| `gpu.tensor_map_fenceproxy_acquire` | 在首次 TMA 使用前取得 host 写入的 tensor-map descriptor 的可见性。 |
| `gpu.reinterpret_tensor_map` | 按目标 buffer 的类型和形状解释原始 tensor-map 入口，使其可用于 descriptor copy。 |
| `gpu.warp_specialize` | 将不同任务分配给不同 warp 分区，例如一组搬运、另一组计算；本身不保证 producer/consumer 数据同步。 |
| `gpu.alloc_barrier`、`gpu.alloc_barriers` | 创建单个或一组 barrier，可表达 named barrier、阶段同步以及适用的 TMA 完成屏障。 |
| `gpu.barrier_arrive`、`gpu.barrier_wait` | 到达/等待 barrier；是否传 phaseIdx、初始化方式及 expect_bytes 会影响所选协议。 |
| `gpu.wgmma`、`gpu.wgmma_wait` | 发起异步矩阵乘累加并等待其累加器可被消费。NVIDIA 对应 WGMMA 路径，MThreads 实现使用 SQMMA；不可把该名字当作所有 GPU 均具备的指令。 |

### 5. DSA 通用及 Ascend CommonIR tile 接口

[主要源码](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/python/triton/experimental/tle/language/dsa/__init__.py) · [Ascend 兼容层](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/python/triton/experimental/tle/language/dsa/ascend/compat.py)。以下名称均省略共同前缀 `tle.`。

| 原语/方法 | 用途与边界 |
| --- | --- |
| `dsa.alloc`、`dsa.copy`、`dsa.local_ptr`、`dsa.memory_space` | 本地 buffer 分配、显式搬运、指针视图和存储空间标记。不同后端暴露的实际地址空间不同；Ascend 的兼容导出也不包含这里每个名字。 |
| `dsa.to_tensor`、`dsa.to_buffer` | 衔接显式 buffer 与 tensor 表达式；转换是否涉及存储操作以具体后端实现为准。 |
| `dsa.add`、`dsa.sub`、`dsa.mul`、`dsa.div`、`dsa.max`、`dsa.min` | 对本地 buffer 做逐元素加、减、乘、除、最大值和最小值；常用 lhs/rhs/out 三个 buffer，不应默认任意广播和别名都安全。 |
| `dsa.pipeline`、`dsa.parallel`、`dsa.hint` | 表达流水循环、并行循环及编译提示；parallel/hint 当前主要由 Ascend 兼容层导出，不能把注册名当作所有 DSA 的公共实现。 |
| `dsa.extract_slice`、`dsa.insert_slice`、`dsa.extract_element`、`dsa.subview` | 分别提取切片、写入切片、提取元素、创建 buffer 子视图。 |
| `dsa.tile_alloc`、`dsa.tile_copy`、`dsa.tile_subview`、`dsa.tile_to_tensor` | Ascend CommonIR tile 层的分配、搬运、子视图和 tensor 转换入口。 |
| `dsa.tile_set_flag`、`dsa.tile_wait_flag`、`dsa.tile_pipe_barrier` | 设置/等待跨执行引擎的事件，以及引擎内流水屏障，用于协调搬运、Vector、Cube 等阶段。 |
| `dsa.tile_gm_offset` | 按多维 indices 与 strides 计算 GM 地址。 |
| `dsa.tile_cube_launch`、`dsa.tile_cube_wait` | 启动 Cube 矩阵乘并等待完成。 |
| `dsa.workspace` | 包装已有的分阶段 GM 工作区，按 slot 取得阶段视图；它不是直接向设备申请显存的分配器。 |

### 6. 厂商专用随机数与跨 die 通信

[主要源码](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/python/triton/experimental/tle/language/dsa/tsingmicro/core.py) · [Thrive 通信](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/python/triton/experimental/tle/language/dsa/thrive/core.py)。以下名称均省略共同前缀 `tle.`。

| 原语/方法 | 用途与边界 |
| --- | --- |
| `dsa.tsingmicro.randgen` | 调用 TX81 的硬件伪随机数路径，输出原始随机位模式；同 seed 得到相同块，不能假设返回的 seed 已推进硬件状态。 |
| `dsa.tsingmicro.rand`、`dsa.tsingmicro.randn` | 分别在该随机位模式之上构造均匀分布、标准正态分布随机数。 |
| `dsa.thrive.putmem`、`dsa.thrive.getmem` | 跨 die 的远端写和远端读，nelements 按元素计数；支持阻塞/非阻塞模式。 |
| `dsa.thrive.notify`、`dsa.thrive.wait` | 远端信号更新与本地信号等待。 |
| `dsa.thrive.fence`、`dsa.thrive.sync` | fence 保证对同一 die 的操作顺序；sync 等待先前远端访存/原子操作完成，不宜直接解释成所有 die 的集合 barrier。 |

### 7. TileIR view 与显式内存依赖 token

[主要源码](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/third_party/tileir/backend/extend_core.py)。以下名称均省略共同前缀 `tle.`。

| 原语/方法 | 用途与边界 |
| --- | --- |
| `make_tensor_view` | 用 base、shape、stride 描述完整张量的逻辑视图。 |
| `make_partition_view`、`make_view` | 构造 tile 分区视图；make_view 组合 tensor view 与 partition view 构造过程。 |
| `dim` | 查询视图某一维的大小。 |
| `create_mem_token`、`join_mem_tokens` | 创建/合并内存操作的依赖 token，在编译表示中显式表达顺序依赖；不是拷贝出来的数据。 |
| `load_view_tko`、`store_view_tko` | 按视图和 tile 坐标加载/存储，可消费及产生依赖 token。 |
| `load_tko`、`store_tko` | 通过标量或指针张量加载/存储，同时携带可选 token、内存序和 scope。 |
| `atomic_cas_tko`、`atomic_xchg_tko` | 带可选 token 依赖的 compare-and-swap 与 exchange 原子操作。 |

### 8. Raw 接入

[主要源码](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/python/triton/experimental/tle/language/raw/core.py)。以下名称均省略共同前缀 `tle.`。

| 原语/方法 | 用途与边界 |
| --- | --- |
| `raw.call` | 在 JIT kernel 中接入已注册的低层实现。通用路径调用 @dialect 包装的函数；Ascend 则以 'ascend_<op>' 字符串分派 custom op。 |
| `raw.call_smem` | 面向共享内存 buffer 参数的低层调用路径；Ascend 明确不支持。 |

### 9. 注册表之外需要知道的公开接口与构造对象

这些名字有导出或厂商实现，但不计入上面的 92 个基础注册名称；不能只统计 `TLE_PRIMITIVES` 就声称穷尽了全部 Python 接口。

| 接口/对象 | 用途与边界 |
| --- | --- |
| `gpu.to_tensor`、`gpu.store_tensor` | 条件导出的 buffer 读写兼容入口；优先按目标后端确认 `buf.load()/store()` 或旧入口的可用性。当前源码仍保留条件别名，不能把设计文档中“已移除旧名称”的说法应用到所有构建。 |
| `gpu.async_commit_group`、`gpu.async_wait_group` | 已公开导出的底层异步 copy 分组提交与等待；配合 `gpu.copy(is_async=True)`，不是自动提交/自动等待。当前未列入中央注册表，也未被各后端逐项列入支持白名单，需检查 builder 和所选编译路径。 |
| `gpu.BlockEncoding`、`MmaEncoding`、`DotOperandEncoding`、`SlicedEncoding` | 构造分布布局，配合 `gpu.set_layout` 等使用。 |
| `gpu.swizzled_shared_layout`、`nv_mma_shared_layout`、`tensor_memory_layout` | 描述存储布局；布局类型或 `tmem` 标记的存在，不证明目标后端支持对应分配和运算。 |
| `gpu.mthreads.TMECachePolicy` | MThreads descriptor copy 的缓存策略对象，作为 copy 参数使用；不是跨 GPU 通用能力。 |
| `dsa.tile_load`、`dsa.tile_store`，以及顶层同名入口 | 从 encoded tensor view 加载/写回 tile，连接 view 编程与 tile IR。 |
| Ascend 的 `dsa.tensor_to_tile`、`dsa.from_buffer_to_tensor_pointer` | tensor/指针和 tile buffer 之间的兼容衔接。 |
| `make_strided_view`、`make_gather_scatter_view` | 经后端 `tl.ext` 动态解析的 strided/gather-scatter 视图接口；Ascend 白名单列出，中央 92 项集合未列入。 |
| `dsa.ascend.scope`、`sub_vec_id`、`sub_vec_num` | 选择 Cube/Vector 作用域、查询子 Vector 核编号与数量。 |
| `dsa.ascend.sync_block_set/wait/all`、`compile_hint`、`multibuffer` | Ascend 的核间同步、编译提示和多缓冲能力，依赖 CANN 扩展。 |
| `dsa.ascend.SyncSpec`、`pipe_scheduler`、`run_pipe` | 描述 Cube/Vector 发送与接收关系，安排多个 pipe 阶段执行。 |
| `dsa.ascend.swizzle2d_Nz`、`gemm_swizzle2d_Nz` | Ascend 分布式/矩阵乘的网格映射辅助接口。 |
| `dsa.ascend.custom_ops.*` | 已导出 gather、mask、排序/归并、pair reduction、int4→fp16 等专用封装；通过厂商 raw/custom-op 路径接入，不是通用 TLE 算子保证。 |
| `raw.dialect`、`raw.Input`、`raw.InOut` | 低层函数注册装饰器与参数意图标注。运行时包含 cuda、mlir、tops/tops_mlir、ppu、corex、hcu/hip 等按环境注册的路径，不表示每个构建都能加载全部工具链。 |
| `init_communicator`、`create_dist_tensor`、`allocate_dist_tensor`、`cleanup_communicator`、`get_mem_pool` | host 侧通信上下文与对称内存辅助接口；不是设备执行的算术原语。 |
| `S`、`P`、`B`、`ShardingSpec`、`ShardedTensor`、`MeshConfig` | 分片状态和拓扑的描述对象。 |

依据：[前端导出](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/python/triton/experimental/tle/language/__init__.py)、[GPU 导出](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/python/triton/experimental/tle/language/gpu/__init__.py)、[Ascend 导出](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/python/triton/experimental/tle/language/dsa/ascend/__init__.py)、[custom ops 导出](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/python/triton/experimental/tle/language/dsa/ascend/custom_ops/__init__.py)、[Raw 注册](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/python/triton/experimental/tle/raw/runtime.py)。部分厂商接口由外部 CANN 扩展导入，本轮核对了导出与调用路径，没有审计外部工具链的全部实现。

### 10. 各后端声明的支持范围

以下为固定 commit 中各 `TLE_SUPPORTED_PRIMITIVES` 列表的静态条目数，**不作为成熟度或性能排名**。没有列入某个名字，与某个底层硬件绝对做不到该操作，是不同结论。

| 后端 | 静态条目数 | 主要范围 |
| --- | ---: | --- |
| [`amd`](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/third_party/amd/backend/tle_supported.py) | 18 | 切片、扫描、片上分配/指针、stage、pipe、warp 分工和部分 mesh 同步。 |
| [`ascend`](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/third_party/ascend/backend/tle_supported.py) | 57 | CommonIR DSA/tile、Cube/Vector 同步、pipe、view/token 兼容和 raw.call；同名 API 可走 3.5 兼容层。 |
| [`enflame`](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/third_party/enflame/backend/tle_supported.py) | 30 | Raw、切片、分布式、pipe、GPU buffer 和 warp 分工；配置含 gpu.range。 |
| [`hcu`](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/third_party/hcu/backend/tle_supported.py) | 17 | Raw、共享内存、显式布局、分布式与 signal。 |
| [`iluvatar`](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/third_party/iluvatar/backend/tle_supported.py) | 26 | Raw、GPU buffer、pipe、warp 分工及分布式。 |
| [`metax`](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/third_party/metax/backend/tle_supported.py) | 7 | extract_tile、insert_tile、gpu.alloc/copy/local_ptr/to_tensor/store_tensor。 |
| [`mthreads`](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/third_party/mthreads/backend/tle_supported.py) | 27 | GPU buffer、pipe、barrier、warp 分工及 WGMMA 名称下的 SQMMA。 |
| [`nvidia`](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/third_party/nvidia/backend/tle_supported.py) | 41（CommonIR 时 +2） | Lite、GPU Struct、分布式 signal 和 Raw；CommonIR 可用时另加 2 个 buffer 兼容名。 |
| [`ppu`](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/third_party/ppu/backend/tle_supported.py) | 13 | Raw、异步 load hint、切片、扫描、部分同步、GPU buffer、stage、布局和 warp 分工。 |
| [`rpu`](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/third_party/rpu/backend/tle_supported.py) | 0 | 本文件为空，不等于该平台不支持普通 Triton。 |
| [`sunrise`](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/third_party/sunrise/backend/tle_supported.py) | 8 | load、切片、扫描、GPU buffer 与 memory_space。 |
| [`thrive`](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/third_party/thrive/backend/tle_supported.py) | 14 | 切片、扫描、mesh 与跨 die RMA/同步。 |
| [`tileir`](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/third_party/tileir/backend/tle_supported.py) | 12 | 12 个 view/token/TKO 入口。 |
| [`tsingmicro`](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/third_party/tsingmicro/backend/tle_supported.py) | 26 | DSA buffer、算术、切片、随机数及部分 mesh/分布式操作。 |
| [`xpu`](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/third_party/xpu/backend/tle_supported.py) | 10 | Raw、部分 GPU buffer 和 DSA buffer 接口。 |

用户相关的两个后端在此快照中的完整白名单如下：

- **MetaX（7 项）**：`extract_tile`、`insert_tile`、`gpu.alloc`、`gpu.copy`、`gpu.local_ptr`、`gpu.to_tensor`、`gpu.store_tensor`。
- **PPU（13 项）**：`raw.call`、`raw.call_smem`、`load`、`extract_tile`、`insert_tile`、`distributed_barrier`、`cumsum`、`gpu.buffered_tensor.slot`、`gpu.alloc`、`gpu.copy`、`gpu.local_ptr`、`gpu.set_layout`、`gpu.warp_specialize`。

这两份白名单都没有声明 `pipe` 或 `gpu.wgmma`。因此不能从 NVIDIA 或 MThreads 的实现反推这两种平台支持同一套流水线写法。

### 11. 明确未实现或不能直接当作保证的内容

- **`reshard`：通用实现直接抛出 `NotImplementedError("reshard is deferred to M4")`。**
- **`distributed_dot`：通用实现直接抛出 `NotImplementedError("distributed_dot is deferred to M5")`。**
- `sharding`、`make_sharded_tensor` 的通用路径主要包装元数据，不等于编译器已自动插入 AllGather/AllReduce；厂商特定实现应另看。
- Ascend `raw.call_smem` 明确未实现；Ascend 的 `raw.call` 是字符串 custom-op 分派，不能照搬 CUDA raw 函数调用签名。
- 通用 DSA 3.6 实现与 Ascend 3.5 CommonIR 兼容层并存：导入命名一致不代表走同一条 lowering 管线。
- 注册表与导出/白名单尚非严格一一对应：例如 Ascend 配置的 `make_strided_view`、`make_gather_scatter_view`，以及 Enflame 配置的 `gpu.range`，不在中央基础集合中；显式 async copy 分组接口则有导出但未入中央集合。统计口径必须写明。

依据：[分布式实现](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/python/triton/experimental/tle/language/distributed.py#L763)、[Raw 分派](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/python/triton/experimental/tle/language/raw/core.py#L108)、[DSA 入口](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/python/triton/experimental/tle/language/dsa/__init__.py)。

### 12. 在实际安装环境中查询

下面是查询方法示例，本轮未在已安装 FlagTree 环境执行：

```python
import triton.experimental.tle as tle

print(sorted(tle.get_supported_primitives()))
needed = ["gpu.alloc", "gpu.copy", "gpu.local_ptr"]
print(tle.is_tle_supported(needed))
tle.require_tle(needed)  # 声明不支持时抛出 TLEUnsupportedPrimitiveError
```

[get_supported_primitives / is_tle_supported / require_tle 的实现](https://github.com/flagos-ai/FlagTree/blob/aebed78849f43eb428303472125a956dd118e404/python/triton/experimental/tle/__init__.py)读取当前可路由后端的白名单；TileIR 配置可能返回可路由后端的并集。它们不是对任意参数、shape 或 dtype 的设备测试；当前实现对中央集合以外的名字还会跳过相关支持过滤，不能用来检查拼写正确性或证明未注册接口存在。


## 与上游 Triton 的能力对照

本节于 2026-12-04 定向核对上游 Triton `main`（`dcee7271bb195ad4796840a315b5e1cdecb10399`），以及 FlagTree 更新后的 `main`（`57fc2746743f2c1dce1a63136e31c652d70978ec`）。前文 92 项盘点仍保留原 commit 快照，未把定向补查解释为全量重新盘点。新快照中的 MetaX 白名单仍是原先的 7 项。

### 缺少同名原语，不等于功能无法表达

上游传统 `triton.language` 的导出与实现中，没有 TLE 的 `extract_tile`、`insert_tile` 这两个同名原语。它们确实属于 FlagTree 扩展。但上游已有 `gather`、`reshape`、`split/join`、`where` 和按指针计算的 `load/store`，可组合表达部分子块提取和更新操作；代价和限制取决于布局与编译结果。

还要区分三件事：

| 场景 | 意义 |
| --- | --- |
| 从显存加载一个子区域 | 可以计算该区域的指针并直接 `tl.load`，无需先加载整个大 tensor。 |
| 从已经形成的 block tensor 中提取子块 | 可以尝试用 `tl.gather`、reshape/split 等组合；TLE 提供直接的 tile 网格语义。 |
| 更新 block tensor 中的子块 | `insert_tile` 返回更新后的 tensor 值；它不等于对显存原地写入，也不等于 host PyTorch tensor 的切片赋值。显存更新需要 `tl.store`。 |

当前上游虽导出 `tl.slice`，该对象是索引描述类型；`tensor.__getitem__` 仅接受完整的 `:` 和 `None` 等已实现形式，不能据此认为 `x[64:96]` 这样的任意范围切片已可用。本节仅讨论传统 `triton.language`；Gluon 等其他编程接口的能力需要分别核对。

**教学代码片段（未做设备编译验证）：** 假定 JIT kernel 内的 `x` 是 shape 为 `[128]` 的 block tensor，每个 tile 长 32。下面取编号为 2 的 tile。编号从 0 开始，因此它是第 3 块，对应逻辑元素 64～95。

```python
# 上游 Triton 的一种表达
idx = tl.arange(0, 32) + 64
part = tl.gather(x, idx, axis=0)

# TLE 的 tile 表达：index 是 tile 编号，不是元素偏移
part = tle.extract_tile(x, index=2, tile_shape=(32,))

# 插入返回新值；需要后续 tl.store 才会写回显存
updated = tle.insert_tile(x, part, index=2)
```

TLE 的价值包括直接表达 tile 结构、让编译器按静态/动态索引和布局选择实现。不能只根据 Python 写法断言一定零开销或一定快于 gather；MetaX 自己的 verifier/lowering 还会约束 tile 形状、整除和布局等条件。

依据：[上游语言导出](https://github.com/triton-lang/triton/blob/dcee7271bb195ad4796840a315b5e1cdecb10399/python/triton/language/__init__.py)、[上游索引与 gather 实现](https://github.com/triton-lang/triton/blob/dcee7271bb195ad4796840a315b5e1cdecb10399/python/triton/language/core.py#L1135)、[TLE tile 前端](https://github.com/flagos-ai/FlagTree/blob/57fc2746743f2c1dce1a63136e31c652d70978ec/python/triton/experimental/tle/language/core.py#L277)、[MetaX tile 校验](https://github.com/flagos-ai/FlagTree/blob/57fc2746743f2c1dce1a63136e31c652d70978ec/third_party/metax/plugin/mctle/dialect/lib/IR/Ops.cpp#L43)。

## 为 MetaX 自行扩展 TLE 的开发路径

### 可以开发，但要确定缺口所在

可以在可维护的 FlagTree 分支中补充 MetaX 的原语实现。白名单反映当前声明支持的接口，不能理解成“硬件只能提供这 7 种能力”。新快照的 MetaX 编译器已经存在 scan lowering、共享内存操作、同步和多种流水优化 pass；这提供了复用基础，但没有证明缺失的 TLE 接口已经可以运行。

| 目标 | 可采用的开发路径 | 关键边界 |
| --- | --- | --- |
| `tle.cumsum` 等可组合语义 | 将语义展开为 MetaX 已有 scan/reduce；先建立正确性基线，再考虑融合或专用 lowering。 | int32 直方图计数可从 `inclusive = tl.cumsum(counts)`、`exclusive = inclusive - counts`、`total = tl.sum(counts)` 起步，前提是不溢出。这只是候选实现，不是已交付的 TLE 支持；浮点不宜直接套用减法方案，需考虑消减误差及归约顺序。 |
| `buffered_tensor.slot/reshape`、`gpu.set_layout` | 补 buffer view、布局规则、builder 接口及相应转换，复用可用的 memdesc/布局基础设施。 | view 不搬数据不代表编译器接入工作为零；要维持 allocation、alias、布局和函数边界的一致性。 |
| `tle.load(is_async=True)`、显式异步 copy、pipe | 把前端语义映射到 MetaX 的搬运、等待与流水机制，接入 pass 管线。 | 现有后端有 async pipeline，并不证明它已经消费 TLE 的 async 属性或 pipe 协议。必须检查实际生成代码和等待位置。 |
| `gpu.warp_specialize` | 实现 warp 分区控制流、参数传递、同步与资源分配。 | 该 MetaX 编译路径显式传入 64 的 warp-size 参数，不能直接套用 NVIDIA 32 线程的布局与同步假设。 |
| `gpu.wgmma`、TMA、cluster remote 等硬件关联能力 | 先确认目标型号是否有能满足语义的原生机制，再决定实现、拆分接口或保留不支持。 | 不能仅把另一家厂商指令重命名；同步 MMA 或普通 copy 即使能提供某种功能回退，也不自动满足原 API 的完整异步、可见性和性能语义。 |

上表是基于源码结构的开发判断，不是工期评估或已完成实现。

### 需要修改和验证哪些层

按原语实际缺口选择需要修改的层，并非每项都必须新增一个 dialect：

1. 明确 shape、dtype、边界、返回值、内存空间与同步语义。
2. 接入 Python 前端和 C++ builder；MetaX 已有 `mctle` 扩展绑定可作为参考。
3. 在 IR/转换阶段保留语义，或展开到已有 Triton 操作；必要时新增 verifier 与 lowering。
4. 在 MetaX `backend/compiler.py` 中注册和排序相关 pass，并接入目标指令/运行时机制。
5. 完成编译、真实设备正确性与同步测试，验证多 warp、非整齐边界和实际算子；性能要与原有 Triton 实现比较。异步/pipe 还需要检查数据复用和等待协议，不能仅检查一次输出。
6. 完成支持声明、测试覆盖和文档更新；不能靠只改 `tle_supported.py` 获得实现。

一个具体例子是 `gpu.set_layout`：通用前端会检查 `ensure_ttg_layout_attrs` 等 builder 能力，并明确提到 `__MCTLE__` 等变体可能没有实现这些接口。因此打开白名单之后，仍可能在前端 builder 阶段失败，后续还有布局转换与代码生成工作。

若以实际推理算子收益为目标，适合先选一个已确定的热点，补它所需的最小原语。例如，TopK/直方图的整数扫描可以先复用已有 scan 路径；Attention 的搬运流水需要更完整的异步与同步语义验证。当前讨论仅给出开发路线，没有启动设备实验或改动 FlagTree 实现。

依据：[MetaX 白名单](https://github.com/flagos-ai/FlagTree/blob/57fc2746743f2c1dce1a63136e31c652d70978ec/third_party/metax/backend/tle_supported.py)、[编译管线](https://github.com/flagos-ai/FlagTree/blob/57fc2746743f2c1dce1a63136e31c652d70978ec/third_party/metax/backend/compiler.py#L335)、[scan lowering](https://github.com/flagos-ai/FlagTree/blob/57fc2746743f2c1dce1a63136e31c652d70978ec/third_party/metax/plugin/lib/TritonMETAXGPUToLLVM/ScanOpToLLVM.cpp)、[MCTLE builder 绑定](https://github.com/flagos-ai/FlagTree/blob/57fc2746743f2c1dce1a63136e31c652d70978ec/third_party/metax/plugin/mctle/triton_mctle.cc)、[set_layout 前端要求](https://github.com/flagos-ai/FlagTree/blob/57fc2746743f2c1dce1a63136e31c652d70978ec/python/triton/experimental/tle/language/gpu/core.py#L76)、[上游 cumsum](https://github.com/triton-lang/triton/blob/dcee7271bb195ad4796840a315b5e1cdecb10399/python/triton/language/standard.py#L399)。


## 实验结果与验证范围

本次已核对官方设计、使用指南、固定主线源码中的 92 个基础注册名称、前端导出、15 个后端白名单及相关实现。没有开展设备编译或性能实验，也不将白名单声明等同于所有参数组合均可执行。后续若针对 MetaX 或 PPU 使用，应固定实际安装包、源码版本、目标原语及输入 shape，再验证编译、正确性和性能。

## 局限性

- 控制更细意味着开发者需要理解存储容量、同步与数据依赖，承担更多优化工作。
- 三层 API 与后端实现持续演进，文档和实际安装版本可能不同。
- 硬件专属原语有适用范围。例如 Struct 指南中的 TMA completion barrier 路径明确限定 NVIDIA 的相应拷贝场景。
- 手写流水线可能受同步或资源占用拖累；是否优于普通 Triton 必须实测。

## 核心要点

- FlagTree 提供编译器及后端能力，TLE 是其面向算子编写者的语言扩展。
- Lite 增量增强，Struct 显式描述硬件结构，Raw 接入底层实现。
- 对 Attention、GEMM 等算子，TLE 的一个重要用途是表达片上数据复用和搬运/计算重叠。
- 接口存在、目标后端支持、正确性通过和性能提升是不同结论。
