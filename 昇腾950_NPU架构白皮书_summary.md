# 昇腾950 NPU架构白皮书

## 论文信息

- 华为技术有限公司，2026 年，硬件架构白皮书。规格出处为第 3 章表 3-1（PDF 文件第 13–15 页），片上内存和互联分别见 §4.3 和 §4.6。[白皮书原文](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=13)
- 本笔记聚焦 950PR 与 950DT 的单芯片规格、产品配置及其对推理的影响。产品页核对日期为 2026-12-02。

## 研究背景与动机

华为将 950PR 定位于预填充（Prefill）、推荐和多模态推理，采用较低成本的 HiBL 1.0 内存。950DT 采用更高带宽的 HiZQ 2.0 内存，覆盖训练和推理，尤其适合频繁读取权重、KV Cache 的解码（Decode）负载。[华为全联接大会技术演讲](https://www.huawei.com/cn/news/2025/9/hc-xu-keynote-speech)

## 主要贡献

两款芯片共用第三代达芬奇（DaVinci）架构。每颗芯片封装 2 个 AI Die、2 个 IO Die，950PR 搭配 8 个高速内存模块，950DT 搭配 4 个。白皮书列出的 950DT 最高内存带宽是 950PR 的 2.5 倍，最高峰值算力约高 12.5%。[白皮书第 3 章](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=12)

## 方法论

每个 AI 子系统含 1 个 Cube Core（张量运算）和 2 个 Vector Core（向量运算）。表中的斜杠表示白皮书列出的规格档位，算力为单颗芯片理论峰值。[白皮书表 3-1](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=13)

| 单芯片规格 | 昇腾 950PR | 昇腾 950DT |
| --- | --- | --- |
| 片上高速内存 | HiBL 1.0，128 / 112 GB | HiZQ 2.0，144 / 96 GB |
| 片上内存带宽 | 1.6 / 1.4 TB/s | 4.0 TB/s |
| Cube Core | 32 / 28 | 36 / 32 / 28 |
| Vector Core | 64 / 56 | 72 / 64 / 56 |
| L2 Cache | 128 / 112 MB | 128 MB |
| MXFP4（Cube + Vector） | 1784 / 1561 TFLOPS | 2007 / 1784 / 1561 TFLOPS |
| HiF8 / MXFP8 / FP8（Cube + Vector） | 919 / 804 TFLOPS | 1034 / 919 / 804 TFLOPS |
| BF16 / FP16（Cube + Vector） | 486 / 425 TFLOPS | 547 / 486 / 425 TFLOPS |
| MXFP4（仅 Cube） | 1730 / 1513 TFLOPS | 1946 / 1730 / 1513 TFLOPS |
| HiF8 / MXFP8 / FP8（仅 Cube） | 865 / 756 TFLOPS | 973 / 865 / 756 TFLOPS |
| BF16 / FP16（仅 Cube） | 432 / 378 TFLOPS | 486 / 432 / 378 TFLOPS |
| 灵衢 2.0（Unified Bus） | 18 个 x4 端口，2016 GB/s 双向理论峰值 | 18 个 x4 端口，2016 GB/s 双向理论峰值 |
| PCIe | 5.0 x16，128 GB/s 双向理论峰值 | 5.0 x16，128 GB/s 双向理论峰值 |

两款芯片的灵衢规格相同，板卡引出的端口数和拓扑决定可用的设备间链路带宽。片上内存带宽用于估算 NPU 读取本地权重或 KV Cache 的开销，卡间互联带宽用于估算集合通信或跨设备传输开销。[白皮书 §4.6](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=30)

### 950PR 为什么面向 Prefill

华为给出的设计依据是，Prefill 的并行计算需求高，通常对本地内存带宽的要求相对较低。950PR 采用成本较低的 HiBL 1.0，目标是降低满足 Prefill 吞吐需求所需的投入。950DT 也支持 Prefill，最高档的 FP8 Cube 峰值为 973 TFLOPS，950PR 则为 865 TFLOPS。若两者在同一负载下都受计算限制且效率相近，950DT 的单芯片吞吐潜力约高 12.5%。[华为技术演讲](https://www.huawei.com/cn/news/2025/9/hc-xu-keynote-speech) · [白皮书表 3-1](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=13)

在 Transformer 的线性层里，一次 Prefill 可以把多个输入 token 作为矩阵的不同行，复用同一块权重做矩阵乘法，因而每从片上内存读一字节可完成更多计算。低并发 Decode 的每一步通常只为每个请求处理一个新 token，权重复用机会较少，还要读取历史 KV Cache。Prompt 长度、每个 Prefill chunk 的 token 数和 Decode batch 大小都会改变实际瓶颈。[DistServe §3 和附录 A](https://arxiv.org/html/2401.09670v3#S3)

**教学估算。** 假设同一个 FP8 矩阵乘法执行 10 TFLOP、在片上高速内存和计算单元之间搬运 10 GB 数据。用各自最高档 FP8 Cube 峰值与内存带宽计算分别对应的时间下界，理想重叠下整体下界取两项中较大者。

| 估算项 | 950PR | 950DT |
| --- | --- | --- |
| 计算时间下界 | 10 / 865 秒，约 11.56 ms | 10 / 973 秒，约 10.28 ms |
| 搬运时间下界 | 10 / 1.6 毫秒，约 6.25 ms | 10 / 4.0 毫秒，约 2.50 ms |
| 主导理论下界 | 计算，约 11.56 ms | 计算，约 10.28 ms |

例子中，两款芯片的下界都由计算决定，所以 2.5 倍带宽只缩短了搬运下界，整体下界约缩短 11%。比较单位 token 成本时，应采用相同模型、精度、流量和首 token 延迟目标（TTFT），用每小时的部署成本除以每小时达标的输入 token 数。若 950DT 的成本增幅超过达标吞吐增幅，950PR 的单位 token 成本就更低。短 prompt、很小的 chunk、每个专家只收到少量 token 的 MoE 算子及长上下文中的 KV 访问，都可能让具体算子更依赖带宽。该推导基于规格与假设，整机的吞吐、延迟和成本仍需分别核验。

## 实验结果

下表列出华为产品页标称的具体配置。规格对照没有对应的同条件模型端到端实测。

| 产品 | 处理器 | 片上内存与带宽 | 来源 |
| --- | --- | --- | --- |
| Atlas 350 加速卡 | 950PR | 单卡 112 GB，1.4 TB/s。卡间灵衢双向最高 424 GB/s（两卡互连） | [产品规格](https://www.hiascend.com/zh/hardware/accelerator-card) |
| Atlas 650E 服务器 | 8 颗 950DT | 每颗 96 GB，带宽最高 4.0 TB/s，整机 768 GB | [产品规格](https://www.hiascend.com/en-sg/hardware/ai-server?tag=650e) |
| Atlas 950 SuperPoD 液冷超节点 | 最多 1024 颗 950DT（该产品页所列配置） | 每颗 96 GB，带宽最高 4.0 TB/s | [产品规格](https://www.hiascend.com/hardware/cluster) |

### 950PR 的两个规格档位

华为在表 3-1 前说明，同一芯片型号会衍生出不同规格，用于不同产品。950PR 的片上内存列为 128 GB、1.6 TB/s 和 112 GB、1.4 TB/s 两档，MXFP4 总峰值也列为 1784 和 1561 TFLOPS。Atlas 350 的公开产品规格是 112 GB、1.4 TB/s、1561 TFLOPS，与表中的较低档一致。128 GB、1.6 TB/s 是白皮书所列的较高档，采用该档位的具体产品配置仍待核实。[白皮书表 3-1](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=13) · [Atlas 350 规格](https://www.hiascend.com/zh/hardware/accelerator-card)

用实际设备估算模型可容纳的权重和 KV Cache，或估算算子的数据搬运时间时，取对应产品所列的单颗 NPU 容量和带宽。例如，Atlas 350 取 112 GB、1.4 TB/s，Atlas 950 SuperPoD 官网所列配置取每颗 96 GB、最高 4.0 TB/s。[Atlas 350 规格](https://www.hiascend.com/zh/hardware/accelerator-card) · [Atlas 950 SuperPoD 规格](https://www.hiascend.com/hardware/cluster)

## 局限性

- 比较 GEMM 时，Cube 峰值是张量运算的理论上限。核对算力峰值时应同时记录精度、核数档位及 Cube 或 Cube + Vector 的统计口径。[白皮书表 3-1](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=13)
- 2.5 倍来自两款芯片最高内存带宽之比。根据 `搬运时间下界 = 数据量 / 峰值带宽`，同样读取 1 GB，理想下界约为 0.625 ms 与 0.25 ms。这是教学估算。实际每 token 时间还受权重复用、KV Cache 访问、算子效率、通信与调度影响。

## 核心要点

- 950DT 的主要规格优势是片上内存带宽。最高计算档位也更高，部分核数和算力档位与 950PR 重合。
- 950PR 面向 Prefill 的依据是权重复用和较低的内存成本。在同一首 token 延迟目标下，应对比达到目标的输入吞吐及其对应部署成本。
- 最高容量分别为 128 GB 和 144 GB，具体产品中也有 112 GB 的 950PR 和 96 GB 的 950DT。
- 两款芯片的灵衢 2.0 峰值均为约 2 TB/s（双向）。测试和选型时，按产品配置核对本地内存、可用互联与实际拓扑。
