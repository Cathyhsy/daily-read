## 判断：Fundamental

将视角从传统的“system-centric 局部平台打补丁”反转为“model-centric、system-agnostic 规律刻画”，在 200B–1000B 前沿 MoE 规模上建立了首个全景时空路由图谱并开源 >150 GB trace。两个 Case Study 属轻量验证，但核心 characterization 贡献跨越多代硬件平台（晶圆级 GPU、多机集群、CXL/SSD offloading、PIM），具备奠基价值。

## 背景与动机

- **数据搬运主宰前沿 MoE 延迟（Motivating Breakdown, Fig 2）**：DeepSeek-V3（4K 序列）在 SGLang 16×H20、72×H100 与 Default 256×H800 配置下，**MoE 相关数据搬运（All-to-All + MoE Weight）占总延迟的 60%–90%**，远超 Attention 与 KV Cache。
- **“混沌”的规模压力**：DeepSeek-V3 专家数达 Mixtral 8×7B 的 **32×**、参数 **15×**，单层选 8/256 专家有 C(256, 8) ≈ 4.43×10⁹ 种组合——时间上难以预取缓存，空间上请求负载剧烈偏斜。
- **研究空白**：以往剖析仅覆盖 1–2 个小模型或绑定单一系统；本文耗费 **>2,000 GPU 小时**采集 4 个前沿模型（DeepSeek-V3 671B、Llama4-Maverick 402B、Qwen3-235B、Kimi-K2 1000B），每模型 **>24,000 请求**。

## 问题定义

在系统无关前提下刻画两类动态数据搬运关系：**时间维度**（跨层 `N→N+1` 短复用、跨 token `t→t+1` 长复用、Prefill-Decode 一致性）与 **空间维度**（单专家偏斜与跨任务/跨语言差异、专家对共激活亲和性）。并落到两个验证目标：
1. **目标 A（未来 Wafer-Scale Multi-Chiplet GPU）**：single-GPU-like 编程模型，本地 vs 远端 HBM 访问代价差 **15×**，优化 decode MoE 跨 die 调度与硬件托管本地 HBM 缓存。
2. **目标 B（现有 8×H100 集群）**：补足 EPLB 需每 **3000+ steps** 才触发、导致初始 **~1000 decode tokens** 缺乏历史数据的冷启动空白。

## 核心方法与创新点

### 5 个实证观察（Ob1–Ob5）与 6 条 Insights

- **Ob1（跨层相关性）**：top 20% 下一层候选专家覆盖累积概率 mass：**50%**（DS-V3）、**65%**（Qwen3）、**77%**（Llama4）、**56%**（Kimi-K2）。
- **Ob2（跨 token 相关性）**：高层（layer 17, 43）出现明显**对角亮线**（相邻 token 复用同专家）；top 20% 候选覆盖 **47%**（DS-V3）、**62%**（Qwen3）、**80%**（Llama4）、**53%**（Kimi-K2）。
- **Ob3（Prefill-Decode 一致性）**：多数层 Spearman `|ρ| ≥ 0.7`；Qwen3 热点重合度 top-5 ≈ **60%**、top-10 ≈ **75%**、top-20 ≈ **90%**。
- **Ob4（单专家偏斜与语言敏感）**：Llama4 layer 7 热点超均值 **16×**；英文 MMLU 与同题中文 MMLU-Pro 各有 5–6 个通用热点，但**仅 2 个重合**。
- **Ob5（专家对共激活）**：部分专家对共激活频次达随机基准 **20–40×**，top 10% 专家对占总激活 **60%–80%**。

据此提炼 **6 条 Insights**：① 用 Prefill trace 预测 Decode（冷启动与 PD 分离）；② 短复用距离（跨层）管快/小存储，长复用距离（跨 token）管大/慢存储；③ 感知物理放置的任务分配；④ 分散/复制热点专家；⑤ 分离高共激活专家对；⑥ 利用任务/语言元数据做 workload-aware 预迁移。

### 预测 + 预取/放置流水线

```diagram
  [Offline / Prefill Phase]
   MoE Routing Traces -> Cross-Token Heatmap & Expert Freq f_{l,e}
                                  |
             +--------------------+--------------------+
             v                                         v
  [Wafer-Scale GPU (Per Kernel)]           [8×H100 Cluster (Pre-Decode)]
   Global CP (A76-like)                     Alg.2 (Roofline Cost Model)
    - Dist Table + 0.5MB Heatmap Cache       - Remap: greedy balance (E/G)
    - Alg.1 Task Alloc (dis=1, blk=50)       - Dup: +R extra slots, min max L
    - Top-n next-token pred -> cp_en                   |
             |                                         v
             v                             SGLang init_expert_location
   Local CP (per die, A72-like) -> D2D     + DeepEP dynamic dispatch
   Ctrl (ATU 4.25KB + PDU 128B):
    - non-dup read: fetch + cache + set ATU
    - dup read: ATU redirect to local HBM (0 D2D)
```

- **Case Study 1**：两级分层 Command Processor（Global CP + Local CP）接管任务分配与预测，避免 Host CPU 经 PCIe 同步的严重开销；D2D 控制器增设 **ATU**（本地缓存地址重定向）与 **PDU**（记录 `cp_en`/`is_local`）。
- **Case Study 2**：基于 Roofline 代价模型的 **Remap** 与 **Dup**（每卡多留 `R=1` 槽位）贪心放置算法，直接接入 SGLang + DeepEP 零硬件改动落地。

## 与前人工作对比（定性）

| 类别 / 代表工作 | 优化视角 | 与本文的核心差异 |
| :--- | :--- | :--- |
| **Klotski / eMoE / Lexi** | 1–2 个小模型 + 绑定特定系统 | 本文跨 4 个 235B–1000B 前沿模型做系统无关双维量化 |
| **MoE-Lightning / Fiddler / CoServe** | CPU-GPU offloading (system-centric) | 本文给出跨存储层级的通用复用距离映射原则 |
| **Pre-gated MoE / Sida / LYNX** | 额外预测网络 / 动态剪枝 | 本文零模型改动、无损精度，直接利用固有路由统计 |
| **EPLB / SmartMoE / Tutel** | 周期性集群负载均衡（3000+ steps） | 本文补足前 ~1000 decode token 冷启动空白 |
| **WaferLLM / MoEntwine** | multi-GPU 模型 / 静态 EP | 本文面向 single-GPU-like 晶圆级模型，大 batch 胜出静态 EP |

## 定量实验结果与消融

- **Case Study 1（Wafer-Scale GPU 仿真，误差 < 5% vs 8×H100 实测）**：
  - 相对 Base 的 Decode MoE 吞吐平均加速 **6.63×**（Kimi-K2 **8.2×**、Llama4 **7.3×**、DS-V3 **7.0×**、Qwen3 **4.1×**）；Dojo 5×5 平均 **6.0×**，TSMC-SoW 8×3 平均 **7.5×**（8×3 Kimi-K2 BS=4096 峰值 **10.5×**）。
  - BS=16,384 时相对静态 EP 仍加速 **1.44×**。
  - **消融（Manhattan 跳数削减 & 吞吐）**：`Pred Only` 跳数 ↓**4.5×**（吞吐 **3.0×**）→ `Allo Only` ↓**142×**（**6.3×**）→ `Allo+Pred` ↓**>213×**（**6.63×**），表明跨 die 分配已消除绝大部分通信。
  - **Host CPU 调度开销对比**：Dojo 下 **5.2%–14.2%**；Dojo-Enhanced（类 B300）下飙升至 **19.3%–51.6%**，凸显片上 Global CP 的必要性。
  - **硬件开销（5 nm, Table II）**：相对 25-die 晶圆总面积与功耗均约 **~0.04%**（总功耗 **8.59 W**；正文总面积报 **6.13 mm²**，注：分项直接相加为 8.63 mm²，疑似表内 Local CP 录入与总计存在 2.5 mm² 不一致）。
- **Case Study 2（8×H100 NVLink 真机, Qwen3-235B, 仅计 MoE 三层线性计算）**：
  - 相对 Default 连续放置：`Remap` 平均 **+15.5%**（BS=4K 达 **1.25×**）、`Dup (R=1)` 平均 **+12.5%**（BS=4K 达 **1.22×**），距 Oracle Best 在 10% 以内，超 Oracle Worst **>2×**。

## 优缺点与 Taste 评判

- **为什么是 ISCA 顶会标杆**：选题敏锐且方法论极正——200B–1000B MoE 成为主流后用系统无关数据回答领域真问题，慷慨开源 >150 GB trace 与双 AE，并以 0.04% 面积改动和 SGLang 真机实验形成优雅闭环；Dojo-Enhanced 下 Host CPU 开销高达 51.6% 的分析极具架构洞见。
- **审稿级保留意见**：
  - **Insights 落地不均**：Insight 2 的跨层 LLC 管理、Insight 5（专家对分离）、Insight 6（按语言动态切换）均未定量验证。
  - **仿真假设与现实差距**：Python 仿真仅验证到双卡 P2P，未建模 25-die 真实网络拥塞、一致性协议与长上下文（>4K–1M）变化；Case Study 2 仅测 EP8 单机 Qwen3 且未计 Attention/All-to-All 端到端 TTFT/TPOT。
  - **透明性与小瑕疵**：未直接汇报 predictor 命中率百分比；原文 Kimi-K2 专家数出现 256 vs 384 不一致，Table II 面积列求和（8.63 mm²）与总计（6.13 mm²）不符。

## 必备知识科普

- **MoE 路由与 All-to-All**：Gating 为每个 token 动态挑选 Top-K 个专家；专家分散在多卡时需经 `All-to-All Dispatch` 发往目标卡，算完再 `Combine` 回传，偏斜负载会卡死慢卡。
- **EP / TP / DP**：DP 复制模型跑不同请求；TP 切分单层矩阵高频 All-Reduce；EP 把不同专家放不同卡，是千亿 MoE 主流方案但极易负载不均。
- **Prefill vs Decode 与 PD 分离**：Prefill 并行算完 prompt（compute-bound），Decode 逐 token 自回归生成（memory-bound），PD 分离将两者拆到独立集群池。
- **Wafer-Scale Multi-Chiplet GPU**：把数十颗计算 die 与 HBM 封装在同一晶圆并靠高速 2D D2D mesh 互联，但本地 vs 跨跳远端 HBM 仍有 ~15× NUMA 差距。
