## 解决了什么问题

本文针对长上下文与高并发生产环境下 LLM 推理服务（以月之暗面 Kimi 为代表）面临的显存容量瓶颈、Prefill-Decode 阶段互扰以及突发过载导致算力空耗的问题，提出了以 **KVCache 为调度与存储核心的分离式推理架构 Mooncake**。其核心 contribution 包括四点：第一，在分离 Prefill 与 Decode 节点池的基础上，利用集群节点闲置的 CPU、DRAM、SSD 与 RDMA 网卡组建分布式全球 KVCache 池，在不新增硬件采购成本的前提下将可用上下文缓存容量扩展数个数量级；第二，针对百万级长上下文 Prefill 提出跨节点分块流水并行（CPP）与层间异步 KVCache 读写重叠（Layer-wise Prefill），有效压低 TTFT 并释放 Prefill 节点宝贵的显存空间；第三，设计全局调度器 **Conductor** 实现感知缓存前缀匹配、队列排队与网络拥塞的全局分发及启发式热点备份，同时针对真实线上长期过载提出“基于负载预测的早期拒绝（Early Rejection Based on Prediction）”消除分离架构特有的反相震荡；第四，开源包含 23,608 条真实生产请求到达时间、长度与前缀块哈希 ID 的线上轨迹数据集，并在仿真与真实负载上相对 vLLM 实现最高 525% 吞吐提升（长上下文）与 75% 更多真实请求承载。

## 为什么会发现这样的问题

传统 LLM 服务引擎（如早期 vLLM）将 Prefill 与 Decode 耦合在同一实例池中运行，虽然引入了连续批处理与 PagedAttention，但作者基于 Kimi 真实线上流量（平均输入长度 8,590 tokens、平均输出仅 182 tokens、输入/输出比高达约 720）指出了既有架构的三大死穴：

其一，**单机 VRAM 根本不足以容纳长上下文时代的前缀 KVCache 复用**。虽然诸如 SGLang RadixAttention、Prompt Cache 等研究验证了前缀复用收益，但在真实长文档/多轮会话中，高复用冷热分布极其偏斜（轨迹中逾 50% 缓存块仅用一次，而系统提示词等热点块被命中数万次），单机显存极易溢出或被迫丢弃长前缀。其二，**单纯“P/D 分离”或“Chunked Prefill”各有盲区**。即使后续出现的 Splitwise、DistServe 与 Sarathi-Serve 意识到阶段互扰，但将长上下文 Chunked Prefill 内联进 Decode 批次仍会延长请求 KVCache 在显存中的驻留时间面积（S×T），且无法满足超长上下文在 Prefill 阶段需要独立跨节点并行的需求；而在多机做 Sequence Parallelism（如 Ring Attention）又需要每层跨节点通信，既拉低 MFU 又挤占 KVCache 传输带宽。其三，**学术界普遍忽略了真实 MaaS 集群的“常态过载”问题**。当 GPU 供给受限、请求超出 SLO 上限时，若在 Prefill 完成之后才因 Decode 节点过载拒单，前期算力彻底白费；而若简单在入口看当前 Decode 负载拒单，又会因“Prefill 执行耗时带来的相位滞后”触发集群级周期性震荡。这要求从全局 KVCache 视角重新设计分离式架构与过载控制律。

## 问题的具体定义

在由多台 8×GPU 节点（如 8×A800-80GB NVLink + 800 Gbps 节点间 RDMA）组成的异构分离集群中，集群被划分为 Prefill 实例池 P、Decode 实例池 D 以及依托全集群 CPU/DRAM/SSD 拼接的分布式 KVCache 池。每个到达请求 R 具有到达时间、输入序列（按 512 token 为块切分并递归计算前缀哈希 `hash_ids`）与未知输出长度，并受限于严格的服务级目标：TTFT ≤ l_ttft（实验中设 P90 ≤ 10× 单请求基准）与 TBT ≤ l_tbt（P90 ≤ 5× 单请求基准，真实轨迹测试设为 30 s 与 0.1 s/token）。

核心优化目标是**最大化系统有效吞吐（Goodput）——即仅统计在 TTFT 与 TBT SLO 约束下完整生成全部输出 token 的请求**。调度器 Conductor 需为每个被接纳的请求 R 动态决策：① 准入控制（立即服务或尽早返回 HTTP 429 拒绝，以消除已完成 Prefill 却在 Decode 阶段超时的算力浪费）；② 目标 Prefill 实例组 p ∈ P 与复用前缀长度（权衡跨机传输 KVCache 耗时与本地重算耗时）；③ 目标 Decode 实例 d ∈ D（在显存上限内最大化批处理 MFU 同时不破 TBT SLO）；④ 何时触发热点 KVCache 块的异步跨机迁移与复制。

## 采用了什么方法

Mooncake 的整体设计可概括为**“以分布式 KVCache 池为中枢、计算与存储异步流水解耦、全局感知预测调度”**。

```diagram
                        ┌────────────────────────────────────────────┐
                        │  Global Conductor (KVCache-centric 调度器) │
                        │  · 准入控制: 系统级解码负载预测 → 早期拒绝 │
                        │  · Prefill 挑选: min(T_queue + T_xfer + T_prefill) │
                        │  · Decode 挑选: 负载均衡 + TBT SLO 校验   │
                        └──────┬─────────────────────────────┬───────┘
                               ▼                             ▼
  [Prefill Pool (CPP 跨机流水)]                       [Decode Pool (Continuous Batch)]
    GPU: 层间异步 Load/Store ──(重叠)──►                GPU: 异步预取 + 高批大小 MFU
     │         ▲                                         ▲
     ▼         │ Layer-wise RDMA (Messenger)             │ Async Load
  [CPU DRAM / SSD Distributed Paged KVCache Pool (Prefix Hash 索引 + 热点迁移)]
```

**分布式 KVCache 池与异步传输底座（Messenger）**：所有节点上的分页 KVCache 块均按“当前块哈希 + 前缀全部哈希”生成唯一 ID，驻留在各机闲置 CPU DRAM 与 SSD 中，按 LRU/LFU 淘汰（在 Kimi 实测轨迹下，5 万块容量时 LRU 命中率即稳定在 0.55）。跨节点与 CPU–GPU 间的传输由独立常驻进程 **Messenger** 基于 GPUDirect RDMA 统一承载，将网络传输从计算进程控制流中剥离。

**Prefill 池的 CPP 与 Layer-wise 重叠**：针对超长上下文，Mooncake 没有采用每层通信的 Sequence Parallelism，而是把 X 台节点编为**分块流水并行（Chunked Pipeline Parallelism, CPP）**组，将输入切块（通常 >1,000 tokens）流过不同节点阶段，使跨机通信仅发生在阶段边界并完美与计算重叠，同时天然兼容短上下文而无需动态重编通信组。在单节点内，**Layer-wise Prefill** 借助 Transformer 逐层计算特性，在计算第 L 层注意力的同时异步预取第 L+1 层前缀 KVCache 并异步将第 L−1 层增量 KVCache 刷回 CPU DRAM/RDMA 发往 Decode 节点（图 7 显示 128K 序列下存盘额外延迟仅百毫秒级），使 Prefill 节点无需为多请求长久滞留显存，从而彻底解放调度自由度。

**KVCache 感知与热点迁移调度**：面对新请求，Conductor 结合离线拟合的 Prefill 执行时间模型、各实例队列积压时长与前缀匹配长度，为每个候选 Prefill 实例估算 `TTFT = T_queue + T_transfer + T_prefill`。关键在于：仅当最优远程前缀命中显著高于本地已有前缀（超过阈值 `kvcache_balancing_threshold`）且传输耗时低于重算收益时，才从远程拉取并顺势完成热点块向闲置机器的自动复制备份；否则宁可跳过热点机并本地重算，从而无需全局流量预测即可自发打散系统提示词等超热点缓存的 RDMA 带宽拥塞。

**基于预测的早期拒绝（Overload-oriented Scheduling）**：在实机过载测试中，作者发现若仅在入口检查“当前时刻”Decode 池是否超载并拒单，会诱发图 9 所示的剧烈**反相震荡**：Prefill 放行一批长请求 → 数秒后齐聚 Decode 触发超载 → 入口全面拒单 → Prefill 空转 → Decode 排空后入口再次放行过量请求。鉴于逐请求输出长度预测在高并发下误差大且成本高，Mooncake 采用轻量**系统级负荷预测**：假定在轨请求拥有统一平均解码驻留时间 `td`，推演未来时刻 t 将从 Prefill 流入 Decode 的增量请求与预计完成离场的存量请求，据此估算未来窗口的 TBT 比率作为准入判据，平稳压平震荡峰谷。

## 优点和缺点

**优点（定性对比与核心结果）**：相比将 P/D 耦合在单池的 `vLLM-[4M]`/`vLLM-[20M]`，Mooncake 在保证相同 SLO 约束下展现出了极强的长上下文与过载抗压能力。在 8×A800 集群使用 LLaMA2-70B 架构虚拟模型的端到端评测中：公开长文本数据集 ArXiv Summarization（无前缀复用）与 L-Eval（>80% 复用）上，`Mooncake-[3P+1D]` 分别取得 **20%** 与 **40%** 的有效吞吐提升；在 16K–128K 模拟长上下文负载上，Mooncake 彻底消除了长 Prefill 对 Decode 的周期性卡顿，相对被迫退化为单批处理的 vLLM 取得 **50%–525%** 的吞吐飞跃；在 20 机（`10P+10D` vs `20M`）回放 23,000 条真实 Kimi 请求的实验中，Mooncake 使近 **100%** 请求满足 0.1 s TBT SLO（vLLM 仅 **57%**），有效服务请求量高出 **75%**。在 2× 倍速过载压测中，传统后置拒单拒绝 4,183 条，朴素早期拒单降至 3,771 条，而基于预测的早期拒单进一步压低至 **3,589 条**。此外，团队在 8 机预实验（图 8）中还验证了 KVCache 感知与负载均衡联合调度将平均 TTFT 从随机调度的 92.07 s、纯负载均分的 60.41 s 及无均衡缓存调度的 14.36 s 一举降至 **6.26 s**。作为率先跑通生产级 KVCache-centric P/D 分离全栈架构并开源工业界真实前缀轨迹与系统的 FAST '25 最佳论文，本文属于里程碑式的 **Fundamental** 工作。

**缺点与局限**：首先，**评测基线选取存在明显局限**：主实验仅与耦合式引擎 vLLM 对比，**未与同期同构的分离式/分块系统（如 DistServe、Splitwise、Sarathi-Serve）或前缀树系统（SGLang RadixAttention）做同台定量基准对比**；且所有可复现实验均采用随机权重虚拟模型（dummy LLaMA2-70B）替代生产真实模型（虽然对计算与访存耗时模拟等价，但无法检验语义层或真实输出长度分布耦合效应，如第 4 节也指出开源轨迹隐去了实际文本）。其次，**P/D 资源池比例目前仍是静态预设**（如 `3P+1D`、`2P+2D`、`10P+10D`），论文自身实验已暴露 `2P+2D` 在 ArXiv/L-Eval 上因负载失衡反而在 TTFT 劣于 `vLLM-[4M]`，但跨时段弹性将空闲 Prefill 节点热切换为 Decode 节点的能力尚未实现（留待未来工作）。第三，**过载预测与阈值调参仍较粗糙**：系统级预测假设所有请求具有相同的均等解码时间 `td`，遇到多业务混杂导致输出长度双峰分布时可能失准；而核心缓存迁移权衡参数 `kvcache_balancing_threshold` 在文中仍依赖人工手动整定，尚未实现基于实时 RDMA 拥塞反馈的自适应调节。
