## 解决了什么问题

本文针对自回归生成式 Transformer 大模型（如 GPT-3）在线推理服务中“吞吐与延迟严重互相掣肘”的核心系统难题，提出了分布式大模型服务系统 **Orca**（即现代业界通称 **Continuous Batching / 连续批处理** 范式的开山之作）。文章的核心 contribution 有三点：第一，打破传统服务系统与执行引擎之间以“完整请求（request）”为粒度的黑盒交互契约，提出**迭代级调度（iteration-level scheduling）**，允许调度器在每一次前向迭代（生成单个 token）之后立即回收已完成请求并插队接入新到达请求；第二，提出**选择性批处理（selective batching）**，把各请求长度不一、无法对齐的变长状态仅局限于 Attention 算子内部拆开逐个计算，而把占参数读写主体的 Linear、LayerNorm、GeLU 等操作压平为二维 `[∑L, H]` 张量统一批处理；第三，设计面向百亿至三千亿参数模型的分布式架构（分离 gRPC 控制面与 NCCL 张量数据面、基于 `max_tokens` 预留防死锁 KV 槽位、跨机器无气泡流水线并行），在 175B GPT-3 模型同等延迟约束下相对 NVIDIA FasterTransformer 实现高达 **36.9×** 吞吐提升。

## 为什么会发现这样的问题

作者观察到传统 AI 服务架构（如 Triton Inference Server + TensorRT/FasterTransformer）是为 ResNet、BERT 这类“单次前向即得结果”的判别式模型设计的，照搬到自回归生成式模型时会引发严重的结构性失配：

- **早结束与晚到达浪费（C1）**：生成任务按 token 逐步自回归迭代，同一批请求中提示词长度和输出长度千差万别。采用**请求级调度（request-level scheduling）**时，执行引擎必须等批内最慢的那个请求吐完 `<EOS>` 才整批返回。这造成三重浪费：已经结束的请求不能提前返回给客户端（徒增尾延迟）、后续每步都在为已结束位置做无效计算或填零（浪费算力）、新到达的请求只能干等整批跑完才能入队（拉高排队延迟）。此外，FasterTransformer 等在跨节点流水线并行时还需把批再切微批（microbatch），不得不在“批大吞吐高”与“微批多气泡少”之间痛苦折中。
- **不规则张量阻断批处理（C2）**：即便想改成每步重新组批，传统张量执行引擎要求同批输入必须规整拼成 `[B, L, H]` 三维张量且拥有相同的历史 KV 长度。一旦同一批内混入“刚进来的多 token prefill 请求”和“历史序列长度各异的 decode 请求”，输入长度与 KV 长度全都不齐，批处理瞬间失效；即便是专为动态图设计的细胞级批处理系统 **BatchMaker**（EuroSys '18，面向 RNN），也因为 Transformer 每个 token 位置 t 依赖的 KV 切片形状随 t 变化而视为“不同算子细胞”，在数百 token 跨度下几乎退化为串行执行。

作者抓准了大模型解码的本质瓶颈：**GPU 全局显存带宽主要被读取巨型权重矩阵（QKV/Out/MLP）消耗，而非没有参数的 Attention 点积本身**。因此，只要保住大线性层的 token 级批处理以摊薄权重读取，Attention 就算拆开算也几乎不伤性能。

## 问题的具体定义

输入为到达率服从泊松分布、携带变长输入序列（实测仿真分布 `U(32, 512)`）及最大生成上限 `max_tokens`（生成长度分布 `U(1, 128)`）的并发推理请求流；目标模型为需多卡甚至多机分布式部署的 Decoder-only GPT 系列（13B、101B、175B、341B，序列上限 2048，FP16 权重与激活）。

系统约束为有限 GPU 显存（单机 8×40 GB A100 NVLink、多机 1.6 Tb/s InfiniBand 互联）与严格的互动式延迟要求；必须保证不会因动态接纳过多长请求导致 KV Cache 耗尽而死锁。主要评价指标为系统吞吐（req/s）、中位归一化端到端延迟（ms/token，总延迟除以生成 token 数）及同延迟水平下的吞吐对比；对照基线为 NVIDIA FasterTransformer（配动态组批调度器并遍历最优 `(max_bs, mbs)` 组合）。

## 采用了什么方法

Orca 打破了“外层服务系统 + 底层黑盒引擎”的刚性接口，用 C++（约 1.3 万行）将调度器、Attention K/V 管理器与分布式执行引擎深度耦合，整体结构如下：

```diagram
  Client Requests ---> [ Endpoint ] <---> [ Request Pool (token states) ]
                                                  |  (every iteration)
                                                  v
                                      [ Iteration-level Scheduler ]
                                      (FCFS + max_bs + n_slots check)
                                                  |
                  Control Plane (gRPC)            v            Data Plane (tokens)
                +-------------------------+---------------+-------------------------+
                |                         | Engine Master |                         |
                v                         +---------------+                         v
       +------------------+                                                +------------------+
       | Worker 1 (Ctrl)  | -- gRPC (req_id, tok_idx, n_in) -------------> | Worker 2 (Ctrl)  |
       +------------------+                                                +------------------+
       |  GPUs (Layer1-2) | == NCCL (Tensor Inter-layer / Intra-layer) ==> |  GPUs (Layer3-4) |
       |  [QKV Linear] (batched [∑L,H]) -> Split -> [Attn per-req + KV] -> Merge -> [Out/MLP]  |
       +------------------+                                                +------------------+
```

**迭代级调度与多批无气泡流水线（§3 S1, §4.2）**：调度器维护一个持续运行的请求池。在每个调度周期，Algorithm 1 按先来先服务（iteration-level FCFS，按到达时间排序保证先到请求的已执行步数不低于后到者）选出至多 `max_bs` 个当前未处于 `RUNNING` 状态的请求，打包注入执行引擎运行**恰好一次前向迭代**；只有当处于飞行中的批次数 `n_scheduled` 达到机群流水线级数 `n_workers` 时，主控才阻塞等待最先完成的批次返回结果，立刻剥离已产生 `<EOS>` 或达上限的请求返回客户端，并让池中刚到达的新请求在下一拍立即“搭便车（hitch a ride）”进入同一并发队列。这种跨批次天然流水线化彻底消除了 FasterTransformer 切分微批带来的流水线气泡与有效批大小缩水。

**防 KV 显存死锁的保守槽位预留（§4.2）**：为避免并发请求的 KV Cache 随生成步数增长撑爆显存导致所有在途请求集体卡死，调度器与 Attention K/V 管理器配合引入全局预算 `n_slots`。每当一个新请求首次（`INITIATION` 状态）被选中时，调度器检查剩余槽位是否能容纳其整个生命周期最坏情况下的 `max_tokens`（即 `n_rsrv + req.max_tokens ≤ n_slots`），预先扣除并直到该请求彻底结束后才释放。这使得系统运营者无需反复压测调参，只需按硬件剩余显存把 `n_slots` 设到最大即可杜绝 OOM 死锁。

**选择性批处理与非对称张量融合（§3 S2, §5）**：在一个批次混有 prefill（如 2 token、3 token）与 decode（各 1 token）请求时，层输入被拼成不带 batch 维度的扁平二维张量 `[∑L, H]`（如 `[7, H]`）。LayerNorm、QKV Linear、Out Linear、Add、GeLU 等算子仅作用于各自 token，直接在该扁平张量上跑全批 GEMM，把从显存读一次模型权重的带宽成本摊薄到全部活跃 token 上；唯独在进入 Attention 前插入 `Split` 按请求拆回独立形状，每条请求结合 K/V 管理器中取出的专属历史键/值完成各自注意力计算后再 `Merge` 回 `[∑L, H]`。为了弥补逐请求串行启动 Attention CUDA kernel 的开销，Orca 进一步把同一个批里所有不同形状的 Attention thread block 拼接融合进**单次混合维度 CUDA kernel** 中发射，尽管各 block 负载与生命周期不均，实测仍大幅提升了 SM 利用率并消除了启动延迟。

**控制面与数据面解耦（§4.1）**：传统分布式推理引擎（如 FasterTransformer、Megatron-LM）习惯通过 NCCL 在 GPU 通信通道里顺带广播元数据，导致每步迭代都要在 CPU 与 GPU 之间强制同步。Orca 明确把用于 CPU 控制线程下发 kernel 的控制消息（请求 ID、阶段标识、token 索引与当前 token 值）剥离到纯 CPU 侧的 gRPC 通道上异步前传，而把 NCCL 专留给张量并行与流水线并行的中间激活数据传输；且只有最后一个 Worker 会在迭代末同步取回输出 token 发还 Engine Master。

## 优点和缺点

**优点（定性对比与核心结果）**：Orca 极其精准地抓住了生成式 Transformer 推理的两大底层物理事实——自回归多步特性与非 Attention 层权重访存主导性，用极为简洁干净的“迭代级调度 + 选择性批处理”奠定了后来 vLLM、TensorRT-LLM、SGLang 等几乎所有现代 LLM 服务引擎的基石。定量结果同样极具说服力：在引擎微基准测试中（齐长同退、关闭调度差异），13B 与 101B 上不批处理 Attention 的 Orca 与全批处理的 FasterTransformer 耗时几乎持平（证实 Attention 不批处理的代价可忽略），而到了双流水线 175B 上得益于控制/数据面解耦即反超 FasterTransformer 最高 **47%**，且不因按最大序列长度静态预分配 KV 而过早 OOM；在模拟真实泊松到达与变长混合的端到端测试中，175B（16 卡）在 190 ms/token 中位延迟下，FasterTransformer 仅能维持 0.185 req/s，Orca 达到 **6.81 req/s**（**36.9×** 加速），341B（32 卡）同样拉开数量级差距；即便在所有请求输入输出长度完全齐一的同构负载上，Orca 在多节点配置下也全面优于 FasterTransformer。这是当之无愧的 **Fundamental** 级系统经典。

**缺点与局限**：受限于 2022 年的技术语境，以今日眼光审视 Orca 存在四项清晰局限：第一，**KV 显存预留按 `max_tokens` 静态连续分配，碎片与浪费极高**——如果用户设置 `max_tokens = 2048` 但模型 50 个 token 就输出了 `<EOS>`，剩余接近 98% 的预留槽位在整个请求完成前一直被白白占着且无法跨请求共享（这正是次年 SOSP '23 PagedAttention/vLLM 解决的核心痛点）。第二，**混合 prefill 与 decode 的 Chunked-Prefill 尚未成形**——虽然选择性批处理允许 prefill 和 decode 同批走过线性层，但一个超长 prompt（如几千 token）的 `INITIATION` 迭代仍会一次性阻塞同批正在 decoding 的所有低延迟请求（即后来 Sarathi-Serve / DistServe 针对的 TTFT–TPOT 干扰问题）。第三，**评估采用合成负载与无模型权重模拟**——实验因缺乏真实线上 trace 而采用了均匀分布长度且强制关闭 `<EOS>` 提前终止，并在纯随机权重下跑通结构。第四，**调度策略偏单一且强耦合引擎**——仅支持 FCFS 与固定 `max_bs`，缺少抢占（preemption）/换出（swap）与 SLA 感知优先级，且作者在 §7 坦承打破了 Triton 等通用服务系统与执行引擎之间的清晰抽象边界。
