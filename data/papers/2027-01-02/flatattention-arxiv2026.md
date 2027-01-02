## 解决了什么问题

本文针对混合专家（MoE）大模型推理中 Attention 算子计算与访存占比愈发占据绝对主导（实测 DeepSeek-v3-671B 长上下文解码阶段 Attention 占全部浮点运算达 **71%**），而在新型阵列平铺式（tile-based many-PE）空间加速器与晶圆级多芯系统上直接沿用 FlashAttention 式“单 Tile 独立处理单头”数据流会受困于单 Tile 局部 SRAM（L1）容量过小、导致 HBM 带宽墙再度卡死的问题，提出了“数据流与片上网络（NoC）集合通信原语协同优化”方案 **FlatAttention**。其核心 contribution 包括三方面：第一，将单头或分组注意力块的边界从单 Tile 跨界“拍平（flatten）”到由 `G_x × G_y` 个 Tile 组成的协同组上，聚合全组 L1 容量使片上分块尺寸放大 N 倍、理论 HBM I/O 复杂度按 `1 + S / (N·M)` 同比例锐减，同时配合路由器内硬件流片复制多播（HW multicast）与树形归约（HW reduction）将膨胀的 Tile 间通信压成极低延迟，并引入双头异步调度彻底掩盖 DMA 与 Softmax 向量耗时；第二，提出统一适用于 MHA、GQA、投机解码与 DeepSeek-v3 MLA（权重吸收转化为 MQA）的**“先保单 Tile 矩阵引擎利用率、再最大化协同组规模”**通用分块缩放准则，在对齐 NVIDIA GH200 峰值算力与 HBM4 带宽（4 TB/s）的 32×32 Tile 模板上取得计算受限核平均 **86%** 算力利用率与访存受限核平均 **78%** 带宽利用率，平均领先 GH200 实测 FlashAttention-3 / FlashMLA **1.9×**；第三，在 8×8 晶圆级互连的 64 颗加速器系统上端到端建模 DeepSeek-v3-671B FP8 推理（EP32-PP2），在 50 ms TPOT 延迟红线下比 96 卡 H800 集群基线实现 **1.9×** 系统总吞吐提升与 **1.4×** 单用户延迟降低。

## 为什么会发现这样的问题

文章从两组实测 Roofline 数据（Figure 1）切入痛点：即便是在 Hopper GH200 上运行高度调优的 FlashAttention-3（prefill）与 FlashMLA（decode），实测性能仍普遍只能触及 Roofline 天花板的 **26%–64%**；其根因在于 FlashAttention 的 I/O 复杂度公式为 `2·B·H·D·S·(1 + S/M)`，一旦硬件转向由成百上千个小算力 Tile 组成的新型空间架构（类似 Tenstorrent Blackhole、AMD NPU、Cerebras 或 ETH 自研阵列），单个 Tile 配到的 L1 暂存器往往只有几百 KiB（例如本文 384 KiB），分块大小 M 被死死按住，遇到 S = 4096 长序列时 `S/M` 高达 32 倍，所有 Tile 各自反复从边缘 HBM 重复拉取 K 和 V，整片芯片再度退化成严重受限于 HBM 带宽的慢系统。

纵观既有相关方向（Table III）：传统单 Tile/单 SM 方案（FlashAttention-2、FLAT、Fusemax）刻意回避芯片内 Tile 间通信，放弃了跨 Tile 共享 K/V 的巨大红利；GPU 侧刚萌芽的集群融合方案（ClusterFusion）虽利用 Hopper GPC 内 SM-to-SM 通信做单维拍平，但协同规模被硬件死锁在单个 GPC（最多 8–16 个 SM）内；而面向空间阵列的早期工作（Zen-Attention、COMET）要么未开放完整融合细节，要么仅把集合通信当作调度级被动代价模型，缺少“用轻量 NoC 硬件集合原语反过来赋能二维 Tile 组协同数据流”的体系结构协同设计；至于 WaferLLM，它依赖整模型全塞进晶圆片上 SRAM 的假设，一旦面对 671B 这类放不进单芯片/片上 SRAM 的大模型即失去算子层融合能力。

## 问题的具体定义

工作负载覆盖现代 Transformer 推理中的全系注意力变体——标准 MHA（Prefill 与 Auto-regressive / Speculative Decode，序列长度 S ∈ [512, 4096]，头维 D ∈ {64, 128}）、GQA 以及 DeepSeek-v3-671B 所用的 MLA（开启 MTP 投机长度 2、接受率 0.7）加上门控 FFN/MoE 的完整解码层（FP16 算子对比对齐 GH200；端到端 671B 评测采用 FP8 精度、KV 长 4096、TPOT ≤ 50 ms SLA）。

硬件模型建立在开源事件驱动仿真器 **GVSoC** 之上并拓展出可参数化框架 **SoftHier**（经开源 RTL 校准：RedMulE 矩阵引擎平均周期误差 0.17%，FlooNoC 硬件集合通信误差 6%–12%，HBM 由 DRAMSys 建模）：单芯片基准为 32×32（1024 个）Tile 二维网格，每 Tile 含 1 颗 RISC-V 标量控核、4 个 Spatz RVV 向量引擎（配定制指数单元）、1 个 RedMulE 脉动矩阵引擎（32×16 CE，1024 FLOP/cyc @ FP16）、384 KiB L1 暂存器与 DMA，965 MHz 下总算力与南侧双 HBM4 栈（4 TB/s）对齐 GH200（端到端 FP8 晶圆级研究升频至 1.9 GHz、每芯 128 GiB HBM4、8×8 芯片间采用 2D Mesh D2D 链路 1 TB/s 或 160 GB/s、256 ns 延迟）。评价指标涵盖算子耗时分解、HBM 流量与带宽利用率、矩阵引擎利用率、系统总吞吐（tokens/s）与单用户 TPOT（ms），并与软件顺序/树形集合实现、GH200 实测基线以及 Huawei CloudMatrix 384 / DeepSeek H800 96 卡方案对比。

## 采用了什么方法

FlatAttention 的本质是用**“低成本片上二维网格硬件集合通信”去置换“极其昂贵的片外 HBM 重复读写”**，具体通过三层技术落地：

```diagram
  [HBM4 Controllers (South Edge)]
        │  (Only Diagonal Tiles (i==j) fetch Q, Kᵀ, V slices & store final O -> avoids NoC link contention)
        ▼
  +-------------------------------------------------------------------+
  |  Tile Group (G_x × G_y tiles, aggregate L1 = G_x·G_y · 384 KiB)   |
  |                                                                   |
  |  Diagonal Tile (i,i) ──[HW Row Multicast]──► Q slice to row i     |
  |  Diagonal Tile (j,j) ──[HW Col Multicast]──► Kᵀ,V slice to col j  |
  |        │                                                          |
  |        ├──► Tile Local: S = Q·Kᵀ (RedMulE), local rowmax & sum    |
  |        ├──► [HW Row Reduction + Row Multicast]: global m, l sync  |
  |        ├──► Tile Local: P·V -> partial O (RedMulE)                |
  |        └──► [HW Row Reduction] ──► Diagonal Tile -> HBM4 Store O  |
  |                                                                   |
  |  *Async Double-Head Schedule: Matrix Engine(Head0) || DMA+Vec(Head1)|
  +-------------------------------------------------------------------+
```

**二维分块拍平与硬件集合原语协同（§III-A–B, §IV）**：假设单 Tile 受 L1 容量限制只能缓存 M = B_r = B_c 的块，FlatAttention 把 `G_x × G_y` 个邻近 Tile 编成一个协同组，共同持有放大后的大块 `(G_y·B_r, G_x·B_c)`，各 Tile 内部再做二次分片处理 `(B_r/G_y, B_c/G_x)` 切片。由于组内不同行列 Tile 需频繁广播 Q/Kᵀ/V 并汇总局部最大值 `m`、指数和 `l` 与部分输出 `O`，若用软件逐跳发包（`SW.Seq`）或软件树通信（`SW.Tree`），在 32×32 规模上片上通信反噬总耗时超 65%、性能比 FlashAttention 还差。为此，FlatAttention 依托 FlooNoC 路由器内建的**流片级复制硬件多播与硬件规约原语（HW Collectives）**，在 32×32 网格上分别比软件树快 **5.1× / 10.9×**、比顺序发包快 **30.7× / 67.3×**；更巧的是，为避免同一行多个 Tile 并发访问边界 HBM 控制器在 Mesh 链路上自相踩踏，所有 HBM 读写**严格交由组内对角线 Tile 代理发起**再向行/列多播（这一规则同样复用在 GEMM 的 SUMMA 数据流中）。

**双头异步流水线与注意力变体统一规约（§III-C–D）**：即使消除了通信与 HBM 瓶颈，向量引擎算 Softmax 与矩阵引擎跑 `Q·Kᵀ` / `P·V` 串行排队仍拉低利用率。FlatAttention 将两个独立注意力头（或两个不共享数据依赖的输出行块）交叉映射到同一 Tile 组上，利用 DMA、Spatz 向量单元与 RedMulE 矩阵单元的硬件异步性，使“Head 1 的数据搬运与在线 Softmax”完全隐藏在“Head 0 的重型矩阵乘”耗时阴影下。针对推理解码阶段，FlatAttention 把形态各异的变体全数等价变形为同一二维注意力矩阵模板：普通自回归解码退化为单行 Tile 组（`B_r = 1`、拉长 `B_c` 吃满全组 L1 来复用 KV Cache）；GQA 按组大小 G 把同组多头 Query 拼成虚拟长序列 `1 × G` 转回 GEMM；DeepSeek-v3 MLA 则通过矩阵结合律把 KV 上投影矩阵 `W^{UK}` 预先“吸收”进 Query 侧投影 `W^{UQK}`、将 `W^{UV}` 留到输出端合并，把 MLA 无损化归为 MQA 统一调度。

**防“过拍平（Over-Flattening）”分块准则与晶圆多芯映射（§V-B–C）**：论文敏锐发现协同组不是越大越好——若序列较短（如 S = 512）而硬把组拉到 32×32，每 Tile 分到的微切片仅 `16×16`，RedMulE 矩阵阵列利用率会断崖跌至 **20%**，且 ~200 周期的 HBM 延迟等固定同步开销无法被过短的矩阵计算掩盖（作者称之为 **over-flattening**）。据此确立先导准则：**先沿 Tile 网格与 384 KiB L1 约束锁定单 Tile 利用率 > 95% 的最优切片（实测 `128×128`，达 98% 利用率），再在总计算量够分的前提下尽量扩大协同组规模**。跨 64 颗芯片部署 DeepSeek-v3-671B 时，系统系统对比了 PP、纯 EP 与 EP–PP 混合并行，最终在 **EP32–PP2** 上平衡了全专家激活批大小与 2D Mesh D2D 多跳通信开销。

## 优点和缺点

**优点（定性对比与核心结果）**：FlatAttention 是一篇架构洞察清晰、定量归因严谨的空间数据流佳作。一方面，它用极精准的消融拆解证明了“没有硬件级 NoC 集合原语，多 Tile 拍平反而负收益（FlatSC < FA-3，FlatTC 仍有 >65% 通信占比）；有了硬件集合原语（FlatHC）和双头异步掩盖（FlatAsync），在 `D128, S4096` 上一举实现比同硬件 FA-3 快 **4.1×**、HBM 流量直降 **16×**、矩阵利用率高达 **92.3%**”；另一方面，它从底层芯片微架构（GH200 同等算力/带宽下的 1.9× 平均跨变体提速）一路贯穿到 64 芯晶圆系统级 671B 模型端到端推理（单芯吞吐相对 96 卡 H800 基线达 **2.9×**、在 1 TB/s 与 160 GB/s 两档 D2D 带宽下均显著优于对手）。由于核心算法仍扎根于 FlashAttention 在线 Softmax 归约与既有 SUMMA / FlooNoC HW Collectives 扩展，属于在空间阵列与大规模集群上极其扎实巧妙的系统集成与扩展优化，因此定性为高水准的 **Incremental** 工作。

**缺点与局限**：第一，**高度依赖全栈定制模拟器且未计入真实物理实现约束**：全部加速器与晶圆数据均出自自研事件模拟器 SoftHier/GVSoC（连对比 GH200 的数据也是与作者自己跑的开源仓库做仿真对比），尚未真正综合出全芯片面积与功耗分布——尤其值得注意的是，文中在 32×32 单芯实验设 965 MHz、到了晶圆端到端直接为了“对齐 GH200 FP8 峰值”将同一套 RedMulE 阵列主频拔高近一倍至 **1.9 GHz**，并未论证 RedMulE + 384 KiB L1 + 硬件集合路由器在如此高频下的物理时序收敛与真实功耗/散热密度（wafer-scale 散热墙向来严苛）。第二，**晶圆级与 GPU 集群对比存在拓扑与负载前提不对等**：Table II 中将自己配备最新 4.0 TB/s HBM4 与 1 TB/s D2D 链路的未来假想 64 芯晶圆系统，去对比上一代 HBM3/3.6 TB/s、跨节点靠 400 Gbps RDMA 的 H800 96 卡方案，且自研晶圆系统按“核计算与 C2C 通信完全串行屏障隔离（Fig. 5e）”建模，同时假定整套 671B 模型与 4K 上下文 KV 能由 64×128 GiB HBM4 宽裕装下、且 EP 全激活在 batch = 256 下的通讯拥塞仅限于简单 D2D 模型。第三，**短序列与极度动态负载适应性有限**：over-flattening 分析已表明在短序列或小批单请求（low batch TPOT 极低区）下 FlatAttention 与 FlashMLA 几乎拉不开差距，而在动态变长请求的实际调度编译侧也未给出自动组形规划编译器支持。
