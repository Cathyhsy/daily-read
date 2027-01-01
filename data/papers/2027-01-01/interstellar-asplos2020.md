## 解决了什么问题

本文针对深度神经网络（DNN）加速器设计领域“数据流（dataflow）与存储层次耦合不清、各家方案无法在同一基线下公平对比”的问题，提出以嵌套循环变换为统一语言的形式化分析与硬件生成框架 Interstellar。核心 contribution 有三项：第一，将卷积与全连接层归约为七层嵌套循环，建立涵盖 **Dataflow（空间循环展开）**、**Loop Blocking（循环分块与重排）** 与 **Resource Allocation（PE 数量与各级存储容量）** 的三维设计空间与形式化数据流分类法（`U | V` 表示法，支持同维多循环复制 replication）；第二，以极小扩展（`systolic` 与 `accelerate` 原语）改造 Halide 调度语言及其 FPGA/ASIC（Catapult HLS + 28 nm 综合）硬件后端，仅通过切换调度即可复现并生成任意密致 DNN 加速器；第三，推翻“必须精挑细选某种神奇数据流才能拿高能效”的行业迷思，证明只要做好循环分块与支持 replication，多种数据流都能达到相近的最优能效，真正的决定性杠杆是**逐级收敛、不被单一层级垄断能耗的存储层次配比**，并据此构建自动优化器，在保持吞吐不变下相比 Eyeriss 基线在 CNN、LSTM、MLP 上分别取得最高 4.2×、1.6×、1.8× 能效提升。

## 为什么会发现这样的问题

从 NeuFlow、DianNao/DaDianNao/ShiDianNao、Eyeriss/Eyeriss v2 到 Google TPU 与 Tangram，早期 DNN 加速器论文纷纷宣称自家微架构与数据流（Weight Stationary、Output Stationary、Row Stationary 等）具有独特优势。但从 related works 看，这些研究不仅使用了不同的硬件资源预算（PE 规模、片上寄存器文件 RF 与全局 SRAM 容量），也极少公开各自配套的循环分块策略（往往手工微调或小范围穷举），导致软件调度收益与硬件资源收益严重纠缠，甚至出现关于“何种数据流最优”的相互矛盾结论。

此前 Timeloop 与 MAESTRO 已意识到需要用循环空间或以数据为中心的指标统一建模加速器，但多停留在解析评估层面，缺乏直接打通从统一调度描述到真实 RTL 综合验证的编译器闭环；而传统多面体框架虽也能做仿射循环变换，却不如 Halide 原有的“算法与调度彻底解耦”语义紧凑，且缺乏直接面向脉动阵列的硬件生成能力。因此，拆解数据流、分块与硬件资源三者的正交贡献，属于理解空间加速器本质的基础性问题。

## 问题的具体定义

工作负载聚焦密致神经网络中的计算与访存主导算子——卷积层（CONV，包含批量 `B`、输出通道 `K`、输入通道 `C`、输出特征图宽高 `X × Y` 与卷积核宽高 `FX × FY` 共七重循环，见 Algorithm 1）及全连接层（FC，令空间与卷积核维度上界为 1 的特例），以及由其组成的 CNN（AlexNet、VGG-16、GoogLeNet、MobileNet）、LSTM（LSTM-M/L、RHN）与 MLP 网络，全部采用 16-bit 定点/算术精度。

给定硬件设计空间 `(Dataflow, Loop Blocking, Resource Allocation)`：其中资源向量包括阵列 MAC 数量 `N` 及多级存储容量 `(S₁, S₂, ..., S_L)`；能量目标函数为最小化总能耗 `E = ∑_{i=1..L} #acc_i × e_i`，其中 `#acc_i = ∏_{j=i..L} RT_j` 由各层循环分块决定的数据复用次数 `RT_j` 决定，单位访问能耗 `e_i` 由各层存储容量 `S_i` 经 CACTI 6.5（SRAM）和 Cadence Xtensa 28 nm 标准单元库（RF、MAC、邻近跳通信）标定（例如 16 B RF 仅 0.03 pJ、512 B RF 达 0.96 pJ，16-bit MAC 为 0.075 pJ，一跳通信 0.035 pJ，32–512 KB SRAM 为 6–30.375 pJ，DRAM 为 200 pJ）。约束为满足片上面积与吞吐/计算利用率目标（评估以 400 MHz 综合无违例、并与 28 nm 综合功耗误差 < 2% 校准）。

## 采用了什么方法

Interstellar 的核心方法是将硬件架构参数与软件映射共同翻译为 Halide 调度原语，并通过扩展编译器同时支持“物理 RTL 生成”与“快速解析搜索”两条路径：

```diagram
  Halide 算法 (纯函数式 RDom 7 重循环)
         │
         ▼
  Halide 调度原语 (三维正交控制)
    ├── split / reorder        ──► Loop Blocking (逐层分块与数据复用)
    ├── in / compute_at        ──► Resource Allocation (双缓冲 SRAM/RF 层次与容量)
    └── unroll / systolic      ──► Dataflow & PE 微架构 (脉动阵列 / 归约树 / replication)
         │
         ├──► 硬件后端 (Catapult HLS -> Verilog -> 28nm Synopsys DC @400MHz)
         └──► 解析能量模型 (28nm CACTI/标准单元校准, <2% 误差) -> 剪枝自动优化器
```

**统一循环数据流分类法（`U | V` 与 Replication）**：针对二维 PE 阵列，记 `U | V` 表示分别沿垂直与水平方向空间展开（unroll）的循环维度。例如 `X | Y` 为 Output Stationary、`FX | FY` 或 `C | K` 为不同复用模式的 Weight Stationary、`FY | Y` 对应 Eyeriss 的 Row Stationary。当单个循环尺寸不足以填满阵列（如 `C = 3` 映射到 16 行导致 3/16 利用率）时，需要在同一物理维度上同时展开多个循环（即 **replication**，记为 `U | VW` 或 `UW | V`）。作者还把脉动阵列邻近 PE 间的数据传递也纳入通信距离分层的存储模型中：最左侧循环对应最近邻单跳通信，右侧循环对应跨组多跳通信。

**Halide 调度扩展与硬件生成**：在原有 `split`/`reorder`（决定分块与顺序）和 `in`/`compute_at`（在指定循环层插入双缓冲片上存储并由循环上界自动推导 buffer 容量）基础上，Interstellar 重载 `unroll` 以表达空间并行展开，并新增 `systolic`（区分直接邻近通信的脉动阵列与默认的归约树 PE 组织，二者可任意组合，如脉动节点内部再嵌套归约树）与 `accelerate`（界定加速器边界）原语；同时在硬件生成层加入跨层硬件虚拟化，使同一物理阵列分时复用执行 DNN 各层，避免为每层单独综合硅面积。

**两条核心设计准则与自动优化器**：基于对 AlexNet/GoogLeNet 等层级的全景扫描，论文提炼出两条关键洞察并以此对搜索空间激进剪枝：
1. **Observation 1（分块主导能效、Replication 主导利用率）**：在同等硬件资源与最优分块下，不同数据流的能耗高度接近（AlexNet CONV3 仅约 30% 的分块方案能落在最优能耗 1.25× 内，远比数据流选择敏感）；无 replication 时阵列利用率差异剧烈，加上 replication 后多数数据流均能接近满载，其中 `C | K` 因通道维较大且能天然兼顾 CONV 与 FC/MLP，在 AlexNet CONV3 上比 `FY | Y` 高出约 20% 利用率。因此优化器可直接锁定 `C | K` 数据流，将搜索集中到循环分块与存储分配平面。
2. **Observation 2（存储层级能耗均衡律）**：由于 512 B 大 RF 单次访问能耗高达 0.96 pJ（MAC 的 12.8×），若 98% 访问都落在 RF 层会导致 RF 独占整颗芯片绝大多数能耗。高效存储层次不应让任何单一片上层级垄断总能耗（DRAM 主导且已达强制冷启动下界的 memory-bound 层除外）。引入两级私有 RF（如 16 B + 128 B/256 B）配 256 KB 全局双缓冲 SRAM，并保持相邻存储层级容量比在 **4–16×** 区间，即可在最小化总访问能耗的同时最大化片上数据复用。

## 优点和缺点

**优点（定性对比与核心结果）**：相比只做公式推演或局部对比特定加速器的早期工作，Interstellar 在同一 28 nm 工艺与统一编译后端下做到了可控对比（解析模型与三款实测综合 ASIC 设计 OS4/OS8/WS16 误差 < 2%），第一次把“数据流争论”还原为“分块、replication 与存储层次配比”三大正交要素。定量上，将 RF 从 512 B 缩减至 32–64 B 即可使 AlexNet 总能耗改善最高 2.6×，再加入两级 RF（16 B + 256 B）可进一步提升 25%；自动优化器在保持吞吐不变下输出统一的两级 RF（16 B、128 B）+ 256 KB 全局双缓冲 SRAM 方案，相比类 Eyeriss（`C | K` + 512 B RF）与类 TPU（`C | K` + 8 B RF + 64 KB + 28 MB）双基线，在 VGG-16、GoogLeNet、MobileNet 上分别取得最高 3.5×、2.7×、4.2× 能效提升，在 LSTM 与 MLP 上最高提升 1.6× 与 1.8×，并达到 0.35–1.85 TOPs/W（28 nm，16-bit）。结合其对领域研究范式的深远塑造（后继大量 DSE 与编译映射框架沿用了其三维分解与存储均衡律），本文属于明确的 **Fundamental** 工作。

**缺点与局限**：第一，工作负载与模型边界仅覆盖**静态、密致、标准 2D CONV/FC/LSTM**，完全未涉及稀疏压缩（如 EIE/SCNN）、动态控制流或当今大模型核心的 Attention（SoftMax 归约与长序列 KV 访存）及跨层算子融合数据流（如 Tangram/Fused-Layer）。第二，为了使解析模型保持简洁，Section 6.1 明确**忽略了片上互连带宽与拥塞约束**对 replication 多跳通信延迟/吞吐的真实惩罚，而该惩罚在实际物理阵列（尤其高扇出广播或多组复制时）往往决定能否达到理论利用率。第三，能量标定假定 16-bit 定点与 28 nm 工艺中各存储访问能耗严格随容量增长，虽然作者声明结论跨工艺成立，但片上 SRAM/RF 泄露功耗、高并发 banked SRAM 端口冲突以及 HBM/3D 堆叠内存边界并未纳入同一优化模型。第四，自动优化器本质上是基于经验比值（4–16× 相邻容量比与锁定 `C | K`）的启发式剪枝，对于跨算子异构（如 Conv 与 Depthwise Conv 混跑）时的全局折中并无最优性保证。
