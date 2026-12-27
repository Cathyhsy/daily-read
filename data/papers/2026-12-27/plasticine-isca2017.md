## 解决了什么问题

本文针对传统细粒度可重构硬件（FPGA）受限于比特级可编程带来的面积功耗冗余与低主频，以及现有粗粒度可重构阵列（CGRA）难以同时兼顾高算力密度、稀疏/稠密混合访存效率与快速高层编译的问题，提出了面向并行模式（Parallel Patterns）的粗粒度空间可重构架构 **Plasticine**。核心 contribution 在于三点：第一，直接从 `Map`、`FlatMap`、`Fold` 和 `HashReduce` 四类并行模式抽象出硬件微架构需求，设计出由同构 Pattern Compute Units（PCUs）、Pattern Memory Units（PMUs）及三层静态混合互连构成的 16×8 阵列；第二，通过分布式与层次化控制协议（顺序、粗粒度流水、流式）及 PMU 可重构多体/N-buffer 便签存储器（scratchpad），使编译器无需比特级布局布线即可在数分钟内完成多层嵌套应用的映射；第三，在 28 nm 工艺下实现 113 mm²、49 W、1 GHz、峰值 12.3 TFLOPS（FP32）的全系统 RTL 综合与周期精确仿真，在稠密与稀疏基准上相对同工艺 Stratix V FPGA 实现最高 95.1× 加速与 76.9× 能效比（Perf/W）提升。

## 为什么会发现这样的问题

在通用处理器能效停滞的背景下，专用 ASIC 虽能消除取指译码与缓存控制开销，但高昂的 NRE 成本和漫长的流片周期使其难以追赶快速迭代的算法（如机器学习、图分析与数据库查询）。可重构架构本是折中方案，但作者从既有硬件与编译体系中指出了两重结构性错位：

一方面，商用 FPGA（即便引入硬核 DSP 与块 RAM）仍保留比特级可编程逻辑与互连，超过 60% 的芯片面积和功耗消耗在可编程互连上，长组合路径也将主频限制在 150 MHz 量级，使得面向高吞吐算子的算力密度与能效远逊于词级（word-level）数据通路。另一方面，学术界早期 CGRA（如 ADRES、DySER、PipeRench、Tartan、RaPiD、Triggered Instructions）普遍缺乏针对嵌套并行模式的全栈硬件协同：或紧耦合 CPU 共享缓存导致带宽受限且无法处理回边（如 DySER），或仅提供一维流水线缺乏嵌套控制（如 RaPiD），或缺乏支持多体并行/行缓冲/双缓冲的分布式片上便签存储器，抑或迫使所有中间结果绕行全局互连制造拥塞。更重要的是，这些平台往往依赖底层手写编程和数小时的综合编译，无法与高级并行模式语言（如 Delite / DHDL）无缝对接。因此，以“高层并行模式语义”逆向推导出最小完备的粗粒度硬件原语，是突破空间可重构计算“高能效与易编译不可兼得”僵局的关键命题。

## 问题的具体定义

Plasticine 的设计目标是构建一个通用可编程的空间加速器阵列，在有限芯片面积（约 113 mm² @ 28 nm）和功耗预算下，高效编译并执行由嵌套并行模式表达的稠密与稀疏应用。输入程序以基于 Scala/DHDL（Delite Hardware Definition Language）的层次化数据流管道表示，包含最内层无嵌套的计算内核（inner controllers）与外层控制调度循环（outer controllers），以及线性/随机、流式/分块（tiled）的内存访问模式。

系统在硬件层面的约束包括：全阵列采用同构（homogeneous）PCU 与 PMU 以降低编译映射复杂度并保障可布通性（routability）；片外通过 4 个 DDR3-1600 通道（理论峰值 51.2 GB/s）与外界交互，且计时覆盖从加速器 DRAM 发起计算至计算结束的全过程。评估跨度涵盖机器学习（GEMM、GDA、LogReg、SGD、K-means、CNN）、线性代数/金融（Inner/Outer Product、Black-Scholes、SMDV）、数据库（TPC-H Q6）和图计算（PageRank、BFS）共 13 个真实负载，核心指标包括相对专用 ASIC 的可重构面积代价分解、以及相对 28 nm Altera Stratix V FPGA（150 MHz 织物主频，37.5 GB/s 带宽）的资源利用率、执行加速比与 Perf/W。

## 采用了什么方法

Plasticine 的核心设计哲学是**“计算与寻址分离、层次化本地局部性优先、控制与数据网络解耦”**。通过把最内层 SIMD 算子封装在单个 PCU 内，将局部地址计算与数据存储下沉到 PMU，并利用三套独立但拓扑一致的静态流水线互连连接 16×8 的计算/存储单元阵列，最大限度减少对全局互连的争用。

```diagram
  [Host / DHDL] ──(Static Bitstream)──► 16×8 Array (64 PCUs + 64 PMUs, 1:1)
                                            ▲            ▲            ▲
             3 Static Pipelined Networks:  Scalar (32b)  Vector (16×32b) Control (1b)
             (Switches embed outer-loop counters & FSMs)
                                            │            │            │
    ┌───────────────────────────────────────┴────────────┴────────────┴──┐
    │ PCU (6 stages × 16 SIMD lanes, 6 PRs/FU)   PMU (256 KB, 16 banks)  │
    │  · 32-bit Int/FP FUs + Reduction Tree      · Scalar address ALU    │
    │  · Cross-lane Shift Network (stencils)     · Strided/FIFO/LineBuf/ │
    │  · Input FIFOs + Local Counter Chain         Dup + N-buffer offset │
    └───────────────────────────────────┬────────────────────────────────┘
                                        ▼
        4× DDR3 Channels <── Address Coalescing Units <── 34 Address Generators (AG)
```

**Pattern Compute Unit（PCU）与 Pattern Memory Unit（PMU）**：通过覆盖 13 个基准的暴力参数搜索（以单位可用计算面积开销最小为目标），作者将阵列定型为 64 个 PCU 与 64 个 PMU（1:1 比例）。每个 PCU 内部是 **6 级深度、16 条 SIMD 通道**（恰好匹配 64 字节 DRAM 突发粒度）的 32-bit 词级流水线，每级配 6 个流水线寄存器（PR），并内嵌跨通道归约树（支持 `Fold`）与移位网络（支持卷积/模板滑窗复用），输入端均由小 FIFO 解耦生产消费速率偏差。与之配对的 PMU 包含一块 **256 KB（16 个 16 KB bank）** 的便签存储器，并配备独立的 4 级标量地址计算通路（6 寄存器/级），避免地址运算挤占 PCU 宝贵的 SIMD 阶段与输出链路。通过配置地址译码器，PMU 可原生切换四种分体模式：步长分体（线性并行的稠密块）、FIFO 模式（流式访问）、行缓冲模式（滑动窗口）以及全复制模式（支持并行的片上随机 gather），并支持把每个 bank 地址空间划分为 N 段实现通用 **N-buffering**，从而把粗粒度流水线中不同迭代的并发数据隔离在片上。

**三层静态互连与分布式层次控制**：为匹配并行模式的嵌套结构，单元间通过标量（32-bit）、向量（16 词宽）与控制（1-bit）三套完全同构的静态流水线开关盒互连。尤为巧妙的是，外层控制器的计数器与状态机直接嵌入在标量与控制开关盒中（而非占用 PCU），赋予外层同步节点更高的通信扇出度。硬件原生支持三种由编译器推断的控制协议：针对循环携带依赖的**顺序执行**（前向脉冲 token）、支持并发迭代的**粗粒度流水线**（N 个前向 token + 基于静态 M-buffer 容量的信用反压 credit），以及针对超大内核跨多 PCU 级联的**流式细粒度流水**（由消费者端本地 FIFO 空/满信号反压）。

**片外访存引擎与分钟级映射栈**：芯片两侧布设 34 个具有标量地址生成 datapath 的 Address Generator（AG），通过 4 个 Coalescing Unit 对接 DDR3 通道。面对稠密块请求，硬件直接转为突发（burst）传输；面对稀疏负载（如 BFS、PageRank），聚合单元利用 coalescing cache 合并指向同一 DRAM 行的散列请求，充当硬件级 scatter/gather 引擎。在编译端，DHDL 编译器先按并行因子展开外层流水，线性化内层数据流图并分配无限容量的虚拟 PCU/PMU，再利用贪心代价启发式（图规模均小于 200 级、几乎无环）将虚拟单元切分为物理单元，最后在每级不足 1,000 节点的层次化空间内完成布局布线，数分钟即可产出静态配置比特流。

## 优点和缺点

**优点（定性对比与核心结果）**：相比以往依靠低级硬件描述语言和全局互联的 FPGA 与早期 CGRA，Plasticine 通过硬件原生匹配并行模式，同时解决了“可编程/可编译性”与“算力/带宽密度”两大痛点。定量结果方面，在 28 nm 113 mm² 预算下，全芯片面积中 PCU 占 48.16%、PMU 占 30.20%、互连仅占 **16.66%**（显著低于 FPGA 超过 60% 的互连开销），内存控制器占 4.98%。相对同工艺 Stratix V FPGA，Plasticine 在算力受限但具备局部性的负载上爆发力惊人：CNN 加速 **95.1×**（Perf/W 提升 **76.9×**）、GDA 加速 **40.0×**（25.9× Perf/W）、GEMM 加速 **33.0×**（24.4× Perf/W）；在稀疏随机访存负载（SMDV、PageRank、BFS）上依靠硬件地址聚合与更高主频取得 **7.3×–14.2×** 加速（9.3×–18.2× Perf/W）；在顺序外层负载（SGD、K-means）上因仅需少量单元并对其余单元功率门控，同样收获 15.9× 与 11.3× 能效比提升。本文直接奠定了后续商业化可重构数据流处理器（如 SambaNova SN10/SN40L RDU）的硬件体系结构范式，属于毫无疑问的 **Fundamental** 里程碑工作。

**缺点与局限**：首先，**同构通用化带来了显著的静态面积代价与利用率不均**。表 6 消融实验坦诚揭示：将专用 ASIC 泛化为同构、跨应用统一的 PCU+PMU 阵列，累积面积开销平均高达 **11.46×**（范围 3.9×–42.8×，尤以控制密集且并行的稀疏/顺序负载如 PageRank 42.8× 为甚）；即使在固定阵列中，由于 PCU:PMU 锁死 1:1 比例，CNN 因每个 PCU 需绑定 2 个 PMU 导致 PCU 利用率上限被压在 48.9%，而 GEMM 仅采用内积映射且受限于 AG 数量，实际 FU 利用率为 56.0%（PageRank 与 BFS 的 FU 利用率更低至 3.9% 与 3.1%）。其次，**评估口径存在一定时代与基线偏差**：对比 FPGA（Stratix V，仅 6 个绑定通道的 DDR3-800，37.5 GB/s）虽处于同代 28 nm，但未对标当年已支持独立多通道或 HBM 的高端 FPGA，也未提供与同期 GPGPU（如 Pascal）或专用 ASIC（如 TPU/Eyeriss）的直接性能功耗对比；Plasticine 本身的数据全部源自 Synopsys VCS + DRAMSim2 仿真与综合估算而非实际流片实测，且计时排除了 Host-to-Device PCIe 数据搬运开销。最后，该一代架构采用静态配置比特流与标量 32-bit 单元，尚未支持运行时动态重配置（context switching）及现代 AI 所需的低精度（BF16/INT8）张量原语，这些均留待后续 Spatial 语言与商业 RDU 演进解决。
