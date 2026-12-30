## 解决了什么问题

本文针对超大规模空间数据流架构（Spatial Dataflow Architectures，具体聚焦集成逾 73 万个可用 PE、40 GB 片上 SRAM 及 20 PB/s 峰值带宽的 Cerebras Wafer-Scale Engine 2）极难编程的问题，提出了兼顾“高阶编程语言”与“领域编译器中间表示（IR）”双重角色的 **SpaDA**（Spatial Dataflow Abstraction）及其多级优化编译管线。其核心贡献包括：第一，设计了以 `place`（显式局部存储布局）、`dataflow`（相对偏移虚拟流管道）和 `compute`（基于 `async`/`await` 与 `foreach`/`map` 的异步数据驱动计算）为核心的三段式空间编程模型，在保留对数据局部性与算通重叠精准掌控的同时，屏蔽了电路交换虚通道（colors）、硬件任务 ID 状态机与向量描述符（DSDs）等底层细节；第二，构建了自动化的五阶段 SpaDA→CSL 优化编译器，创新性地引入**棋盘分解（checkerboard decomposition）无冲突路由分配**、**完成依赖图粗化与任务 ID 回收（Task Recycling）**、**层级化 DSD 自动向量化**与**异步复制消除（Copy Elimination）**，在多类大规模核函数上解决硬件资源耗尽（OOR）与 48 KB/PE 内存溢出（OOM）难题；第三，打通 `GT4Py → Stencil IR → SpaDA → CSL` 端到端天气预报模板编译链路并在 WSE-2 实机上实现最高超 260 TFLOP/s 吞吐（较 A100 高逾 400×，能效高 4.5×），同时代码行数较手写 CSL 调和平均缩减 14.09×。

## 为什么会发现这样的问题

传统 HPC 并行模型（MPI）和 FPGA/CGRA 循环调度模型（如 StencilFlow 或常规 HLS）普遍隐含了“包交换动态路由网”或“共享层次缓存”的假设，但以 Cerebras WSE 为代表的极端空间数据流处理器在微架构上完全违背了这些前提：

第一，WSE 片上 75 万余个 PE 各自仅拥有 **48 KB 私有本地 SRAM**（同时装代码与数据，无任何共享全局内存），且 PE 间通过**电路交换片上网络（circuit-switched NoC）**以微包（wavelets）通信，每个路由器仅提供极其有限的 **24 个并发物理路由通道（colors）**，多条数据流撞上同一 color 会直接引发非确定性错误；第二，异步执行依赖仅 **28 个硬件任务 ID/PE**，且更致命的是**数据任务（data tasks）绑定在 color 上，使用一个 task ID 会同时占用并阻塞对应的 color ID**，使两类紧缺资源相互挤压；第三，高算力高度依赖手写 Zig 风格底层语言 CSL 中的 Data Structure Descriptors（DSDs）向量指令及繁琐的 `@activate`/`@unblock` 状态机。现实中，哪怕一个 25 点模板在 CSL 里就要写 887 行，2D 拉普拉斯要近 2,500 行，复杂归约核函数一旦不小心就会耗尽 color 或 task ID 直接编译失败。既有的 WSE 编程尝试（如 WFA 或单一模板 MLIR 流水线）都局限于规则笛卡尔网格模板，无法表达树形/两阶段集合通信或 1.5D GEMV 等通用并行模式。因此，建立一层横跨通用并行模式与空间电路交换约束的抽象边界，是释放晶圆级算力的真正卡脖子问题。

## 问题的具体定义

工作以 Cerebras WSE-2（757×996 网格，扣除系统 memcpy 保留区后 750×994 ≈ 745,500 个可用 PE，850 MHz 晶圆阵列，CSL SDK v1.4.0）为目标平台，需要同时支持前端领域 DSL 下降（生产级气象模板 DSL GT4Py）与专家手写高性能核函数（含 1D 广播、Chain/Tree/Two-Phase 2D 归约集合通信、2D Laplacian / 垂直列依赖 / 气象动力核 UVBKE 3D 模板，以及 1.5D A-stationary 稠密矩阵向量乘 GEMV）。

硬件硬约束包括：单 PE 代码与数据总量严格 ≤ 48 KB、可用无冲突通道 ≤ 24 colors、并发任务 ≤ 28 task IDs，且每个 CSL 本地任务至多拥有 2 个直接前驱（`@activate` 与 `@unblock`）。评价维度涵盖代码生产力（相对手写 CSL 与 GT4Py 的行数压缩比）、集合通信相对 HPDC '24 近最优手写 CSL 的性能比、实机吞吐（TFLOP/s）、Roofline 瓶颈分析、能效（GFLOP/s/W）以及关键编译优化 pass 的资源消融表现。

## 采用了什么方法

SpaDA 的语言精髓是将空间算法切分为跨越时间阶段（`phase`，允许跨 PE 异步推进且隐式在块尾 `awaitall`）与元编程循环（编译期展开生成各阶段/树层级）的三大正交声明块：`place` 在步进矩形子网格上分配私有数组；`dataflow` 用相对坐标 `relative_stream(dx, dy)` 声明方向无关的发送/接收逻辑流（同一流上发送端写 `(dx, dy)`，接收端自动对称匹配 `(−dx, −dy)`，彻底规避手动对齐路由表）；`compute` 块内通过 `completion` 句柄、`await`、`foreach ... in receive(s)` 与 `map` 表达算通异步重叠。

```diagram
  [ GT4Py DSL ] ──> [ Stencil IR ] ──> [ SpaDA Source (place / dataflow / compute) ]
                                                    |
     1. Canonicalization (Equivalence classes, unify phases, decompose field ops)
     2. Checkerboard Routing (Parity split: even->even, odd->odd => conflict-free colors)
     3. Task Graph Opt (Completion DAG -> Post/Wait -> Virtual nodes -> Task Fusion & Recycling)
     4. Auto-Vectorization (Pattern-match map/foreach -> DSD @fmac/@mov -> @map/for fallback)
     5. Memory Opt (I/O extern mapping + Single-prod/cons Copy Elimination in 48 KB/PE SRAM)
                                                    |
                                                    v
                                         [ Executable Cerebras CSL ]
```

**无冲突棋盘路由分配（Checkerboard Decomposition）**：面对电路交换网的 color 冲突与配额上限，编译器识别产生非零偏移通信的活跃维度，按 PE 坐标奇偶性将计算块一分为二，把逻辑流拆成 `s_even` 与 `s_odd`。其核心不变量是：偶数坐标 PE 发出的单跳消息（`‖dx‖ + ‖dy‖ ≤ 1`）只经过偶数坐标中继、奇数 PE 消息只经过奇数 PE，因此在构造上杜绝了相邻流争抢同一物理通道的可能，随后全局颜色分配器统一把逻辑通道映射到受限的 24 个物理 CSL color 上。

**面向受限硬件的任务图粗化与 ID 回收**：为了把自由编写的 `async`/`await` 塞进 WSE 严苛的任务限制，编译器先抽取完成依赖 DAG，展开成显式 `post`/`wait` 图，自动插入虚拟节点以满足“每个本地任务至多 2 个前驱”的硬件约束。随后两项关键 pass 登场：**Task Fusion** 将可顺序合并的语句粗化为单个 CSL 任务；**Task Recycling** 构建任务并发冲突图（保证同一硬件任务 ID 下不会有任意两个逻辑任务或其前驱并发执行），再通过负载均衡图着色把大量逻辑任务折叠复用至极少数硬件 task ID（由编译器生成状态机调度器分发）。

**自动 DSD 向量化与复制消除**：编译器对纯度满足单输出且无复杂控制流的 `map`/`foreach` 循环做模式匹配，直接降为硬件加速的 `@fmac*`/`@mov*` DSD 指令；不匹配时则分层降级为 CSL `@map` 回调、微包触发数据任务或普通 `for` 循环。最后，针对 48 KB 极度拮据的局部内存，Copy Elimination 识别“单生产者-单消费者”的临时中转场以及仅读/仅写的外部 I/O 映射缓冲区，直接用源操作数替换中转变量并裁剪无用数组，腾出宝贵的片上空间。

## 优点和缺点

**优点与关键实验结论**：在生产力上，SpaDA 仅以手写 CSL 约 **1/4.68 到 1/13.13** 的代码量（全部基准调和平均缩减 **14.09×**）即表达出复杂空间集合与线性代数核函数（Two-Phase GEMV 仅 122 行便生成逾 47 万行 CSL/布局代码）；经由 GT4Py 前端下降 2D 拉普拉斯更是将 4 行物理方程编译为 2,464 行高效 CSL（616× 扩展）。在性能上，对比 HPDC '24 报道的近最优手写 WSE-2 归约核函数（512×512 ≈ 262K PEs），SpaDA 生成代码的调和平均运行时仅慢 **1.04×**（近乎零抽象税）；在 746×990（约 73 万 PE）上运行气象核心算子 UVBKE 达到 **> 260 TFLOP/s**，相对同为 7nm 工艺的 NVIDIA A100（GT4Py 基线 0.59 TFLOP/s）实现超 **400×** 加速，功耗效率达 **12.02 GFLOP/s/W**（是 A100 2.65 GF/W 的 **4.5×**）；1.5D 两阶段 GEMV 较 A100 cuBLAS 提速最高 **82.9×**，且比官方 Cerebras SDK 自带 1D GEMV（2048×2048 以上即 OOM）快 **5.46×**。消融实验证明，缺少 Task Recycling 时 Tree 2D Reduce 直接因耗尽 task/color 报 OOR 编译失败，缺少 Copy Elimination 时 16 KB Two-Phase Reduce 直接 OOM——两项优化合计压缩任务 ID 达 2×、内存占用达 50%。本文在空间数据流抽象与编译后端之间划定了清晰优雅的接口边界，属于面向前沿空间计算的重要 **Fundamental** 贡献。

**缺点与局限**：首先，自动棋盘路由目前仅覆盖单跳邻域通信（`‖dx‖ + ‖dy‖ ≤ 1`），一旦涉及多跳或对角线路由仍依赖程序员手动指定通道；在 1D 广播测试中 SpaDA 也出现了相对 HPDC '24 手写核函数 30%–100% 的额外开销（作者推测与 SDK 1.4 vs 1.0 差异有关，但未能完全剥离）。其次，Roofline 分析显示虽然模板计算逼近 WSE-2 的 3.3 PB/s 片上互连进出带宽上限，但 GEMV 内部因使用朴素点积实现而明显落后于计算屋顶线，垂直模板在压力层 `K > 16`（超过 CSL 编译器自动循环展开阈值）后也因单 PE 内串行依赖导致吞吐骤降。最后，论文声称语言设计“架构无关”，但实际编译器后端与实验全部紧耦合 Cerebras WSE-2 专有模型（单台整机功耗 16.5–23 kW），尚未在多节点 CGRA、Tenstorrent 或 FPGA 等其他空间数据流硬件上验证可移植性。
