## 解决了什么问题

本文针对用户可调度语言（User-Schedulable Languages, USLs，如 Halide、TVM、Exo v1）只能固守编译器内置的固定调度算子集合、无法由用户在编译器外部安全地“生长”出可复用调度抽象与跨算子优化库的问题，提出了新一代可扩展调度语言 **Exo 2**。核心 contribution 包括三点：第一，借用机器人学“感知-控制”隐喻，将调度语言解构为 **Action（等价变换原语）**、**Inspection（对象代码自省）** 与 **Reference（代码定位引用）** 三大支柱，使高层自动化算子（如自动向量化、区域推断、循环提升）能在编译器外部以用户库形式编写且仍受静态等价性校验保护；第二，提出融合三者的核心抽象 **Cursors**，基于原子 AST 编辑的路径前向追踪（forwarding）与分支时间模型（branching time model），首次在 USL 中同时支持多点、时间稳定且上下文相对的代码引用；第三，基于 Exo 2 外部调度库跨 80 余个高性能内核（BLAS L1/L2、AVX-512 GEMM、Gemmini 加速器与 Halide 图像管线）实现一个数量级的调度代码量压缩，性能追平甚至超越 MKL、OpenBLAS、BLIS 与手写 Halide 调度。

## 为什么会发现这样的问题

USL 的核心价值在于将“算子算法”与“性能调度”分离，并通过编译器保障等价性，让性能工程师免于手动维护正确性。然而从 Halide、TVM、MLIR Transform Dialect、ELEVATE 到初代 Exo 的演进暴露出两重根本矛盾：

其一，**“自动化与显式控制的边界”永远无法靠编译器作者一次性划定**。Halide 发布十余年后仍在反复调整哪些优化该内置自动化（如 prefetching 后来转为显式调度）、哪些该暴露控制；一旦面向 Gemmini 或新型张量加速器，旧编译器的固定调度原语立刻捉襟见肘，用户只能退回手写 C/汇编或硬改编译器源码。其二，**现有 USL 均无法“像通用语言写函数库那样写调度库”**。真实 HPC 库（如 BLAS、cuDNN）涉及算子 × 精度 × 转置/三角属性 × 硬件指令集的庞大笛卡尔积，缺乏内部自省能力使诸如“展开迭代次数小于 5 的所有循环”或“自动推断访问边界”根本无法在用户态表达；更致命的是代码引用机制的先天缺陷——Halide 采用全局唯一的名义引用（nominal reference，如 `(blur_x, y)`），在多核/多阶段库里极难写上下文无关的泛化逻辑；ELEVATE 的单点一次性相对引用则每次改写后即失效，无法同时追踪代码中的多个位置。受 Guy Steele 名篇《Growing a Language》及定理证明器 LCF/ML“信任内核公理 + 外部组合策略”思想启发，作者意识到必须把 USL 改造为“可生长的元编程语言”。

## 问题的具体定义

Exo 2 以类 Python 嵌入式元语言操纵带显式存储空间标注（`@DRAM`、`@AVX512`、`@GEMM_SCRATCH`）的命令式对象程序（Exo IR）。每个基本调度变换原语具有统一函数签名 `Op = Proc × Cursor × ... → Proc`（或提升为返回更新后光标的 `Opᶜ = Proc × Cursor × ... → Proc × Cursor`），任何违反功能等价性的调用都必须由编译器静态分析（含依赖检查与 SMT 求解器校验）拦截并抛出 `SchedulingError`，游标越界或失效则抛出 `InvalidCursorError`。

核心问题在于：给定一套规模可控（46 个）的细粒度、保等价性底层原语，如何让用户在完全不修改编译器源码的前提下，在用户态编写出可跨算法、跨精度、跨硬件复用的高层调度库（如 `vectorize`、`auto_stage_mem`、`optimize_level_1/2`、`gen_ukernel` 及 Halide `compute_at`），并保证这些库具备以下性质：① 安全等价性不因组合而丧失；② 可在编译期检查循环边界、内存空间与 FMA 指令存在性以驱动条件分支；③ 允许用户自由组合顺序、分支、条件与高阶策略，甚至在同一程序中混用多种引用范式。

## 采用了什么方法

Exo 2 的架构核心是围绕 **46 个可信原子原语（Action）**、**基于光标的 AST 反射（Inspection）** 与 **多时间稳定相对引用（Cursors）** 构建可扩展的元编程底座。

```diagram
  用户态调度库 (ExoBLAS / Halide-lib / ELEVATE-style traversals)
    │ 组合高阶算子 (seq / repeat / try_else / reframe) + 异常控制流
    ▼
  Exo 2 三大支柱:
    ├─ Action (46 个安全原语: divide_loop, lift_scope, fission, set_memory...)
    │     └─ 静态依赖 + SMT 等价性校验 (失败抛 SchedulingError)
    ├─ Inspection (AST 属性与表达式自省: loop.hi(), body(), 访存边界推导)
    └─ Cursors (时间坐标 Proc + 空间坐标 AST label-index path)
          └─ 原子编辑前向传播 (Insert/Delete/Replace/Move/Wrap → f = fₙ∘...∘f₁)
    │
    ▼ 生成经等价验证的 C / 硬件指令代码 (AVX2, AVX512, Gemmini)
```

**可组合 Action 与 LCF 风格安全组合**：与 Halide/TVM/Exo v1 将调度作为过程对象方法链调用不同，Exo 2 把调度全部统一为显式入参并返回新过程与光标的纯函数，且原语粒度极其细碎（46 个涵盖循环切分/重排/分裂/合并、存储绑定与替换）。配合精确区分 `SchedulingError` 与 `InvalidCursorError` 的 `try/except` 控制流以及 `seq`、`repeat`、`try_else`、`reduce` 等高阶组合子，用户可用简洁代码表达试探性优化——例如默认尝试 `perfect=True` 无尾分支切分，失败后回退到 `tail="guard"` 自动加保护分支，或像 Gemmini 配置指令外提那样循环“前移→分裂→消去冗余外层循环”直到触发依赖异常停止。

**用户态 Inspection（代码自省）**：Exo 2 通过光标暴露对象程序的 AST 结构、变量数据类型、内存层级注解与循环上界表达式。用户据此可在编译器外部实现复杂分析而无需内建进编译器，例如在 `vectorize` 中动态检测表达式是否匹配 FMA 硬件指令从而切换暂存（staging）形态；更在用户库中完整重写了传统 Halide 内置的区间边界推断（bounds inference）——遍历循环体内各仿射索引表达式，区分自由变量与约束变量并求区间并集，直接支撑用户态版 `H_compute_store_at`。

**Cursors 与分支时间前向传播**：这是全篇最具巧思的机制。在对比了 Halide 的**固定时间名义引用**与 ELEVATE 的**线性时间一次性引用**后，Exo 2 选择了**分支时间模型（branching time）**：每个过程版本形成不可变分支节点，Cursor 则由“所属过程版本（时间坐标）”与“从根节点向下的 `(label, index)` 路径（空间坐标，可指向语句、表达式、语句块及语句间隙 gap）”构成。每当一个原语将过程 `p` 改写为 `p'`，运行时把该原语分解为五种原子 AST 编辑（插入、删除、替换、移动、包裹）之一或序列，并合成对应的确定性路径前向映射函数 `f = fₙ ∘ ... ∘ f₁`。此后即便代码经历了数十次循环切分与裂解，旧光标仍能通过 `p'.forward(c)` 自动映射到新 AST 的对应位置（仅当目标子树被彻底销毁时变为无效光标）。借助 `nav`（先 `forward` 再相对移动）和 `savec`（执行后还原参照系）构造的 `reframe` 组合子，作者甚至仅用几十行用户代码就在 Exo 2 内部同时还原了 ELEVATE 遍历策略与 Halide 名义引用语义。

## 优点和缺点

**优点（定性对比与核心结果）**：在概念上，Exo 2 清晰地指出了现有调度语言（含 MLIR Transform Dialect 的一次性 SSA handle）难以工程化扩展的根源，并用 Cursors 一举统一了过去对立的多类引用模型。在工程实证上，作者用 241 行 BLAS 专用调度库、1,089 行通用标准调度库与 449 行自省库（合计不到 1,800 行 Python 调度代码），面向 AVX2 与 AVX512 自动生成了总计超过 **14,700 行** C 代码，覆盖 **80 余个内核变体**（24 个 BLAS L1、50 个 BLAS L2 及参数化微内核 `gen_ukernel` 的 SGEMM）：与初代 Exo 相比，Gemmini 和 AVX512 SGEMM 的调度代码量分别从 61/180 行降至 **29/97 行**（手写参考库分别需 313 与 >1,690 行），性能在 FireSim Gemmini 与 Intel Sapphire Rapids（Xeon 8488C）上与 Exo v1、Intel MKL、OpenBLAS、BLIS 及手写 Halide 调度（blur、unsharp masking）全面持平并在中小矩阵及部分 BLAS L1/L2 场景显著胜出（如中小向量上对比 OpenBLAS/BLIS 取得数倍优势，极大缓解了库调用和尾循环开销）。凭借其元语言学框架的普遍性、安全可组合的 LCF 范式及跨越多个硬件后端的扎实验证，本文属于清晰的 **Fundamental** 编译器工作。

**缺点与局限**：首先，**编译（调度）耗时高昂**：细粒度原语的层层组合与 SMT 等价性校验叠加上 Python 解释执行开销，导致复杂算子的调度生成时间较长——文中披露 AVX512 SGEMM 与 unsharp masking 分别需要 **30 秒** 与 **2 分钟** 才能完成调度，这在交互式调优或大模型算子库全量编译时亟需缓存与分析加速。其次，**原语集合与对象语言表达力仍有边界**：论文第 8 节坦承，程序等价公理本身不可判定，最底层控制上限仍受制于编译器内置的 46 个原语；而对象语言因暂不支持“值依赖控制流”，致使 BLAS Level 1 中的 `nrm2` 和 `iamax` 两个内核以及带状/压缩三角格式仍无法被支持。第三，**歧义子树上的光标前向转发缺乏形式化直觉保障**：当调度原语重写光标所在的被修改子树 `D → D'` 时，Exo 2 采取“尽可能保留合法光标的启发式规则”而非直接作废，作者坦言在调用多层调度库时可能出现违反直觉的转发结果（实践中往往靠打印光标调试）。最后，本文评测聚焦 CPU（AVX2/AVX512）与 Gemmini，尚未验证 GPU（如 CUDA/Tensor Core 多级线程/共享内存层次）上多光标协同调度的可扩展性。
