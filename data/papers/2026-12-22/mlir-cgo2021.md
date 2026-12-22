## 解决了什么问题

本文针对后摩尔时代语言前端与异构加速器编译栈反复重造领域专用中间表示（DSIR）造成的严重工程碎片化、高维护成本与优化割裂问题，提出了可扩展的多级编译器基础设施 MLIR（Multi-Level IR）。其核心贡献在于以标准化的 SSA 嵌套区域数据结构与声明式方言（Dialect）体系，将“定义新抽象层级”的工程门槛降至极低，同时开箱即用地提供多线程 Pass 管理、无隐含状态的文本往返序列化、源码级位置追踪与自动文档/校验生成等基础能力，使机器学习计算图、多面体循环树、高级语言（如 Fortran/Swift）与底层硬件指令能够共生于同一编译管线并完成细粒度渐进降级（progressive lowering）。

## 为什么会发现这样的问题

作者团队在主导 TensorFlow 与 Swift 等工业级编译器演进时观察到一个结构性困局：单一抽象层的通用 IR（如接近“带向量的 C”的 LLVM IR 或自带 GC 对象模型的 JVM）已无法适配高度异构的硬件与高层语言语义。为弥补这一落差，主流框架纷纷自建图引擎或中层 IR（如 TensorFlow GraphDef、XLA HLO、TFLite、TensorRT、ONNX、Swift SIL 与 Rust MIR）。然而，由于工程资源往往优先投入算子覆盖与局部性能，这些自研 IR 普遍缺失扎实的编译器工程底座，导致诊断信息晦涩、边角语义 bug 频发、优化后代码不可调试，且每接入一款新硬件加速器几乎都要重写一遍降级管线。

从 related works 来看，既有路线各自存在难以调和的断层。LLVM IR 强制单一规范化表示（例如过早将结构化循环打散为标准 CFG 与 φ 节点），导致高层语义与并行信息流失，必须靠脆弱的元数据或昂贵的语义提升（raising）去补救，且全局模块级 use-def 链阻碍了并行编译；Open64 WHIRL 或 Clang AST→LLVM IR→SelectionDAG 的多级管线则把抽象层级硬编码死，无法按领域自由插拔；传统多面体框架（如 ISL、Polly、Pluto、Stripe）把标量/向量 SSA 细节抽象在外，迫使线性代数调度与传统局部优化彻底隔离，且依赖高复杂度的 ILP 调度与多面体扫描（polyhedron scanning）重建循环；ONNX 等交换格式则试图靠固定算子集做“最大公约数”标准化，难以跟上新算子与新硬件表达需求。因此，在基础设施层统一抽象扩展能力属于高度真实的体系结构与编译工程刚需。

## 问题的具体定义

MLIR 不预设某种固定语言或特定硬件后端，而是面向多样化前端（TensorFlow 计算图、C++/Fortran/Swift 等语言、多面体数值内核、运行时驱动动态规则）提供一套可组装的 IR 核心模型与基础设施接口。在系统契约上，合法的 MLIR 模块必须满足严格的静态结构与类型约束：所有值均为显式强类型的非依赖类型（non-dependent types），不进行隐式类型转换；每条 SSA 值在作用域内满足词法嵌套与支配（dominance）约束，且跨异步/隔离边界（`IsolatedFromAbove`）禁止隐式捕获外层 SSA 值；符号表实体（如函数、全局变量）具备唯一字符串标识；每个基本块必须以终结符（terminator）操作收尾，并通过每条 Operation 与 Attribute 自带的检验器（verifier）校验语义合法性。

设计目标并非追求单一静态基准下的理论最优调度，而是同时满足四项系统级指标：跨领域抽象表达力（以最少的内置原语覆盖计算图、循环树、CFG 与硬件原语）、渐进降级中的混合共生能力（同一 IR 实例中允许高低层方言混编与按单条操作粒度改写）、多线程安全且可独立测试的工程可扩展性，以及在端到端变换过程中不丢失源码位置与变换溯源（location tracking）。

## 采用了什么方法

MLIR 的核心哲学是“极少内置、全面可定制”（little builtin, everything customizable），通过稀疏 SSA 数据流与可嵌套区域（Regions）的结合替代单一扁平化 IR。

```diagram
  [Frontend: TF Graph / Fortran / Affine / DSL]
                       |  (1:1 Importer Dialect, Zero Raising)
                       v
  +---------------------------------------------------------------+
  | MLIR Core: Op + Region + Block(Args) + Type + Attr + Location |
  |   - Coexisting Dialects:  tf.*  |  affine.*  |  std.* / llvm.*|
  |   - Single Source of Truth: TableGen ODS (Op/Verifier/Docs)   |
  |   - Declarative Rewrite Rules (DRR) + C++ Canonicalization    |
  |   - Multithreaded PassManager (scoped by IsolatedFromAbove)   |
  +---------------------------------------------------------------+
                       |  (Progressive Lowering & Optimization Interfaces)
                       v
  [Target Backends: XLA / LLVM IR / GPU / Specialized Accelerators]
```

**Operation、Region 与函数式 SSA**：MLIR 中最小语义单元是 Operation（Op），无论是加法指令、循环体还是整个函数与模块（`builtin` 方言中的 `func` 与 `module`）均统一表示为 Op。每条 Op 拥有带方言前缀的操作码（如 `affine.for`）、零到多个强类型 SSA 操作数与返回值、开放的编译期静态属性字典（Attributes，可承载仿射映射 `#map` 或整集等编译期常量）、源码位置信息（Locations）以及零到多个嵌套 Region。Region 内部包含由基本块组成的 CFG，并采用函数式 SSA（以带类型块参数取代传统 φ 节点），使循环、闭包与异步计算图得以直接保留结构化嵌套，不再被过早打平。

**Dialect 命名空间与渐进降级**：Dialect（方言）是对一组 Op、类型与属性的逻辑命名空间封装（如 `tf.`、`affine.`、`fir.`、`llvm.`），方言本身不引入额外语义规则，不同方言的 Op 与类型可以在同一代码块内自由混居。这一机制使编译器得以按极小步幅实施渐进降级，在同一阶段内混合执行优化、预备变换、降级与清理四类工作，并借助与外部表示 1:1 对应的方言（如 TensorFlow Graph Dialect 与 LLVM Dialect）将序列化导入导出器的代码量压到最低，把复杂的语义提升留在 MLIR 内部通过无损文本往返格式独立单测。

**声明式描述与可复用基础设施**：为避免手动编写海量样板代码，MLIR 在 LLVM TableGen 上构建了操作定义语法（ODS）与声明式重写规则（DRR）。ODS 以单一真源同时生成 C++ Op 类、类型约束检查器与 Markdown 文档；DRR 允许用 DAG 模式与收益权重声明重写规则，并在统一规范化通道（Canonicalization）中与 C++ 规则协同工作，取代 LLVM 中各自孤立的 `InstCombine`/`DAGCombine` 等脆弱 Pass。在算法复用层面，MLIR 通过 Op Trait（如无副作用 `NoSideEffect`、孤立边界 `IsolatedFromAbove`）、特权钩子（常量折叠、规范化模式）以及面向特定变换的优化接口（如 `DialectInlinerInterface`）实现通用 CSE、DCE 与跨方言内联，而无需像传统编译器那样让基础 Pass 硬编码识别所有算子。同时，PassManager 利用 `IsolatedFromAbove` 作用域隔离边界，天然支持在模块树上按区域并发执行 Pass，而不存在全局 use-def 链的锁竞争。

## 优点和缺点

**优点（定性对比与核心实证）**：MLIR 最深远的价值在于把“多抽象层次渐进降级”从个别编译器的局部技巧确立为可复用的软件工程范式，在工业界与学术界几乎成为新一代 AI 与异构编译栈的事实底座。论文展示的四类典型应用清晰印证了其通用性：TensorFlow 图方言用显式 `!tf.resource` 与 `!tf.control` 令牌替代了原本别扭的 switch/merge 控制流；`affine` 方言将仿射映射属性与结构化 `memref` 多维缓冲区结合，在不丢失标量/向量 SSA 细节、不依赖多面体扫描（polyhedron scanning）的前提下完成了多面体变换；Flang 的 `fir` 方言与共享 OpenMP/OpenACC/GPU 方言为 Fortran 提供了现代化的虚表去虚化与跨前端基础设施；而在生产级格回归（lattice regression）编译器的案例中，团队仅投入 3 个人月便用 MLIR 替换了原有的 C++ 模板元编程编译器，在服务数百万用户的模型上取得了最高 8× 的运行性能提升。结合其生态影响与架构抽象突破，本文毫无疑问属于 **Fundamental** 级别的里程碑工作。

**缺点与局限**：首先，本文（2020 年 arXiv 预印本）的定量实验极其单薄：除上述 8× 案例及社区采用度统计（如 26+ 个在研方言、14 家企业背书）外，全文没有给出编译耗时、内存占用对比，也未提供 TensorFlow/XLA、Flang 或仿射 GEMM 的端到端性能基准数据。其次，论文坦承 MLIR 是一种“无主见（unopinionated）”的开放基础设施，既带来了内部方言随意膨胀而彼此互操作困难的新碎片化风险，也没有提供关于如何设计优秀方言抽象、如何设计跨方言统一代价模型以及如何系统化协调复杂混合方言降级的现成准则。第三，在形式化与类型系统层面，可重写规则系统的终止性、合流性与复杂性验证、面向可扩展 IR 的翻译验证与模糊测试仍属开放问题；当前类型系统原生仅支持非依赖类型，且在文中阶段尚缺少 AST 建模、通用解析器生成以及面向 C++ 的中层 CIL 落地。
