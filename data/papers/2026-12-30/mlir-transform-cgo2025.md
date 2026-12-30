## 解决了什么问题

本文面向通用多级编译器基础设施（以 MLIR 为载体），提出了 **Transform dialect**——一种直接以编译器 IR 形式表达、组合和控制程序优化与下降（lowering）流水线的细粒度调度语言。其核心贡献包含三方面：第一，将原本隐藏在黑盒 C++ pass 内部、只能靠全局命令行参数或脆弱字符串属性触发的细粒度变换原语（如循环分块、分裂、展开、向微内核库替换以及方言转换），以 SSA 句柄（handles）与参数（parameters）的形式暴露给外部 Transform 脚本，无需修改或重新编译编译器即可精确编排局部优化；第二，设计了适应**可变载荷 IR（mutable payload IR）**的句柄失效追踪机制、可静默失败与回退（`alternatives`）的控制流，并结合声明式 IR 定义语言 IRDL 建立起操作与类型约束级别的静态/动态前后置条件校验，在编译变换前即可拦截隐藏的阶段排序（phase ordering）错误；第三，通过五项工业级与学术级案例研究，验证了该机制在大型模型全流程下降（≤ 2.6% 开销）、流水线静态纠错、快速二分定位反效果优化模式（单轮由 10 分钟降至 4 秒）、超越 OpenMP 的细粒度代码生成（20× 加速）及对接贝叶斯自动调优器（BaCO，1.68× 加速）上的实效。

## 为什么会发现这样的问题

在专用计算与异构加速器爆发的背景下，性能工程师面临一个两难困境。一方面，传统通用编译器（LLVM/MLIR）虽然在 C++ 代码库里已经实现了大量高质量优化函数（tiling、interchange、vectorize、unroll），但对外只打包成作用于全模块的粗粒度 pass；工程实践中为了传递局部启发式信息或防止重复应用，Linalg 等生态被迫往 payload IR 上挂接各种脆弱的文本元数据（attributes），一旦某个中间 pass 丢掉属性或发生贪心模式重写冲突，优化意图就会静默失效。另一方面，以 Halide、TVM、TACO 为代表的领域调度语言虽然完美践行了“算法与调度分离”，但它们各自维护封闭软件栈且调度表达式与特定程序的变量作用域强绑定，难以复用到通用编译器生态中；而 ELEVATE、Exo 等形式化调度方案要么假定计算程序完全无副作用（纯函数式），要么锁定在一套固定核心语言上，无法在多方言共存、底层采用可变数据结构提升编译速度的 MLIR 中自由跨抽象层级穿梭。因此，能否在不抛弃通用编译器可扩展性与可变 IR 效率的前提下，让调度与流水线本身成为一等公民，是一个牵动整个 MLIR/AI 编译栈基础设施的关键问题。

## 问题的具体定义

Transform dialect 的输入由两部分构成：描述待优化计算的**载荷程序（payload IR）**，以及描述优化与下降序列的 **Transform 脚本（Transform IR）**。系统需要满足四项核心约束：其一，不破坏底层 MLIR 为编译性能而采用的原地可变 IR 内存模型，必须在载荷操作被重写或删除时严防悬空句柄访问；其二，允许 Transform 脚本以与具体计算程序解耦的方式编写（通过 `named_sequence` 宏与动态 `match` 匹配），支持跨程序复用与作为常规编译器 IR 被自身折叠、内联和自省（introspection）；其三，为“方言大杂烩（soup of dialects）”的渐进式下降提供机器可查的接口契约，静态暴露隐藏的阶段排序冲突；其四，保持极低的解释执行开销，以便直接服务完整神经网络（如 BERT、GPT-2、Whisper）和数百次迭代的自动调优循环。评价指标涵盖相对原生 pass manager 的编译时间开销、工程排错与搜索迭代周期、生成代码运行延迟以及调优收敛速度。

## 采用了什么方法

核心架构是**双层 IR 协同解释执行**：Transform 脚本本身也是合法的 MLIR IR，由内置解释器自顶向下按控制流顺序解释执行，并实时维护“SSA 句柄 ↔ 载荷 IR 操作列表”的映射表，将每个变换操作派发至通过 MLIR Interface 注册的 C++ 变换实现。

```diagram
  [ Payload IR (Mutable) ] <── Handle/Op Map ── [ Transform IR (SSA Script) ]
   (scf, memref, linalg...)       |                 ├─ match.op / param.constant
         ^                        |                 ├─ loop.split / tile / alternatives
         |                        v                 └─ named_sequence (inline/fold/introspect)
         └── C++ Transforms <── [ Interpreter ] <── [ IRDL Pre/Post-Condition Checker ]
             (MLIR Interfaces)   (Handle Invalidation    (Static phase-order check +
                                  + Rewrite Listener)     Dynamic verifier synthesis)
```

**可变 IR 下的句柄失效与容错控制**：在纯函数世界里每次重写产生新树，而 MLIR 为追求编译速度会原地擦除或替换载荷操作。作者为此引入类似 C++ 迭代器失效的 **Handle Invalidation** 语义：凡是可能销毁输入操作的变换，必须声明消耗（free）输入句柄并返回指向新产物的 SSA 句柄；不仅如此，通过将“生成句柄”建模为内存分配副作用、将“失效句柄”建模为释放副作用，并刻画嵌套载荷操作间的（部分）别名关系，MLIR 现成的通用数据流分析即可**静态捕获**诸如“对同一个循环连续做两次完全展开”的 use-after-free 脚本错误。同时，针对需要跑贪心模式匹配器的混合 pass，句柄可向重写驱动器订阅 `replaced`/`erased` 事件自动重绑定。面对“试探性优化”（例如尝试把小矩阵乘替换为 `libxsmm` 微内核库调用，但分块尺寸可能不在库支持范围内），系统区分了**可静默错误（silenceable error）**与致命错误：前者会安全中止当前区域并交由 `transform.alternatives` 回退到备选分支（如退回向量化或保持原样）。

**基于 IRDL 的前后置契约与脚本自优化**：为了终结传统 pass 流水线全靠文档口头约定顺序的混乱，作者将声明式方言定义语言 **IRDL** 引入 Transform 操作类型系统。每个下降变换都可以声明其消耗与新引入的方言或操作集（例如 `expand-strided-metadata` 会消解 `memref.*`，但会引入带零动态偏移/步长约束的伪操作 `memref.subview.constr` 以及未料到的 `affine.apply`）。静态校验器顺着 Transform 脚本追踪各句柄集合上允许出现的操作集，即可在编译用户代码前直接报错指出缺了 `lower-affine`；同一份 IRDL 定义还可自动生成运行时动态校验器，反过来检验 C++ 变换实现是否忠实于契约。此外，因为 Transform 脚本就是普通 IR，编译器能先对脚本本身跑内联、死代码/无用操作消除（如 `unroll(1)` 或 `tile(0)` 直接在脚本期化简掉，省去对庞大载荷 IR 的分析）以及流水线自省（Enzyme 自动微分借此查看自身在 `StableHLO → MHLO → Linalg → Arith` 中的位置，自动选择生成对应方言的加法算子）。

## 优点和缺点

**优点与关键实验结论**：五组评估全面压实了该设计的工程与学术价值。第一，在 TOSA→Linalg 的完整模型编译流水线（SqueezeNet 至 4,134 个算子的 MobileBERT、GPT-2、Whisper、BERT-base）上，用 Transform 解释器替代 `mlir-opt` 原生 pass manager 的额外编译耗时仅为 **≤ 2.6%**（例如 BERT-base 从 1,315.3 ms 到 1,348.6 ms）。第二，静态前后置条件检查精准抓住了给 `memref.subview` 传入动态 `%offset` 后导致隐式生成 `affine.apply` 并最终引发 `builtin.unrealized_conversion_cast` 报错的经典阶段排序陷阱。第三，在 Enzyme AD 优化 LLM 的真实排错中，此前 100 多个 StableHLO 窥孔模式叠加导致相对 JAX/XLA 倒退 9%，每次改 C++ 二分排查都要重编链接并打出一个 5.4 GiB 的封闭包耗时高达 10 分钟（仅链接 31s + 压缩打包 164s）；改用 Transform 控制单条模式开关后，单轮验证骤降至 **4 秒内**，迅速锁定元凶是“把 reshape/transpose 折叠进全局归约”破坏了后端 XLA 的算子融合启发式。第四，在 ResNet-50 矩阵乘调优上，Transform 既以 0.49 s 打平 OpenMP `#pragma omp tile`（0.48 s）并支持 OpenMP 无法表达的尾块 peel+unroll 组合，又借助 `alternatives` 无缝切换至 `libxsmm` 微内核将耗时打到 **0.017 s（超 20 倍加速）**；接上贝叶斯调优器 BaCO 后在 200 次评估内进一步拿下 1.68× 加速。该工作已成为 MLIR 官方上游代码生成与调度基础设施的核心支柱，属于影响深远的 **Fundamental** 工作。

**缺点与局限**：首先，与 Exo（依托 SMT 求解器验证命令式改写等价性）和 ELEVATE（依托形式化重写规则保证语义等价）不同，Transform dialect 仅检查“结构与类型契约（IRDL）”以及句柄生命周期，无法证明底层 C++ 变换函数本身在语义上不引入错误编译（miscompilation）；同时既有大量 MLIR C++ pass 仍需人工补全前后置条件注解才能享受静态流水线检查。其次，文中对大型模型仅测量了 TOSA→Linalg 这一较轻量前端管线下的 ≤ 2.6% 解释开销，而对于高频循环级微变换脚本，作者也提到尚未落地将其 JIT 编译为 LLVM IR 机器码的路径。最后，句柄匹配（如 `{second} "scf.for"`）在面对极其复杂的异构嵌套 IR 时仍偏依赖结构序号与接口约定，缺乏类似源代码级显式命名循环变量的直观稳定性。
