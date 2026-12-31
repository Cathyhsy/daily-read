## 解决了什么问题

本文针对现有张量编译器无法自动融合带有跨循环归约依赖（loop-carried dependencies）的算子链——典型如包含两次矩阵乘与一次数值稳定 Softmax 归约的注意力机制——提出了新一代张量编译器 **Neptune**。其核心 contribution 在于三点：第一，提出“先破坏依赖再代数修复（break-and-repair）”的高级算子融合新范式，利用符号求解器自动推导满足分配律的代数修复函数，将这一范式具象为面向局部性（Rolling Update，自动等价生成 FlashAttention）与面向并行性（Split-K Update，自动等价生成 FlashDecoding）的两项通用调度原语；第二，设计了从循环标量 IR（loop-scalar IR）到分层块 IR（HTile IR）的自动张量化转换器，引入受 `einops` 启发的维度顺序对齐算法，把高层循环融合与底层 Triton 块级代码生成无缝打通；第三，在 NVIDIA 与 AMD 四款 GPU 上跨 10 类注意力变体及 Performer、L2 Norm、RMSNorm 动态量化算子取得超越 Triton、TVM、FlexAttention 与 Mirage 的显著性能。

## 为什么会发现这样的问题

在现代深度学习编译器中，循环融合（operator fusion）本是消除 `L × L` 巨型中间张量、减少全局显存往返的核心手段，但标准依赖分析遇到“先求行最大值再做指数求和”这类级联归约时便直接退缩——因为将后一归约循环盲目融进前者的归约轴（naive fusion），会让指数项过早读取尚未收敛的局部最大值，导致数值错误。正因编译器无能为力，业界才被迫退回手工编写 FlashAttention、FlashDecoding 或模板化的 FlexAttention。

审视既有 related works，各条技术路线均存在明显断层。以 Triton、Pallas、TileLang 为代表的 Tile 编译器擅长块内 TensorCore 映射与内存布局，但抽象层级过低，无法自动完成跨算子的高级循环融合，仍需用户手写 650 行级底层内核；以 Halide、TVM 为代表的调度编译器虽处于合适抽象层，却缺乏能够改变数学计算表达式以合法化融合的代数重写原语，且其搜索空间因混杂底层硬件细节而爆炸；至于图级超优化器（TASO、PET、Mirage），要么停留在单一抽象层级，要么像 Mirage 那样仅靠整数随机输入做概率性正确性检验（面对浮点注意力存在数值不稳定且在大形状上常搜不出合法核、耗时数小时）。将 FlashAttention/FlashDecoding 背后的人工数学技巧系统化为编译器内置、可证明等价且与块编译器协同的调度原语，正是解决这一痛点的根本路径。

## 问题的具体定义

Neptune 接收两项用户输入：其一是类似 TVM Tensor Expression 的高层数学算子定义（例如仅 38 行的通用注意力定义即可覆盖多数变体）；其二是简短的高层优化调度模板（例如仅 28 行）。目标优化模式为“依赖一个或多个前置归约循环 `L_r` 输出 `r` 的消费归约循环 `L_t`”，形式化刻画为 `X_t = X_t ⊕ g(r, c)`，其中 `⊕`（论文中记为 `f`）为满足结合律的归约算子，`c` 为非归约输入。

输出为针对目标 GPU（评测覆盖 NVIDIA A100 40GB、RTX 6000 Ada、RTX A5000 与 AMD MI300）的可执行内核，要求在实数语义下严格等价于原未融合程序，并在 `float16` 精度下维持与手工基线相当的数值误差（对照 FP64 未融合基准）。主要评测覆盖 10 类主流注意力算子（Global、Causal、GQA、ALiBi、SoftCap、Window 的 Prefill 与 Decode 模式，序列长度 128–32768，共 320 组配置）以及 L2 norm、带动态缩放量化的 RMSNorm 与 Performer。

## 采用了什么方法

Neptune 将“高层数学/循环变换”与“底层块代码生成”解耦为四段流水线：模板制导优化器先在循环标量 IR 上执行代数修复融合，随后由 Loop-to-Tile 转换器降维至 HTile IR 并交由 Triton 后端与 TVM MetaSchedule 自动调优器（每次迭代预测 1024 组调度并实测 16 组）生成最终内核。

```diagram
  [Tensor Expression] + [High-Level Schedule Template (28 lines)]
          |
          v
  [Template-Guided Optimizer (Loop-Scalar IR)]
     |-- 代数修复分析 (SymPy): 求解 h(t,r,r') = g(r', g_c^-1(r,t)) 并验证对 f 的分配律
     |-- Rolling Update  : 缓存 (r_prev, r_curr), 左侧乘修复项 -> 等价 FlashAttention (PF)
     |-- Split-K Update  : FuseAndPrivatize 拆局部/全局核, 全局核右侧修复 -> 等价 FlashDecoding (DC)
          |
          v
  [Loop-to-Tile Translator -> HTile IR]
     |-- 可分块循环检测 -> 访问切片划分 -> 维度对齐 (squeeze None / permute / NewAxis)
          |
          v
  [Triton Tile Optimizer] <---> [TVM MetaSchedule Autotuner (128 trials)] ---> GPU Kernel
```

**代数修复分析与两类融合原语**：针对消费归约 `X_t = X_t ⊕ g(r, c)`，Neptune 的 SymPy 符号引擎自动寻找满足两条公理的修复函数 `h(t, r, r')`：第一，替换性 `h(g(r, c), r, r') = g(r', c)`；第二，对归约符 `⊕` 的分配律 `h(x ⊕ y, r, r') = h(x, r, r') ⊕ h(y, r, r')`。当 `g` 关于 `c` 可逆时，可机械构造 `h(t, r, r') = g(r', g_c⁻¹(r, t))`（如 Softmax 中 `g(m, x) = exp(x - m)` 推导出 `h = t · exp(m_prev - m_curr)`）；对于非单射函数（如 `exp(r - relu²(c))`），则先做变量代换 `C = relu²(c)` 再求逆；同时支持多前置归约（如 Performer 中需同时追踪两个归约量 `r₁, r₂`）。在此基础上，**Rolling Update** 先内联中间映射循环并执行朴素融合，随后让前置归约同时保留上一轮与本轮状态 `(x_prev, x_curr)`，并在消费归约的累加器左侧套用 `h`（以少量额外乘加与寄存器换取全局访存消融，但保留了跨迭代数据依赖）；**Split-K Update** 则将归约私有化（`FuseAndPrivatize`），令所有局部归约切片无依赖地并行执行，仅在随后的全局汇总循环右侧通过 `h(X_{t,l}, r_l, r_g)` 统一修正局部偏差，极度契合 `s_q = 1` 的 Decoding 场景。两项定理均经数学归纳法严格证明在实数域等价。

**Loop-to-Tile 自动降维与维度对齐**：为摆脱手工调优线程块、Shared Memory Bank 冲突（swizzling）与 TensorCore 布局的负担，转换器先自底向上识别可分块内层循环 `L_i` 并将标量访问划分为切片；针对传统张量化常丢失转置与广播语义的缺陷，Neptune 提取访问下标相对循环变量序的符号串 `d`（缺失轴记为 `None`），依次执行三步规整：把 `None` 维度压缩为标量索引（squeeze）、按循环序重排并插入 `permute`、对缺失循环变量补入 `NewAxis` 广播轴，最终映射为带 `reduce`/`dot`/`permute` 的 HTile IR 并直接输出 Triton DSL。

## 优点和缺点

**优点（定性对比与核心结果）**：Neptune 首次让通用张量编译器仅凭几十行朴素算子与调度模板，在多种 GPU 上稳定生成超越甚至媲美顶尖手工库与 DSL 的融合内核。在跨 4 款 GPU × 10 算子 × 8 长度的 **320 组**编译器横向对比中，Neptune 在 **284 组**上击败所有编译基线（Triton 3.2 三种官方/社区实现、FlexAttention 2.6.0、TVM 0.18），全组几何平均加速比达 **1.35×**（A100 上平均 1.38×、最高 ALiBi DC 达 **2.65×**；AMD MI300 上平均 1.85×、ALiBi DC 最高达 **3.32×**），而 TVM 因依赖合法性检查直接拒绝融合，Tri-Dao Triton 则需 650 行手写代码且在 AMD 上覆盖残缺。在 A100 网格对比中，Neptune 比超优化器 Mirage 快 **2.21×**（几何平均）且不存在 Mirage 在 `128×128` 或 `2048×2048` 等形状上搜索失败的窘境。即便面对 cuDNN 9.11、Tri-Dao CUTLASS 与 FlashInfer 等手工库，Neptune 仍在 **101/256** 组配置中胜出（全库几何平均 **1.07×**，MI300 上达 **1.36×**），平均寄存器与共享内存用量反比最大基线分别低至 **0.68×** 与 **47%**；在 Qwen2.5 真实激活采样下，所有 Prefill 算子的 RMS 数值误差均小于或等于 Tri-Dao 与 FlexAttention。针对非注意力算子，Neptune 将 Performer 从 PyTorch 的 17 个内核融为 2 个（小序列最高近 3×），并在行长 `M > 8192` 的 L2 Norm 与 RMSNorm 上凭借单核融合突破 PyTorch 多核启动与访存墙（最高近 6×）。将启发式技巧提炼为可证明、可组合的代数修复编译原语，本文是毫无疑问的 **Fundamental** 工作。

**缺点与局限**：首先，本文尚未实现全自动调度——用户仍须提供高层调度模板（如指定分块位置与何处调用 `rolling_update`；全自动调度被作者推迟至后续工作 Nautilus）。其次，**并非所有注意力结构都能被当前分析捕获**：在 `Window (PF)` 算子上 Neptune 显著落后于手工库（A100 上仅 0.70×，MI300 上 0.46×），作者坦承是因基于 TVM 的循环分析未能识别出窗口掩码的循环切分条件；此外对如 Welford 在线方差这类“前后均值、当前方差与新样本之间存在耦合代数恒等式”的算法，当前符号求解器仍无力化简求解；HTile 转换器也不支持内层循环变量重复或非线性索引（如 `tensor[i1, i1]`）。第三，编译搜索代价偏高：每组配置执行 128 轮 MetaSchedule 实测需 **1.5 至 10 分钟**（其中 50%–90% 耗在 Triton 块级编译）。最后，虽然实证了浮点精度，但形式化定理仅在实数结合律下成立，且实验仅止步于 A100/MI300 而尚未覆盖 Hopper/Blackwell 架构（如 TMA 与 WGMMA 异步流水）。
