## 判断：Incremental

偏工程系统集成/工作流封装，而非理论或体系结构突破。全文既未提出新的 CGRA 微架构或互连拓扑，也未改进空间数据流编译/调度/映射算法（`modulo scheduling`、`MRRG` 路由、`II` 优化全部交给 OpenCGRA 黑盒）；实质是将经典 `ε-greedy` 启发式、人工整理的 `Syntax/Mapping Fix Library` 与 in-context 代理筛选封装在 EDA 工具链外层做参数 DSE。**选入本期作为空间数据流 + Agent 方向的真实样本，训练辨别“真编译突破 vs 工作流封装”的 taste。**

## 背景与动机

- 粗粒度可重构阵列（**spatial-temporal CGRA**）兼顾 ASIC 能效与灵活性，但软硬件联合设计空间庞大强耦合（tile size、FU、互连、config memory、loop unroll/vectorize），依赖专家手调且单次编译映射 + 综合评估昂贵、**映射成功率低**。
- 直接套用单智能体 LLM 存在三大痛点：缺领域知识导致语法/映射失败频繁；单一 agent 处理长程任务易低效试错；过度依赖历史报告陷入局部最优。

## 问题定义

给定目标 kernel 与优化目标（功耗优先 / 性能优先 / 能效最优），自动联合搜索硬件参数（`tile size`、`FU types`、`config memory`、`interconnect` 如 Mesh/KingMesh）与软件参数（`unroll`、`vectorize`、映射策略），迭代优化 PPA 并降低验证失败与 EDA 开销。*注：论文未给出正式数学目标函数、约束公式或设计空间总基数。*

## 核心方法与创新点

```diagram
  [Stage 1: CGRA Co-designer]  (decaying eps-greedy: eps = 0.9 * 0.95^(i-1))
     Explore (P_A, S_highVar)  vs  Exploit (P_B, S_highPerf)
                                    |
                                    v
  [Stage 2: CGRA Fixer]  OpenCGRA validate -> Pass -> Stage 3
     Fail -> Error Parser + Syntax Fix Lib / Mapping Fix Lib (up to k rounds)
                                    |
                                    v
  [Stage 3: Multi-Judge Selection]
     L1 Coarse Judge (LLM pre-screen)
     L2 Fine Judge (conf_th=0.7, recalibrate every m=5 iters):
       - conf < 0.7 or recal : OpenCGRA + Synopsys DC pick truth + update context
       - conf >= 0.7         : LLM skips EDA call directly
                                    |
                                    v
  [Stage 4: Eval & Feedback]  OpenCGRA + Synopsys DC (ASAP7 7nm) -> history -> Stage 1
```

实际工具链为 **OpenCGRA**（RTL/映射/仿真）+ **Synopsys Design Compiler**（综合功耗面积）+ **ASAP7 7nm**（正文未使用 Yosys/Verilator/CGRA-Flow）。三大工程机制：衰减 ε-greedy 探索切换、规则化双错误修复库（Syntax/Mapping）、带周期 `m=5` recalibration 的无训练 in-context 置信度自适应代理裁判（正文称“updates internal judgment model”，但 Table I 标 `Training-Free`，实为 Prompt 记忆积累）。

## 与前人工作对比（定性）

| 方法 | 类别 | HW/SW 协同 | Multi-Agent | 实验对比状态 |
| :--- | :--- | :--- | :--- | :--- |
| **ASAP (ICS'22)** | 模拟退火 CGRA 综合 | ✓ | × | 已对比（自家工作） |
| **Single-Agent LLM** | 仿 AutoChip 单智能体 | ✓ | × | 已对比（Qwen-Plus） |
| **DSAGEN / CGRA-ME / TransMap / LeMoE** | 传统 DSE / RL / BO | 部分 | × | **均未实验对比** |
| **MAGE / VerilogCoder** | 多智能体 RTL 生成 | × | ✓ | **均未实验对比** |
| **MACO (arXiv'25)** | 多智能体 CGRA 参数 DSE | ✓ | ✓ | 主角 |

## 定量实验结果与消融

- **Benchmarks & 模型**：8 个小核（`fir/fft/latnrm/spmv/conv/relu/mvt/gemm`，但各子图静默省略 3–5 个核）；测试 `deepseek-r1-distill-qwen-14b`、`deepseek-r1-distill-llama-70b`、`qwen-plus`。
- **CGRA Fixer Pass@1（Table II, 50 suites）**：14B 模型 `56.1% → 98.9%`（**+42.7pp**）；70B `77.5% → 98.5%`（+21.0pp）；`qwen-plus` `87.3% → 100.0%`（+12.8pp）。均值 **+25.5%**。
- **相对 PPA（Fig 9, 20 iters, vs “best-performing baseline”，未指明哪一个）**：功耗优先模式功耗 **−25.9%**、面积 **−27.9%**、性能 **−7.1%**；性能优先模式性能 **+20.0%**、功耗 **+3.2%**、面积 **+9.3%**。**全文无任何绝对 mW / mm² / 频率 / II / 利用率数字。**
- **运行时间（Fig 10(a), 50 iters, 仅 5 核）**：ASAP 平均 **20.36 h** → MACO **3.99 h**（**5.1×**）。
- **消融**：`fft` 单核关探索（ε=0）性能降至 `0.28×`；自适应裁判将平均耗时降至 Tool-only 的 **0.60×**（但**未汇报**裁判预测准确率/排序相关性/最终 PPA 损失）；**缺失** `Single-Agent + ε-greedy + Fix Lib` 的解耦消融。

## 优缺点与 Taste 评判

- **可取之处**：`Error Parser + Fix Library` 对降低小模型调通 CGRA 工具链的摩擦确实有效（14B +42.7pp）；带周期重校准的代理筛选切中了 EDA 综合慢的痛点。
- **尖锐红旗（为何离顶会标准尚有距离）**：
  1. **消融混杂 / Wrapper 风险**：未给 Single-Agent 配上相同 Fix Library 和 ε-greedy，无法证明多智能体拆分本身贡献了收益。
  2. **强基线全面缺席**：**Bayesian Optimization、GA、RL、同预算 Random Search** 均未对照，只打自家 2022 年 SA（ASAP）。
  3. **迭代数错配与“神秘 3× 加速”**：PPA 用 20 iters，耗时用 50 iters；自适应裁判本身只带来 `0.60×`（1.67× 加速），但总耗时却比 ASAP 快 **5.1×**——多出来的 ~3× 来源未解释。
  4. **可扩展性存疑**：仅测 `3×3`/`4×4` 阵列和极小单循环核，50 轮仍需 **2.7–4.89 h**，离真实 LLM 算子与大阵列差距巨大。
  5. **可复现性弱**：摘要声称 open-source 但**正文无 GitHub 链接**；无 Prompt 原文、无 Token/API 费用、无随机种子与方差、Fig 11 布局布线无任何 post-P&R 签核指标。
  6. **对空间数据流编译研究的启发**：它属于 EDA 参数调优自动化；真正做空间数据流编译（agent-based）应切入 **IR 变换、映射启发式、MRRG 路由策略、片上数据流编排或可解释 cost model**，而非仅在外层包调参 prompt。

## 必备知识科普

- **CGRA / Spatial Dataflow**：把计算图空间展开到 2D PE 阵列上，数据经片上互连直传；spatial-temporal CGRA 另配小型 Config Memory 支持按周期切换配置以时分复用。
- **DFG / Modulo Scheduling / Initiation Interval (II)**：循环核编译为数据流图后做软件流水，相邻迭代以固定步长 **II** 重叠启动；II 越小吞吐越高，下界受资源（`ResMII`）和环路依赖（`RecMII`）约束。
- **MRRG（Modulo Routing Resource Graph）**：将硬件 PE/FU/寄存器/连线沿时间片 `0..II−1` 展开的有向图，编译映射本质是将 DFG 无冲突嵌入 MRRG。
- **HW/SW Co-design & PPA**：联合调整阵列硬件与循环变换以权衡 **Power / Performance / Area** 的 Pareto 前沿。
