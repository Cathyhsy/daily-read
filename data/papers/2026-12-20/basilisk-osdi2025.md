## 判断：Fundamental

虽基于 Kondo（OSDI '24）扩展了约 2,000 LoC C#，但其核心洞察扭转了不可判定分布式协议形式化验证的范式：将此前依赖人类直觉反复试错的跨节点/节点内 **Protocol Invariants** 彻底消解为局部、天然可归纳（trivially inductive）的 **Provenance Invariants**，并提出 **Atomic Sharding** 静态自动提取，把开发者从痛苦的 “invariant-proof loop” 中解放出来。

## 背景与动机

- **安全性验证的经典僵局**：安全性性质 `φ`（如“两节点不同时持锁”）通常本身不是归纳的，必须补出更强的**归纳不变量 `I`**（`Init → I`、`I ∧ Next → I'`、`I → φ`）。
- **EPR 枷锁 vs 人工地狱**：Ivy、I4、DistAI、DuoAI 等自动推断工具把协议强塞进可判定片段 **EPR**（禁止 `∀∃` 量词交替与算术），现实协议极难表达；而放开到不可判定逻辑（Dafny/IronFleet）后，寻找 Multi-Paxos 归纳不变量据称耗费**数月**。
- **Kondo（OSDI '24）的遗留瓶颈**：能自动生成部分 `Monotonicity`/`Ownership`/`Send` 不变量，但对接收步需人工 witness、不支持纯本地计算步、禁止单步同时收发消息，且把核心难点的跨节点 Protocol Invariants 全留给人工（如 Paxos 仍需手写 **20 条**，据轶事耗约两周人天）。

## 问题定义

- **输入**：Dafny 编写的 IronFleet 风格异步协议状态机模型（允许单步同时 recv+send 或纯本地计算）、轻量单调/所有权标注（仅 4 个锁/分片协议用所有权），以及安全性规约 `φ(h)`。全部 16 个评测协议及其不变量**均不在 EPR 内**，面向 crash-fault-tolerant **safety**（不涵盖 liveness 与拜占庭故障）。
- **输出**：自动生成 history-preserving 异步协议 `Ph`（状态记录只增不可变的历史快照序列 `history: seq<Hosts>`）、纯 Regular Invariants 合取组成的归纳不变量 `I` 及其机械归纳性证明；开发者只需在 Step 4 写引理完成 `I ∧ φh` 的安全性推演。

## 核心方法与创新点

```diagram
  [1] User: Dafny Protocol       [2] Basilisk: Ph           [3] Basilisk: I + Proof
  (Host state, Init, steps  -->  History-preserving    -->  Static AST analysis on
   incl. recv+send,               GS(history, network)       v' = v.(Z := X) syntax
   Mono/Ownership annots)                                    + Atomic Sharding
                                                             + Monotonicity/Ownership
                                                             => Regular Invariant I
       +<-- (Rare) hint if I too weak --+                       (< 2s generation)
       |    (only 6 / 64 needed hints)  |                              |
                                        +--------> [4] User: Safety Proof (Ob1, Ob2)
                                                   (no invariant-proof loop)
```

> **实现澄清**：Basilisk **未使用** Z3/SMT CEGIS 合成循环，而是在 Dafny 4.2.0 前端新增约 2,000 LoC C#，通过**静态语法分析**更新表达式直接生成 `I` 与证明（**< 2 秒**），再交 Dafny 验证器检查。

1. **Provenance Invariants（天然可归纳）**：由于历史序列只追加、不可变，任何“当前状态或网络消息必源自历史上某一步 `T1 ∨ ... ∨ Tj`”的断言一旦成立永不被后续转移推翻。
   - **Network-Provenance**：每条在网消息 `m` 必源自某发包步。
   - **Host-Provenance**：覆盖收包步与**纯本地计算步**——若节点谓词 `q` 在初态恒假，则当前满足 `q` 必源自某个使 `q` 从假变真的历史步。
2. **用因果链消解跨节点/本地复杂不变量**：接收端 Host-Provenance（`β(r, m)`）拼接发送端 Network-Provenance（`α(s, m)`），再结合单调性即可无痛推出如 2PC 的跨节点一致性；本地计算步溯源可直接推导协调者 `Commit → |yesVotes| = numParticipants`。
3. **Atomic Shard Principle 与三阶段 Atomic Sharding 算法**：
   - 把节点内总是一起被修改的局部变量组定义为 **atomic shard** `σ`（保留跨变量联合来自同一条消息的关联）。
   - 三阶段：① 静态估计各步写集 footprint（允许过近似，严禁欠近似）；② 维恩图划分求**极大原子分片**；③ 为集合/映射类型额外生成独立非极大分片，避免多元素来源“折叠”。

## 与前人工作对比（定性）

| 工具 | 逻辑类别 | 人工不变量负担 | 关键差异 / 限制 |
| :--- | :--- | :--- | :--- |
| **Basilisk (OSDI '25)** | 不可判定 FOL (Dafny) | **0 条手动不变量**（偶需 prov hints + 手写 `I → φ`） | 免同步协议、支持 recv+send、生成 <2s；不证实现精化与 liveness |
| **Kondo (OSDI '24)** | 不可判定 FOL (Dafny) | 需手写全部跨节点/本地不变量（Paxos 20 条） | 禁单步 recv+send，须另写同步版协议 |
| **IronFleet / Verdi** | 不可判定逻辑 | 全手动构造并证明不变量（数月） | 支持连接到可执行实现（Basilisk 未覆盖） |
| **Ivy / I4 / DistAI / DuoAI** | 可判定片段 **EPR** | 自动或交互式推断 | 禁 `∀∃` 与算术，复杂协议极难改写进 EPR |

## 定量实验结果与消融

- **实验环境**：Apple M3 MacBook Pro，Dafny 4.2.0；**16 个协议全部成功验证、零超时**（仅与 Kondo 在 10 个协议上定量对比，因适配 Kondo 禁 recv+send 限制工作量大）。
- **核心数字（Table 1）**：
  - **手动不变量 `User invs`**：Basilisk 在全部 **16/16 协议上为 0**（Kondo 在 Paxos/Flexible Paxos 为 **20**、2PC 为 **4**、Simple LE 为 **3**）。
  - **手动 `Prov hints`**：64 条 Host-Provenance 中仅 **6 条（9.4%）** 需人工提示，且全部因同一原因——跨 epoch 重置集合变量（`Paxos-Dynamic`: 2、`Raft LE`: 2、`Multi-Paxos`: 2）。
  - **协议定义与证明行数**：全部 10 个对比协议定义更短（Paxos `418 vs 631`，少 33.8%）。复杂协议证明明显精简：Flexible Paxos Safety 引理少 **21%**（`441 vs 559`）、Total 少 **38%**（`483 vs 780`）；Paxos Total `486 vs 777`；2PC Total `139 vs 186`（简单协议如 Ring/Echo 上 Kondo 更短）。
  - **生成与验证耗时**：不变量生成均 **< 2 s**；Dafny 验证最慢为 Multi-Paxos **61.5 s**；Flexible Paxos 为 **22.8 s vs Kondo 49.4 s**（且未计入 Kondo 同步版验证耗时）。
  - 论文**未提供**原子分片各设计组件的独立消融表。

## 优缺点与 Taste 评判

- **为什么是 Best-Paper 级好品味**：没有去堆重型 ML/LLM 猜不变量或复杂 SMT 启发式，而是追问“为何不变量总难写”并换对视角——状态是由历史动作因果生成的。加一层不可变 history 后，问题从横截面猜谜瞬间化简为局部静态溯源，理论干净、工程仅 ~2k LoC C#，是极具美感的系统化繁为简。
- **短板与隐含假设**：
  - 复杂性**转移而非消失**：Multi-Paxos 的 Safety 证明仍需 **522 行**手写 Dafny 引理，缺 user study 量化真实省下多少人天。
  - **仅协议抽象模型 + CFT safety**：不含 liveness、拜占庭故障及可执行实现精化。
  - **语法与模式限制**：原型仅接受显式赋值 `v' = v.(Z := X)`、不支持同一步内不同条件更新、每步限收 1 发 1，且未在理论上刻画 Kondo Protocol Invariants 与 Basilisk Regular Invariants 的完备性边界。
  - **评测缺口**：未与 Kondo 在 Multi-Paxos/Raft/3PC 上正面对比，也缺 Atomic Sharding 各阶段的消融。

## 必备知识科普

- **Inductive Invariant**：安全性 `φ` 往往无法单步自保（反例可能是不可达状态），须构造更强的过近似 `I` 满足起始成立、单步封闭、蕴含 `φ`。
- **EPR 与不可判定 FOL**：EPR 是禁止函数符号、算术与 `∀∃` 循环依赖的可判定逻辑片段，求解器可自动判真假；现实分布式协议带自增任期号、求和与集合，普遍落在不可判定逻辑内。
- **Safety vs Liveness**：Safety 断言“坏事永不发生”（如不会双主），Liveness 断言“好事终将发生”（如最终达成共识，通常需额外公平性与部分同步假设）。
- **SMT Solver（如 Z3）**：Dafny 底层将验证条件编码为带算术/集合理论的逻辑公式交由求解器自动检证；不可判定片段下量化实例化可能超时，因此良好的不变量结构至关重要。
