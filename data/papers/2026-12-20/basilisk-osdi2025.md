## 解决了什么问题

本文针对不可判定逻辑下异步分布式协议的形式化安全性（safety）验证高度依赖人工构造归纳不变量的问题，提出了自动化不变量生成与证明工具 Basilisk。其核心 contribution 在于：第一，提出以历史溯源为核心的 **Provenance Invariants**（包含 Network-Provenance 与泛化至本地计算步的 Host-Provenance），将以往必须由人类创造的跨节点与节点内 Protocol Invariants 彻底消解为局部、天然可归纳的 Regular Invariants；第二，提出静态语法分析算法 **Atomic Sharding**，无需重型 SMT 搜索循环即可自动推导 Host-Provenance 不变量；第三，在 Dafny 上实现原型，在包括 Multi-Paxos 在内的 16 个不可判定分布式协议上实现了零条手动不变量验证，并显著减少了复杂协议的证明工作量与验证耗时。

## 为什么会发现这样的问题

要形式化验证分布式协议的安全性性质 `φ`，往往需要构造一个比 `φ` 更强的归纳不变量 `I`，使其同时满足初态成立、单步转移封闭且蕴含 `φ`。然而从 related works 看，已有方法处于表达力与自动化的两难境地。

一类自动推理工具（Ivy、I4、DistAI、DuoAI 等）要求协议必须编码在可判定逻辑片段 **EPR** 内，禁止算术运算与 `∀∃` 量词交替；但现实协议普遍包含自增任期号、求和与集合，强行改写进 EPR 极难甚至不可行。另一类工具（IronFleet、Verdi、Aneris 等）放开了逻辑限制，代价是开发者必须陷入痛苦的迭代式 “invariant-proof loop”，例如 IronFleet 中寻找并证明 Multi-Paxos 的归纳不变量据称耗时数月。与本文最接近的前人工作 Kondo（OSDI '24）虽能自动生成部分单调性、所有权与发送消息不变量，但仍要求将单步收发强拆为两步并额外编写同步版协议，对接收步需要人工 witness、不支持纯本地计算步，最核心的跨节点 Protocol Invariants 仍须全部手写（如 Paxos 需手写 20 条）。因此，在不牺牲逻辑表达力的前提下消解手动不变量构造，是形式化系统验证中极具价值的真问题。

## 问题的具体定义

输入为 Dafny 编写的 IronFleet 风格异步协议状态机模型（包含各节点类型状态定义、`Init` 谓词、允许单步同时收发消息或纯本地计算的状态转移关系、少量 `Monotonic*` 类型及仅锁/分片协议使用的所有权标注）以及待证安全性规约 `φ(h)`。网络假设为异步不可靠消息传递（单调增长的 `network: set<Message>`），故障模型为 crash-fault-tolerant（CFT），仅验证 safety（不含 liveness 与拜占庭故障）。所评测全部 16 个协议及其归纳不变量均处于**不可判定一阶逻辑**（超出 EPR）。

输出包括：自动生成的 history-preserving 异步协议 `Ph`、完全由 Regular Invariants 合取组成的归纳不变量 `I` 及其机械归纳性证明；开发者仅需在最后阶段编写 Dafny 引理完成 `I ∧ φh` 的安全性推演（proof obligations `Ob1` 与 `Ob2`），无需再参与归纳不变量猜测循环。

## 采用了什么方法

Basilisk 基于 Dafny 4.2.0 与 Kondo 扩展约 2,000 行 C# 代码，其核心洞察是**转换视角**：不再直接横截面式地猜测当前各节点状态间的全局关系，而是给全局状态附加上一个只追加、不可变的历史快照序列 `history: seq<Hosts>`，转而刻画“当前状态或网络消息究竟由哪一步历史动作产生”。

```diagram
[1] 协议模型 (Dafny, 允许单步 recv+send, 轻量单调/所有权标注)
        |
        v
[2] 自动构造 history-preserving 协议 Ph: GS(history: seq<Hosts>, network)
        |
        v
[3] 静态 AST 分析 + Atomic Sharding (< 2s, 无 SMT/Z3 合成循环)
    ├─ Monotonicity / Ownership (沿用 Kondo)
    ├─ Network-Provenance (追溯在网消息至发包步)
    └─ Host-Provenance    (追溯节点状态变化至收包/本地计算步)
        ==> 自动产出完整不变量 I 与归纳性证明
        |
        v
[4] 开发者手写引理证明 Ob1 / Ob2 (仅需推导 I ∧ φh 归纳，极少数情况补 provenance witness)
```

**Provenance Invariants 与因果链消解**：由于 `history` 不可变，任何“某状态或消息必源自历史上某一步析取 `T1 ∨ ... ∨ Tj`”的断言一旦成立便不会被后续转移推翻，因此每一条 Provenance Invariant 都是**天然可归纳（trivially inductive）**的。具体而言，Network-Provenance 将每条在网消息追溯到发送方可能发出它的步；Host-Provenance 将节点满足某初态不成立的谓词 `q` 追溯到使 `q` 从假变真的那一步（统一覆盖收包与纯本地计算）。验证跨节点性质时，只需将接收端 Host-Provenance 与发送端 Network-Provenance 沿消息拼接成因果链，再结合单调性即可无痛推出全局约束（如 2PC 的一致性或协调者 `Commit` 蕴含全部 `yesVotes`），无需人工构造跨节点 Protocol Invariants。

**三阶段 Atomic Sharding 算法**：为避免人工指定 `q`，Basilisk 基于“原子分片”原理——若某组局部变量 `σ` 在任何一步中要么同时修改要么都不修改，则其当前联合取值必由关联步集某步原子生成，从而完整保留跨变量来自同一消息的关联。算法分三步静态完成：第一阶段保守估计每步的写集 footprint（基于 `v' = v.(Z := X)` 显式赋值语法，允许过近似、严禁欠近似）；第二阶段通过维恩图式集合划分计算极大原子分片；第三阶段为集合/映射等容易“折叠”多来源的变量额外生成独立非极大分片，以便单独追溯每个元素来源。

需要特别说明，Basilisk 并未使用自定义 SMT/Z3 CEGIS 搜索循环，整个不变量与证明生成过程均由静态语法分析在 2 秒内完成，最后交由 Dafny 验证器检查。

## 优点和缺点

**优点（定性对比与核心结果）**：相比受限在 EPR 的自动推断工具（Ivy/I4/DistAI/DuoAI），Basilisk 完整保留了不可判定逻辑的表达力；相比 IronFleet/Verdi 的纯手工证明及 Kondo 的部分自动化，Basilisk 在全部 16 个不可判定协议（含 Paxos、Flexible Paxos、Raft LE、3PC、Multi-Paxos）上实现了 **0 条手动不变量**与零超时验证（Multi-Paxos 总验证时间 61.5 s）。在与其定量对比的 10 个协议上，由于无需拆解 recv+send 亦无需维护同步协议，协议定义显著更短（如 Paxos 代码量减少约三分之一），复杂协议如 Flexible Paxos 的 Safety 与总证明行数及验证时间均大幅低于 Kondo。总体而言，Basilisk 用极轻量的工程改动消解了一个长期被视作核心难点的步骤，属于具备鲜明范式突破特征的 **Fundamental** 级 Best Paper。

**缺点与局限**：第一，证明复杂度系**转移而非完全消除**：虽然手动不变量归零，但 Multi-Paxos 的 Step 4 安全性引理仍需 522 行手写 Dafny 代码，且论文缺乏 user study 定量衡量真实节省的开发人天。第二，64 条 Host-Provenance 中仍有 6 条（集中在 `Paxos-Dynamic`、`Raft LE`、`Multi-Paxos`）因跨 epoch 清空重置集合变量而需要人工补充 `provenance witness`。第三，研究边界限于抽象协议模型的 CFT safety，未涉及 liveness、拜占庭故障及向可执行实现的精化验证。第四，原型对协议语法有较强约束（仅接受显式更新表达式、禁止同一步内不同条件更新、每步限收 1 发 1），且论文既未在理论上刻画其完备性边界，也缺失 Atomic Sharding 各阶段的独立消融及与 Kondo 在 Multi-Paxos 等 6 个新增协议上的正面数据。
