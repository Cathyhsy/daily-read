## 解决了什么问题

本文针对现代操作系统内核内存管理（MM）在多核高并发下的扩展性瓶颈以及细粒度锁带来的并发安全漏洞问题，在自研生产级 Rust 内核 Asterinas 中提出并实现了一套全新架构的内存管理系统 CortenMM。自 1986 年 SunOS 以来，包括 Linux、FreeBSD 和 Windows 在内的主流 OS 均采用“软件层虚拟内存区域（VMA 平衡树）+ 硬件层多级页表”的双层抽象；然而同步两套结构迥异的复杂数据结构不仅锁竞争严重，还频繁诱发并发 CVE（仅 Linux 2023 年引入 Per-VMA 锁后两年内即爆出 10 个相关 CVE）。CortenMM 果断废弃软件层 VMA 抽象，围绕硬件多级基数树页表构建单层事务性操作接口与可扩展细粒度锁协议，并用 Verus 对核心并发与功能逻辑完成机检形式化验证。在 384 核服务器上，CortenMM 在真实应用上超越 Linux 6.13.8 达 1.2×–26×，微基准在低竞争 `unmap-virt` 上更是达到 2,270× 加速。

本文的核心 contribution 有三点：第一，洞察并实证指出当前主流 ISA（x86、ARM、RISC-V）已统一演化为多级基数树硬件 MMU，传统软件 VMA 层在跨架构可移植性上的历史使命已经终结，且正是双层状态同步造就了并发复杂性与锁瓶颈；第二，设计了单层页面描述符 + 按需页表项元数据数组架构，并提出将并发控制与页表操作解耦的事务接口 `AddrSpace::lock(range) → RCursor` 以及基于读写锁（`CortenMMrw`）与无锁 RCU 遍历（`CortenMMadv`）的两套细粒度锁协议；第三，利用线性类型与 Verus 证明工具在约 8 人月工程代价下机检验证了锁互斥性、四类基本原语（`query`/`map`/`mark`/`unmap`）功能正确性以及全局页表良构不变量，同时用 `#![deny(unsafe_code)]` 确保其余内核代码无法绕过事务接口访问 MMU。

## 为什么会发现这样的问题

CortenMM 的问题意识来自生产级操作系统工程与安全审计的双重压力：Android 应用启动、Google Fibers 线程创建以及 TCP zero-copy 等真实业务长期受制于 Linux `mmap_lock` 的扩展性瓶颈；而当 Linux 社区在 2023 年 4 月通过极具侵入性的 Per-VMA 锁补丁尝试缓解这一问题时，代价却是暴涨的加锁复杂度——仅官方简化版加锁规则文档就长达 5,000 词，跨多 VMA 的 `mmap`/`munmap` 与缺页异常（page fault）不得不交替使用 RCU、锁升级（`upgrade_lock`）、降级（`downgrade_lock`）与序列号校验，结果两年内催生 10 个并发漏洞（其中 9 个可致系统崩溃、5 个可致信息泄露或提权）。

回顾学界相关工作，RadixVM、Bonsai Tree、Scalable Range Locks 与 NrOS 等虽各自改进了并发数据结构或复制机制，但它们几乎全部默认保留了 VMA 这一软件层抽象：要么像 RadixVM 那样靠每个核维护私有页表副本换取并行却导致严重的内存放大并在 128 核以上崩溃，要么像 NrOS 那样为简化验证而牺牲按需分页（on-demand paging）与反向映射等生产级特性。作者跳出这一思维定式，追问一个根本问题：既然今日 x86、ARM 和 RISC-V 的 MMU 已高度趋同为多级基数树页表，且操作系统早已用 C 宏或语言 Trait 封装架构差异，为什么还要为了“不再存在的异构 MMU 移植需求”继续供奉沉重的软件 VMA 树？这是一个击中 OS 四十年历史包袱的真问题。

## 问题的具体定义

CortenMM 的目标是作为 Linux 的生产级兼容替代品，在支持主流多级基数树 MMU 架构（x86-64、RISC-V、ARM）的前提下，同时交付三项指标：全功能语义兼容性（必须完整支持按需分页、写时复制 COW、页面换出、文件映射、反向映射以及 4 KB/2 MB/1 GB 大页，不可为验证或扩展而阉割特性）、高单核与多核并发吞吐（在 384 核级别消除无竞争虚存区域的并发阻塞），以及强并发正确性保证（并发事务序列化与页表结构不变量由机检形式证明而非仅靠测试保证）。

系统输入为进程虚拟地址空间上的系统调用（`mmap`、`munmap`、`mprotect`、`msync`、`fork`）与硬件缺页异常；操作直接作用于硬件多级页表与关联物理页；评估在双路 AMD EPYC 9965（总计 384 核、1 TB RAM）上运行 Ubuntu 22.04 生态负载，对比基线涵盖生产级 Linux 6.13.8（公平起见关闭了 KPTI 等缓解补丁）以及学术界可扩展系统 RadixVM 与 NrOS，指标覆盖单核/384 核微基准吞吐（ops/μs）、真实应用（JVM 线程创建、MOSBENCH `metis`/`psearchy`、PARSEC 3.0 `dedup` 等）吞吐/延迟、LMbench 进程衍生延迟、内存元数据占用比例、Verus 验证代码比与跨 ISA 移植代码行数。

## 采用了什么方法

CortenMM 的设计核心是**单层抽象 + 事务化 MMU 编程接口**：彻底取消进程级 VMA 树，一切虚拟页状态与高级语义均直接寄生于物理页表树及其伴随描述符之中。

```diagram
User Syscalls / Page Faults (mmap, munmap, mprotect, PF)
  |
  v  [Safe Rust Kernel (#![deny(unsafe_code)]) -- cannot bypass RCursor]
AddrSpace::lock(VaddrRange)  --->  RCursor (scoped transaction, drops locks on exit)
  |                                   |  (atomic query / map / mark / unmap)
  |--[CortenMMrw]: walk root->leaf with RW reader locks, write-lock covering PT page
  |--[CortenMMadv]: lock-free RCU walk + spinlock covering PT page (check .stale) -> DFS lock subtree
  v
Hardware Multi-Level Radix Page Table  <--->  Page Descriptor (lock + Per-PTE Metadata Array[512])
  (x86 / RISC-V / ARM via Rust Trait)         (stores Status: PrivateAnon / FileMapped / Swapped / COW)
```

**单层页表数据结构与按需元数据**：系统在启动时为每个物理页帧分配连续的页描述符（Page Descriptor），页表页（PT page）的描述符内嵌一把自旋锁/读写锁以及一个按需分配的 512 项 `Per-PTE Metadata Array`。当用户调用 `mmap` 分配匿名虚拟内存时，CortenMM 并不像 Linux 那样创建 VMA 节点，而是直接用事务接口 `mark` 在对应虚拟范围的高层或叶级页表页描述符中标记 `Status::PrivateAnon(perm)`——利用高层 PT 页即可紧凑代表大块连续同属性区域，避免过早分配全部底层页表页；对于 COW 等共享语义，只需在元数据中记录 `shared` 与 `writable` 两位并在页帧描述符维护反向映射指针即可，无需 VMA 树介入。ISA 差异（如有效位、大页位）完全通过轻量 Rust `PageTableEntryTrait` 隐藏。

**事务化 `RCursor` 接口与两套细粒度锁协议**：所有页表读写必须经由 `AddrSpace::lock(range)` 获取作用域游标 `RCursor`，并在其生命周期内原子组合 `query`/`map`/`mark`/`unmap`。为了在单层树上实现“重叠区域串行、不相交区域完全并行”的语义，作者提出两套两阶段锁协议：`CortenMMrw` 从页表根向下遍历，对沿途高于目标范围的节点加读锁，到达能完全覆盖 `range` 的最低层节点（即 covering PT page）时切换为写锁（自动锁住整个子树），简单却已在真实负载比 Linux 快 15×；更先进的 `CortenMMadv` 在第一阶段采用完全无锁的 RCU 读临界区下钻寻找覆盖节点，再对其自顶向下 DFS 加互斥 MCS 自旋锁。针对多线程并发 `unmap` 释放页表页与无锁遍历相遇的 Use-After-Free 竞争，内核先原子清空父 PTE 条目，将待释放页表页标记为 `stale` 并托管至全局 RCU Monitor 延迟回收，若另一线程锁住节点后发现 `.stale == true` 则释放锁并退出 RCU 重试遍历。

**基于 Verus 的模块化精化证明与工程优化**：正是 `AddrSpace`（锁协议）与 `RCursor`（页表操作）的解耦使得 Verus 形式化验证成为可能（仅 1,769 行核心实现对应 4,868 行规范与 4,279 行证明，总证明代码比约 5.2:1，8 人月完成，Verus 全量校验耗时不到 20 s）。验证采用多层状态机精化：证明 `Atomic Tree Spec` 保持祖先-后代不重叠不变量并向前模拟 `Atomic Spec`（保证锁互斥性），同时结合线形所有权代币（PT Page Tokens）在顺序语义下证明 `RCursor` 四原语维护全局页表树良构性。此外，系统还集成了每核私有虚拟地址分配器（消除 `mmap` 分配竞争）与基于 LATR 的延迟批量 TLB shootdown。

## 优点和缺点

**优点（定性对比与核心结果）**：CortenMM 用简洁架构同时打破了“性能、功能、可验证性”的不可能三角。在 384 核微基准上，低竞争场景 `CortenMMadv` 全面呈近线性扩展，超越 Linux 6.13.8 达 33×（`PF`）至 2,270×（`unmap-virt`，Linux 因劈分 VMA 树代价极高）；在高竞争共享区域下，虽在 64 核后受限于最底层同一 PT 页自旋锁，384 核下依然领先 Linux 3×（`PF`）至 1,489×（`unmap`）。在真实应用上，384 核 JVM 线程创建延迟降低 32%，`metis` MapReduce 吞吐达 Linux 的 26×（`CortenMMrw` 为 15×，且优于 RadixVM 1.24×，后者在超过 128 核后崩溃）；在 64 核默认 `ptmalloc` 下的 `dedup` 与 `psearchy` 分别比 Linux 快 2.69× 与 ~2×；内存占用方面，即便理论最坏情况满填 per-PTE 元数据数组，其总内存开销仍在 2% 以内（与 Linux 持平，远低于复制页表的 RadixVM），而跨 RISC-V/MPK/TDX 移植新增代码甚至少于 Linux（如 RISC-V 仅 252 行 vs Linux 699 行）。能够用干净的第一性原理反思并成功替换已有近 40 年历史的核心 OS 子系统且完成机检验证，本文属于极具冲击力的 **Fundamental** 工作。

**缺点与局限**：论文第 3.5、4.3、5.3 与 6.2 节非常坦诚地暴露了若干本质局限与尚未补齐的短板。第一，**全地址空间枚举类操作出现回退**：在移除 VMA 树之后，诸如 `fork()` 这类必须遍历整个地址空间建立映射的操作不得不扫描多层基数树页表来定位有效页，导致 LMbench 上单线程 `fork` 比 Linux 慢 17.7%（仅靠后续更快的缺页处理在 `fork+exec` 上扳回 23.0% 优势）。第二，**单线程纯 `mmap` 微基准略逊于 Linux（`CortenMMadv` -3.1%，`CortenMMrw` -19.2%）**，因为 CortenMM 需要在 `mmap` 时即刻分配和初始化高层页表页及元数据，而 Linux 仅插入轻量 VMA 节点（尽管缺页时仍要补建页表）。第三，**硬件与内存模型假设存在明显限制**：设计强依赖多级基数树硬件 MMU，无法直接适用于段式、倒排或哈希页表架构；此外，论文虽然以 RISC-V 验证了可移植性，但**ARM 端口尚在开发中**，且现有 Verus 证明假设的是**顺序一致性内存模型**，尚未覆盖 ARM 弱内存序和 `break-before-make` 等硬件约束，也**尚不支持 NUMA 内存放置策略**。第四，**形式化验证代码与实际运行内核存在编译割裂（5.3 节）**：由于 Asterinas 内核其他部分依赖 Rust nightly 特性（如 `min_specialization`），已通过 Verus 验证的代码目前不得不单独移植验证、尚未与运行时内核二进制直接链接（依赖人工保持代码对齐），且所有实验均在虚拟机内运行（因缺少裸机驱动）并默认假设物理内存线性数组抽象而非真实硬件机器模型。
