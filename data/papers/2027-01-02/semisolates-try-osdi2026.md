## 解决了什么问题

本文针对现代软件系统与 AI 智能体（如 Codex、Claude Code 等）在直接执行多语言“不透明组件（opaque components）”时，容易产生不可预知且不可逆的副作用（误删关键文件、第三方包安装污染系统目录、试运行模式缺失或失真）的问题，提出了名为 **半隔离体（semisolate）** 的操作系统效应控制抽象及面向 Linux 用户态的开源非特权实现 **`try`**（OSDI '26 Jay Lepreau 最佳论文奖 + 杰出制品奖）。文章的核心 contribution 在于：第一，从 LLM 高危脚本试跑、投机重排依赖追踪、第三方库风险隔离、通用 `--dry-run`、以及局部规范自动挖掘五类真实场景中抽象出效应控制的四大本质需求——同环境内省（I）、选择性提交或回滚（A）、未提交效应栈式叠加（S）、以及路径过滤/敏感路径隐藏等深度操纵（M）；第二，以纯用户态组合现有 Linux 原语（按顶层目录分片挂载 OverlayFS + 用户/PID/挂载/网络命名空间 + 仅截获路径打开类的 Seccomp-BPF `strace` 追踪 + 针对子挂载点的 `mergerfs` 扁平化桥接），打造出无需修改内核与被测二进制的极简命令前缀 `try`；第三，在 25 个真实工作负载与 3 个微基准上证明 `try` 能达到与原生执行 100% 一致的效果控制与行为等价性，同时相对 Docker 全隔离容器获得 **1.1×–225.7×** 加速（已有独立研究系统如 `hS`、`Incr` 与开发团队将其用于生产与投机加速）。

## 为什么会发现这样的问题

作者打了一个极精妙的 Unix 类比：**Unix 哲学用管道和过滤器把标准流（函数的输入/输出）玩到了极致，却唯独缺少对“全局堆”（也就是共享文件系统状态）的轻量可逆控制手段**。随着多语言脚手架、复杂包管理器以及自动生成并执行 shell 命令的 Coding Agent（如文献引用的 `rm -fr "$(cd "${0%/*}" && echo $PWD)"/*` 经典路径展开灾难）普及，工程中迫切需要在“完全不隔离的裸跑”与“重型全隔离”之间找到第三条路。

纵观既有相关工作（§7），均未能满足这五类场景的交集需求：
- **全隔离容器与虚拟机（Docker / Podman / Bubblewrap / Xen）**：思路是另起炉灶建一个与当前工作区彻底割裂的新环境。要在当前目录下试运行一条命令再把变更拿回来，必须经历“建容器 → 拷入输入 → 执行 → 拷出结果 → 拆容器”的繁重流程，既慢（文中 `archive` 等场景比 `try` 慢几十至两百倍）又无法在未提交状态间直接叠加或交互式挑选文件。
- **系统调用拦截与访问拒绝（Landlock / Seccomp / MBOX / Sysfilter）**：往往采取“越界即报错杀进程”的强硬策略，极易令依赖写入临时文件才能走完流程的正常程序直接崩溃，且同样不支持多层效应叠放与路径局部提交。
- **语言级代理沙箱与事务文件系统（Shill / NodeSentry / Stasis）**：前者强绑定特定语言运行时或要求改写程序，后者只提供全有或全无（all-or-nothing）的事务原子提交，缺乏细粒度路径审查、负依赖（访问不存在路径失败）记录与部分挑选（selective commit）能力。

## 问题的具体定义

问题目标是在**不修改目标组件二进制、不要求系统管理员（root/setuid）权限、且不脱离当前真实宿主工作目录**的前提下，对任意多进程子树执行期间产生的外部可观测副作用进行捕获与代数式操纵。

待控效应集重点覆盖文件系统写/删/改元数据操作、缺失路径探测的负依赖、进程间流与信号、以及可选的网络阻断（`-x`）；明确将“恶意 `try`-aware 逃逸对抗（complete mediation）”划出威胁模型之外——`try` 解决的是日常失误、第三方库意外副作用、LLM 幻觉命令与投机执行回滚，而非恶意内核级逃逸。系统通过 `try` 创建（`-L` 叠层、`-N` 命名暂存、`-i` 隐匿敏感路径）、执行（`-t` 顺序追踪、`-x` 断网）与结束（`-y`/`-n`/`-e`/`-I`/`-E`/`--diff`）三阶段参数配置行为；以**完全控制覆盖度（IAM/IASM）**、**全目录树校验和等价性**、以及相对**原生执行（Vanilla）**与 **Docker v28.4.0**（含建/拷/跑/拆全周期）的端到端延迟为核心评测指标，运行平台为 Linux 6.1（Debian 13）8 核 Xeon + 64 GB RAM。

## 采用了什么方法

`try` 将“在真环境里跑、但不污染真环境”的语义拆解为**创建—执行—提交**三段式生命周期，巧妙绕开了 Linux OverlayFS 自身的若干内核限制：

```diagram
  [Host Root: /bin, /usr, /home, /etc ...]
         │
         ├── (-i hide path π) ──► excldir (Overlay whiteout mask files)
         ├── (-L prior env σ) ──► stacked lowerdir layers (uncommitted effects)
         │                        [if submount inside dir -> flatten via mergerfs]
         ▼
  [Per-Top-Dir OverlayFS Mounts inside unshared User/Mount/PID/Net Namespaces]
         │   lowerdirs (ro) + upperdir (rw capture) + workdir -> merged tmproot
         ▼
  [Target Component Process Tree (optional Seccomp-BPF filtered strace on open/path syscalls)]
         │   Reads hit lowerdir/stacked layers; Writes/Deletes captured in upperdir (or whiteout)
         ▼
  [Semisolate Conclusion]
     ├── -n: Discard upperdir (zero host effect)
     ├── -N σ: Keep upperdir as named layer for future `-L σ` stacking
     ├── -t: Output ordered read/write/negative-dep trace
     └── -y / -e / -I,-E: Preorder walk upperdir -> mv/rename/unlink to Host (or interactive select)
```

**绕开 OverlayFS 限制的工程巧技（§4.1）**：直接拿宿主根目录 `/` 当 OverlayFS 的 `lowerdir` 把 `upperdir` 放进去会导致循环重叠报错；而若本身就在 Docker 容器的 OverlayFS 内部运行 `try`，OverlayFS 也不允许把自身作为 `upperdir` 底座。`try` 的解法非常漂亮：（1）一旦检测到落盘目录属于 OverlayFS，先就地挂载一层 `tmpfs` 隔离暂存区；（2）不挂载 `/`，而是枚举宿主所有顶层目录（`/bin`、`/etc`、`/home`、`/usr` 等）**分别创建独立 OverlayFS 挂载**汇总成 `tmproot`，再将 `/proc`、`/dev`、`pts` 与标准流 `fd/{0,1,2}` 符号链接接入；（3）面对某些目录内部已存在的子挂载点（submounts，非特权用户命名空间无法卸载，且 OverlayFS 会忽略子挂载暴露出底层被遮挡旧文件从而导致权限绕过），一旦 `mount -t overlay` 失败即自动降级先用 `mergerfs` 将整棵子树扁平化为单一视图后再挂 OverlayFS。

**非特权命名空间与轻量追踪（§4.2）**：通过 Linux `unshare` 连续切入 User、Mount、PID 与可选 Network 命名空间——这不仅在免 `setuid` 下赋予了当前用户内部“伪 root”的挂载权限，还能顺手通过 `-x` 一键断网、并把任何进程内 `kill` 等信号限制在半隔离体内部。为了支持“敏感路径隐藏（`-i`）”，`try` 无需复制数据，只需在中介层 `excldir` 放置字符设备号 `0/0` 的 whiteout 掩码文件，就能从合并视图中抹去 `/etc/passwd` 等路径。在需要记录读写先后顺序（`-t`，如为 PaSh/POSH 挖并行规范或做投机依赖追踪）时，`try` 利用 **Seccomp-BPF 过滤规则仅拦截 `open`、路径类系统调用**而非拦截高吞吐的 `read`/`write` 字节流，大幅压低 `strace` 拖慢，还能精确捕获访问不存在文件返回的错误码（**负依赖**，对动态库搜索路径与配置文件探测至关重要）。

**层叠复用与前序提交（§4.3–4.4）**：当以 `-N σ` 暂存一次运行的 `upperdir` 后，下一次通过 `-L σ` 就能把该 `upperdir` 串入新 OverlayFS 的 `lowerdirs` 栈中，让后续进程产生“前一命令已经落地”的错觉（比如投机平行编译链接中的 `c.o`），同时又绝不污染真盘。最终确认提交时，`try` 按目录先于子内容的前序遍历 `upperdir`，同文件系统直接 `rename` 零拷贝覆盖（跨盘调用 `mv`），遇 whiteout 文件则执行对应删除；并可通过 `-I`/`-E` 路径过滤实现局部提交，或借助外挂 `try-summarize` 调用 LLM 为普通用户将上百条文件改动翻成人话风险提示。

## 优点和缺点

**优点（定性对比与核心结果）**：`try` 最大价值在于“精准命中痛点且工程落地极度克制”——没有发明任何需要重编内核的新系统调用，而是把 OverlayFS、User Namespace、Seccomp-BPF 与 `mergerfs` 拼出了全新的软件工程原语（难怪论文附录 B 收获社区一致盛赞、且已被 `hS` 投机重排获得 9.3× 加速与 `Incr` 增量系统获得 373.3× 加速采用）。在涵盖 ChatGPT/Codex/OpenClaw 生成脚本、Koala shell 依赖追踪、Git 恶意 `pre-commit` 钩子阻断、原生 `--dry-run` 对照及 1562 次配置规范挖掘共 25 个真实场景中，`try` 全部实现 **100% 效应控制与全盘校验和等价**（还顺带抓出了 `rsync --dry-run --log-file` 漏记日志的原生 bug！）。性能上相对全隔离 Docker 全胜，加速 **1.1×–225.7×**（其中 `find` 遍历十万文件 `archive` 达 225.7×、`logs` 58.2×、`unixfun` 18.7×），而在常规 LLM 脚本与第三方钩子场景下相对裸奔原生仅增加 **1.0×–1.9×** 开销（微基准分解指出 `echo` 基线 165 ms 固定底座中 `overlay` 占 25%、`mkdirs` 22%，多文件场景则受 `exit_ns` 清点 `upperdir` 主导）。这是一项具有显著概念创造力与生态影响力的 **Fundamental** 系统工作。

**缺点与局限**：作者在 §6 对局限性的剖析相当坦诚，但仍可看出几处硬边界与隐患：第一，**OS 与内核强耦合且无法隔离跨网络/设备外泄**：当前强依赖 Linux 特性（OverlayFS + 开启 `unprivileged_userns_clone` 的 User Namespace），macOS/Windows 原生不可用；若内核禁用非特权 userns（部分安全加固服务器默认关闭），工具即瘫痪；此外对于写后即焚以外的物理设备、伪文件系统及已放行联网进程的非本地副作用（发邮件/调外部 API）无法事后“回滚”，只能依赖 `-x` 一刀切禁网或事后阻断本地落地。第二，**伪 UID 0 与多 GID 权限语义畸变**：User Namespace 内把有效用户映射成 UID 0 后，容器内进程对本来不可写的文件会触发 Linux root 权限绕过语义，导致像 `npm` 这类检测“是否以 root 运行”或依赖权限位报错测试的程序出现异常行为；同时多附属组（GID）目录遍历会遇到 `EOVERFLOW`，虽可用外挂 `try-gidmapper` 绕过却会引入安全隐患。第三，**部分场景开销与一致性风险仍较高**：在类似纯内建 `git clean -n` / `patch --dry-run` 等本就跳过真实 IO 的命令对比时，因 `try -n` 仍须真跑完计算再丢弃导致慢 **4.9×–82.6×**（虽绝对时间仅 0.26 s vs 0.03 s）；文件数极多时（1 万小文件 `files` 基准）OverlayFS `upperdir` 扫盘 teardown 耗时飙升至 6.3 s；且用户用 `-I`/`-E` 手动挑拣效应子集提交时若破坏目录—文件生成偏序（如只提交文件不提交父目录），`try` 只能告警而不保证原子一致。
