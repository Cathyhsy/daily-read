## 解决了什么问题

本文针对边缘端大语言模型（LLM）低批大小解码阶段同时受制于片外访存带宽与 DRAM 工艺存内计算单元（PIM Compute Unit, PCU）面积/算力天花板的瓶颈，提出软硬件协同设计的混合精度 NPU-PIM 集成加速器 **P³-LLM**。其核心 contribution 包括三方面：第一，提出无需离线校准集、按操作数敏感度分治的混合数值格式量化方案 **W4A8KV4P8**——对体量最大但对量化相对迟钝的权重与 KV Cache 压至 4-bit（分别采用 BitMoD FP4 与动态输入感知平滑后的非对称 INT4），对离群值敏感的激活值直接转成 FP8-E4M3，并针对分布恒在 `[0, 1]` 的注意力分数（attention-score）设计无符号专用格式 **FP8-S0E4M4**，把整个注意力 `P · V` 计算也留在 PIM 侧完成；第二，针对 DRAM 工艺晶体管密度仅为逻辑工艺约十分之一的硬约束，重新设计支持上述混合格式的 4 路低精度压缩树 PCU，并以更高工作频率匹配 HBM 的短列访问周期 `tCCD_S` 实现时间复用（每组 256-bit 权重连续服务两个输入向量），以 **17.5%** 的 HBM 面积开销（仅比 FP16 HBM-PIM 多 1.1%）撬动理论 **8×** Roofline 算力天花板抬升；第三，优化 pre-RoPE / post-RoPE 的 NPU-PIM 算子切分及反量化缩放因子算子融合数据流，在 8 个 Llama/Mistral 模型上取得优于 Oaken、QuaRot 和 QoQ 的精度，端到端解码速度相对 HBM-PIM、Ecco 与增强版 Pimba 分别提升 **4.9×、2.0× 和 3.4×**。

## 为什么会发现这样的问题

在“NPU 负责预填充 GEMM、PIM 负责解码 GEMV”的异构体系结构中，现有方案卡在两个互相咬合的死结上：

- **传统 FP16/BF16 PIM 算力过低**：Samsung HBM-PIM 与 SK Hynix AiM 的 PCU 在 DRAM 工艺上集成 16 路 FP16/BF16 乘加与 FP32 累加器，面积开销已达 DRAM die 的 16%–27%，单通道算力上限极低（例如基准 HBM-PIM 仅 1.23 TOPS）。在早期单批 MHA（算术强度 = 1）上尚能靠内部高带宽胜过 NPU，但只要进入边缘常见的低批（BS = 2–8）或现代模型普遍采用的分组查询注意力（GQA，算术强度随组大小 G 升至 4–8），HBM-PIM 立刻撞上算力天花板（compute bound），优势荡然无存。
- **既有量化协设计顾此失彼**：单纯 4-bit 权重量化（BitMoD）或 4-bit KV 量化（Oaken）因其余操作数仍是 FP16 而受限于高精 MAC 面积和剩余访存；全量化方案如 MANT 精度在 W4A8KV4 下明显下滑，Ecco 依赖复杂的 k-means 码本与哈夫曼解压还原回 FP16 计算导致解压开销与 NPU-DRAM 传输受阻；而针对云端设计的 PIM 加速器 Pimba 仅用 8-bit microscaling（MX）量化 KV Cache，既省不下小批边缘最占内存的 16-bit 权重，又因残留 FP32 累加流水线制约能效；算法侧的 QuaRot（Hadamard 旋转）和 QoQ（平滑迁移）则要么引入高昂在线旋转代价、要么依赖离线校准集导致跨数据集过拟合，且均未覆盖注意力的 `P · V` 计算。

同时，作者在剖析 Llama-2 与 Llama-3 Key Cache 时发现了一个关键的架构细节：由于 Llama-3 支持 128K 长上下文，在 4K 端侧输入下 RoPE 旋转角很小，**post-RoPE 的 Key Cache 依然保留结构化的异常通道（outlier channels）**，而短上下文的 Llama-2 在 RoPE 后异常结构被打散——这一差异直接决定了究竟该在 pre-RoPE 还是 post-RoPE 阶段量化 Key，进而决定 `Q · Kᵀ` 能否直接下放 PIM。

## 问题的具体定义

目标工作负载为 4K 上下文（兼顾 2K–16K 扩展）、低批大小（BS = 1–8，并考察 BS = 2–64 扩展性）的边缘端自回归 LLM 解码，覆盖 Llama-1 (7B/13B)、Llama-2 (7B/13B)、Llama-3.1-8B、Llama-3.2-3B 与 Mistral-7B (v0.1/v0.3)。输入为预训练模型权重与动态生成的激活/KV 序列，输出为 W4A8KV4P8 混合低精推理路径下的生成 token 序列与硬件能效指标。

系统硬件模型包含 4 个 NPU 核心（单核 128×128 脉动阵列 + 128 路向量单元 + 16 MB 暂存器，1 GHz）与 16 个伪 HBM 通道（每通道 8 个由双 bank 共享的低精 PCU，500 MHz 对齐 HBM2 `tCCD_S = 2` 个总线周期，DRAM 逻密比按逻辑工艺的 1/10 折算至 20 nm）。评估指标分为算法与硬件两维：算法侧看 Wikitext-2 / C4 困惑度（PPL）与 MMLU / ARC-C / GSM8K 推理准确率；硬件侧以 RTL 综合（TSMC 28 nm 缩放到 20 nm）面积开销（须守住 ≤ 25% DRAM 面积红线）、能耗、以及对比无 PIM 纯 NPU、HBM-PIM、Ecco、Pimba、SmoothQuant 与 AWQ 的解码加速比为核心判据。

## 采用了什么方法

P³-LLM 通过“四操作数异构数值格式 + 算子融合数据流 + 时间复用低精度 PCU”将整个解码主干压入低面积开销的 PIM 通道中：

```diagram
  [Host NPU (1 GHz, FP16/FP32)]                    [HBM-PIM Channel (8 PCUs / 16 Banks, 500 MHz)]
  LayerNorm -> FP8-E4M3 Act (per-token) ----------> [PCU: 4-way Fixed-Pt Dot-Product (1×4×16)]
  RoPE (pre-RoPE K quant? -> Q·Kᵀ on NPU)            ├─ Input Reg (e4 s1 m5) <--- reused across 2× tCCD_S
  post-RoPE K quant -> fuse S_SF into Q -----------> ├─ 256b Bank Read -> 4b W(BitMoD) / 4b KV(INT4-Asym)
  Softmax -> FP8-S0E4M4 P (fuse S_V/S_Vmax) -------> ├─ Decoder (4b->6b) -> 6-bit Mul ×64 -> Shift by e
                                                     ├─ 4:2 Compressor Tree -> 32-bit Fixed-Point Acc
  Dequant Scaling (S_W / S_K / S_Vmax) <------------ └─ Result out to NPU for Residual / Softmax
```

**操作数自适应混合格式与动态平滑（§IV）**：针对四类张量的数值分布特征各配其型：（1）**KV Cache（INT4-Asym + 动态通道平滑）**：利用 prefill 阶段一次扫出 Key 通道的逐通道绝对最大值 `Max(|K[:, c]|)` 作为平滑因子 `S_SF`（额外存储 < 1%，32K 上下文耗时 < 5 ms 即 < 2% TTFT），直接把离群值压进 `[−1, 1]` 并在 decode 阶段沿用，全程**零离线校准集**；Value 无明显离群通道，直接按 head 粒度（128 维）做非对称 INT4（有效位宽 4.16-bit）。（2）**Attention-Score `P`（FP8-S0E4M4）**：`P = Softmax(...)` 恒位于 `(0, 1]`，因此符号位毫无用处、FP16 中正指数 `[0, 15]` 也全属浪费。作者砍掉符号位、保留 4-bit 指数（bias = −15，覆盖 `[−14, −1]`）并把省出的 1 位补给尾数成 4-bit，使量化后的注意力分数在全表对比中几乎与 FP16 零差距。（3）**权重（4-bit BitMoD）与激活（FP8-E4M3）**：权重复用团队前作 BitMoD，把 FP4 冗余的 `-0` 编码重映射为每组 128 个权重自适应选用的 `{±5, ±8}` 特殊值；激活直接转成宽动态范围的 FP8-E4M3，免去 Hadamard 旋转和会坑害 4-bit 权重的 SmoothQuant 难度迁移。

**兼容混合格式的小面积 4 路 PCU（§V-A）**：为匹配 HBM 单次 256-bit 列读取并塞进 64 个 4-bit 乘法器，若沿用 HBM-PIM 的 1 路 SIMD 则需要 64 个 32-bit 累加器寄存器，面积爆炸。P³-LLM 保持 **16 个输出累加器**不变，改由 16 个 PE 各承担 **1×4 点积**（单次消耗 4 个 8-bit 输入 + 64 个 4-bit 权重/KV）。关键工程简化在于：用 4-bit 统一解码器把 BitMoD FP4 与 INT4-Asym+零点 统一转成 6-bit 定点数，配合 6-bit 输入尾数（FP8-S0E4M4 的 5-bit 含隐含位或 FP8-E4M3 的 1 位符号+4 位尾数）完成 **6-bit 定点乘法**，乘积再按 4-bit 指数移位后经 4:2 压缩树与 32-bit 定点累加器汇总。此举彻底剔除了昂贵的 FP16 乘法器与浮点对阶电路，单 MAC 能耗仅为 HBM-PIM FP16 单元的 **26%**（0.18 vs 0.69 pJ/MAC）。

**算子映射、融合与 `tCCD_S` 时间复用（§V-B–D）**：当选择 post-RoPE 量化 Key 时（如 Llama-3 / Mistral），`Q · Kᵀ` 直接下放 PIM；而 pre-RoPE 量化（如 Llama-2）则由 NPU 补算在线 RoPE 顺便完成 `Q · Kᵀ`，其余线性层和 `P · V` 均交由 PIM。为避免在线反量化拖慢主线，P³-LLM 将平滑因子 `S_SF` 预融进 Query、将 Value 缩放因子 `S_V` 归一为 `[0, 1]`（用 `S_Vmax` 归一化保证融完仍为非负且不越界 FP8-S0E4M4 上限 1）后融进 `P`，仅把最终标量乘法留到 NPU 尾端。最后，由于低精度定点数关键路径变短，PCU 主频得以翻倍至 500 MHz，正好踩在 HBM 短周期 `tCCD_S`（= `0.5 × tCCD_L`）节拍上，令行缓冲读出的同一份 256-bit 权重在两个相邻 `tCCD_S` 窗口内被两个不同批/头输入连续复用，功耗仅增 28% 却实现有效吞吐再翻倍（1.56× 能效提升）。

## 优点和缺点

**优点（定性对比与核心结果）**：P³-LLM 是一份打磨非常扎实的全栈软硬件协设计工作，每一项微架构简化都有上游数值格式分析作支撑，且消融实验非常透明（Table VI 清晰拆解了预/后 RoPE、动态平滑、BitMoD、FP8-S0E4M4、FP8-E4M3 各自对 PPL 的净贡献，Figure 15 则拆出 W4A8KV4 带来 3.3×、时间复用 `tCCD_S` 再添 1.6×、P8 注意力分数再添 1.2× 的阶梯收益）。定量上看：KV4-only 下超越 Oaken（PPL 升幅 0.06 vs 0.08，有效位宽反更低至 4.16-bit vs 4.8-bit）；W4A8KV4P8 下，在 Wikitext-2 和 C4 上的 PPL 损失分别比 QuaRot/QoQ 少 39%/22%，在 MMLU/ARC-C/GSM8K 平均准确率上领先 **2.57% / 3.05%**（在 3B 小模型上对校准集过拟合优势尤为显著）；硬件侧以 **17.5%** HBM 面积开销实现比 HBM-PIM 快 **4.9×**、能耗降 **3.5×**，比 Ecco 快 **2.0×**、比增强版 Pimba 快 **3.4×**，内存足迹缩减 **3.7×**，在大批（BS = 8–64）时把线性层交回 NPU、PIM 专攻低复用 GQA Attention 仍能保持优势。考虑到它主要依托既有 HBM-PIM、BitMoD（同组前作）与已知动态平滑思路做精密组合与工程调优，本文定性为高质量的 **Incremental** 论文。

**缺点与局限**：第一，**pre/post-RoPE 策略依赖人工按模型上下文长度经验切换**：论文对 Llama-1/2 人工切到 pre-RoPE（此时 `Q · Kᵀ` 退回 NPU 导致长上下文提速不如 Llama-3），而对 Llama-3/Mistral 在 4K 下用 post-RoPE，若真把 Llama-3 推到其支持的 32K–128K 长上下文，RoPE 旋转角变大同样会打碎 post-RoPE 通道结构，动态平滑恐将失效。第二，**对比基线的评估口径有轻微有利倾斜**：文中对比 HBM-PIM 时按“LLM 解码只用 MAC”剥离了原始 HBM-PIM 的指令解码器与部分通用寄存器；且对比对象均为学术模拟器基线（NPU+Newton 扩展周期模拟、28 nm 缩放到 20 nm 的面积折算模型），并未在真实商业物理 DRAM 晶圆工艺约束（如漏电、散热耦合及全系统软件调度延迟）上流片验证；此外，尽管标题主打“Edge LLM”，其硬件基准却建立在 **HBM2 16 伪通道** 之上（仅在 §VII 讨论了向 LPDDR-PIM 迁移的可能），与真正手机端常见的 LPDDR5X 带宽/热功耗预算尚存距离。第三，推理准确率表（Table V）仅评测了 Llama-3.1-8B 与 3.2-3B 两个模型，未报告 13B 或 Mistral 在推理基准上的表现。
