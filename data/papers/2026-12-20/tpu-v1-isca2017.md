## 判断：Fundamental

虽然脉动阵列、量化与 Decoupled Access/Execute 均源自经典体系结构，但这是首次在超大规模生产数据中心、真实 **99th-percentile 尾延迟 SLA** 约束下给出 NN ASIC 全系统定量剖析，直接推翻了当时学术界只盯 CNN 与平均吞吐的认知偏差，并提出影响深远的 **Cornucopia Corollary**。

## 背景与动机

- **2013 年的标志性算账**：Google 估算，如果用户每天只使用 **3 分钟**语音搜索 DNN，纯靠通用 CPU 算力将迫使**数据中心规模翻倍**。因此立项决定：**商用 GPU 做训练，自研 ASIC 做推理**，目标相对 GPU 提升 10× cost-performance，并在 **15 个月**内完成流片与部署（2015 年上线）。
- **硬尾延迟（Motivating Example）**：在线推理嵌入数千至数百万行 C++ 用户服务中，偏好延迟而非平均吞吐。例如 MLP0 的 99th-percentile 响应上限为 **7 ms**，LSTM1 在 2015/2016 移植到 TPU 后也收紧至 **7 ms**。
- **真实负载与学术界错位**：ISCA 2016 中 9 篇（15%）论文研究 NN 加速器，几乎全聚焦 CNN；而 Google 2016 年 7 月生产部署的 TPU 推理负载（占总量 95%）中：**MLP 占 61%、LSTM 占 29%、CNN 仅占 5%**。
- **量化的硬件红利**：引用 Dally 数据，8-bit 整数乘相比 FP16 乘节能 **6×**、省面积 **6×**；整数加相比 FP16 加节能 **13×**、省面积 **38×**。

## 问题定义

在 2015 年既有数据中心服务器约束下（PCIe Gen3 x16 协处理器、SATA 盘位尺寸、片内 SRAM 与片外 DRAM 均需 **SECDED ECC**、兼容 TensorFlow 无需手写 Verilog、15 个月工期），端到端执行 quantized NN inference，在严格 99th% 延迟约束下最大化有效吞吐（IPS）与 **Perf/TCO**（因价格保密，以 TDP 口径的 **Perf/Watt** 代理）。

覆盖 6 个真实生产负载（Table 1）：`MLP0/MLP1`（FC 4–5 层，20M/5M 权重，batch 200/168）、`LSTM0/LSTM1`（58/56 层，52M/34M 权重，batch 64/96）、`CNN0/CNN1`（16/89 层，8M/100M 权重，batch 8/32；其一源自 Inception V2，另一为 AlphaGo）。

## 核心方法与创新点

```diagram
  +------------------- Host CPU Server (x86) -------------------+
  |  TensorFlow -> User-Space Driver -> Kernel Driver           |
  |         Host DRAM  <====>  Instruction Stream (CISC)        |
  +--------------+----------------------------+-----------------+
                 | PCIe Gen3 x16 (DMA)        | PCIe Gen3 x16
                 v                            v
  +--------------+----------------------------+-----------------+
  |  TPU v1 Die (28nm, 700MHz, 75W TDP / 40W busy, <=331 mm²)   |
  |                                                             |
  |  [PCIe/DMA]   [Instr Buffer] -> [4-stage CISC Control (2%)] |
  |       |                                                     |
  |       v (256B-wide)                                         |
  |  +----------------------+   weights   +------------------+  |
  |  | Unified Buffer (UB)  |  (top-in)   |   Weight FIFO    |  |
  |  |   24 MiB SRAM (act)  |     +-----> |  4 tiles (64KiB) |  |
  |  +----------+-----------+     |       +--------+---------+  |
  |             | 256B/cycle      |                ^ 34 GB/s    |
  |             | (left-in)       v                |            |
  |             |        +------------------+  [8 GiB DDR3]     |
  |             +------> |  MMU (Systolic)  |  (Weight DRAM)    |
  |                      | 256×256 8b MACs  |                   |
  |                      | (92 TOPS, dense) |  diagonal flow    |
  |                      +--------+---------+                   |
  |                               | 256×32b partial sums/cycle  |
  |                               v                             |
  |                      +------------------+                   |
  |                      | Accumulators 4MiB|                   |
  |                      +--------+---------+                   |
  |                               v                             |
  |  [Activation Unit: ReLU / Sigmoid / tanh / Pooling] -> UB   |
  +-------------------------------------------------------------+
```

- **极致精简的确定性单线程微架构**：剔除 Cache、分支预测、乱序执行、多线程、投机预取与地址合并等通用微架构特性，把控制逻辑压至 **2% die 面积**（片上存储占 37%、计算单元占 30%、I/O 占 10%）。
- **256×256 Weight-Stationary 脉动阵列（MMU）**：65,536 个 8-bit 稠密 MAC，700 MHz 下峰值 **92 TOPS**（8b×16b 半速，16b×16b 四分之一速）。内置 1 个 64 KiB 权重 tile + 1 个双缓冲副本以隐藏 256 周期移入开销。权重固定在阵列中，激活自左向右、累加沿对角波前推进，软件功能语义不感知脉动细节。
- **28 MiB 软件管理片上存储**：**24 MiB Unified Buffer (UB)** 存放激活值，常规推理不向 DRAM 溢出；**4 MiB Accumulators**（4096×256×32-bit）依据 Roofline 拐点取整并翻倍用于双缓冲。片外仅配 8 GiB 只读 **DDR3** 存权重（**34 GB/s**）。
- **12 条 CISC 指令 + Decoupled Access/Execute**：指令经慢速 PCIe 下发，带 `repeat` 字段，平均 **CPI 10–20**。核心 5 条为 `Read_Host_Memory`、`Read_Weights`（解耦执行）、`MatrixMultiply/Convolve`（12 B 定长）、`Activate`、`Write_Host_Memory`。全模型卸载进 TPU 执行，摊薄 host 通信；内置 **106 个性能计数器**。

## 与前人工作对比（定性）

| 维度 | Haswell E5-2699 v3 | NVIDIA K80 (单 die) | Catapult V1 FPGA | 学术 ASIC (DianNao/Eyeriss 等) | TPU v1 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **定位 / 工艺** | 22 nm, 18 核, 662 mm² | 28 nm, 561 mm², 560 MHz (禁 Boost) | Stratix V 28 nm, 200 MHz | 多为研究原型/未大规模部署 | 28 nm, ≤331 mm², 700 MHz |
| **算力 / 精度** | 2.6T (8b) / 1.3T (FP) | 2.8 TFLOPS (FP32, 无 INT8) | 3,926 × 18b MAC | 16b 或稀疏跳过小阵列 | **65,536 × 8b dense (92 TOPS)** |
| **片上存储 / BW** | 51 MiB / 51 GB/s | 8 MiB / 160 GB/s | 5 MiB / 11 GB/s | 通常较小（DaDianNao 36 MiB eDRAM） | **28 MiB / 34 GB/s (DDR3)** |
| **TDP / 实测忙功耗** | 145 W / 145 W | 150 W / 98 W (4卡8 die 整机 1838/991 W) | 25 W | ~0.5 W (估算) | **75 W / 40 W** (4 die 整机 861/384 W) |
| **7 ms 下峰值保持率** | 42% | 37% | — | 少讨论尾延迟 SLA | **80%** |
| **编程接口** | C++ / TF | CUDA / TF | Verilog | 定制指令/工具 | **TensorFlow** |

## 定量实验结果与消融

- **Roofline 与瓶颈**：TPU 拐点高达 **1,350**（Haswell = 13，K80 = 9；论文口径约为各自 `Peak/BW` 的一半）。**4/6 负载（全部 MLP/LSTM）撞在 DDR3 带宽斜线上**；`CNN0` 达 **86.0 TOPS**，`CNN1` 仅 **14.1 TOPS**（15.3% 峰值，浅层通道浪费 + 4 个 FC 层 OI=32）。
- **性能计数器均值（Table 3）**：阵列活跃周期 **28%**（有效 MAC 占峰值 **23%**、无效 **5%**），权重等待 **43%**，权重移位 **12%**，非矩阵指令 **20%**，重叠统计中 RAW stall **11%**、PCIe 输入 stall **4%**；平均实测 **21.4 TOPS**。
- **7 ms 尾延迟（MLP0, Table 4）**：CPU batch=16 时 **5,482 IPS**（42% 峰值）；GPU batch=16 时 **13,461 IPS**（37% 峰值）；TPU batch=200 时 **225,000 IPS**（**80% 峰值**）。
- **端到端相对加速（Table 6，Per-Die 含 host 开销）**：
  - TPU / CPU：**14.5× (GM) / 29.2× (WM)**（CNN0 40.3×、CNN1 71.0×、MLP0 41.0×、LSTM1 1.2×）。
  - TPU / GPU：**13.2× (GM) / 15.3× (WM)**（MLP1 60.0×、CNN1 26.3×、CNN0 25.4×、LSTM1 1.0×）。
- **Perf/Watt（TDP 口径）**：含 host 整机相对 Haswell **17×–34×**、K80 **14×–16×**；扣除 host 的 incremental 口径相对 Haswell **41×–83×**、K80 **25×–29×**。能量比例较差：10% 负载下仍消耗满载功耗的 **88%–94%**（Haswell 47%–56%）。
- **参数缩放与假设升级 TPU'（Fig 11 / Sec 7）**：
  - **内存带宽 ×4** 带来最大增益（WM 约 **3×**）；**主频 ×4** 对 MLP/LSTM 几乎无收益。
  - **阵列扩到 512×512 平均性能反而下降**（如 LSTM1 的 600×600 矩阵：256 阵列 9 步 18 µs，512 阵列 4 步 32 µs，二维内部碎片）。
  - 优化分配器后 UB 峰值仅需 **13.9 MiB**（→ 14 MiB），省下的 ~10% 面积恰好抵消 4 通道 GDDR5 的面积增加。
  - **假想 TPU'**（28 nm + GDDR5，带宽 >5×、拐点降至 250）：性能再升 **2.6× GM / 3.9× WM**（计入 host 开销后 **1.9× GM / 3.2× WM**）；incremental Perf/Watt 达 Haswell **69×–196×**、K80 **42×–68×**。
- **公平性敏感性（Sec 8）**：K80 开 Boost（仅 LSTM1）perf/W 仅 +1.1×；Haswell 若用 AVX2 INT8（测 1 个 DNN）提速约 **~3.5×**，会把 TPU 相对 CPU 的 incremental perf/W 优势从 41–83× 压缩至 **12×–24×**。

## 优缺点与 Taste 评判

- **为什么是传世经典**：① 用真实生产占比和尾延迟重塑 AI 硬件评价体系；② 毫不掩饰 28% 活跃率、43% 权重等待和 88%–94% 怠速功耗，用 106 个计数器讲透“为什么妥协、下一代该改什么”——教科书级坦诚；③ 全栈落地证明 DSA 不只是乘加阵列，更是软件栈、驱动、ECC 与 ISA 的协同。
- **真实局限与盲区**：
  - 仅支持 **dense inference**（无训练、无稀疏）。
  - **对比公平性张力**：2017 年发表时 NVIDIA 已有 INT8 P40（47 TOPS），而主对比仍用 2015 年同代 FP32 K80（禁 Boost）与未启用 AVX2 INT8 的 Haswell，且未定量披露 8-bit 量化精度损失。
  - **Host/PCIe 隐忧**：MLP1 上 PCIe 交互占 TPU 执行时间的 **76%**、CNN0 占 **51%**，直接压制了 TPU' 的实际收益。
  - 15 个月工期导致 DDR3 严重拖后腿，缺乏动态功耗门控；实际美元 TCO 未披露。

## 必备知识科普

- **Roofline 与 Operational Intensity**：横轴是每从片外 DRAM 搬运 1 Byte 权重所能执行的运算数（OI），纵轴是实测算力。低 OI 区贴着 `BW × OI` 斜线（访存受限），高 OI 区撞到峰值算力水平线（计算受限），交点为 **Ridge Point**。TPU v1 算力猛但 DDR3 太慢，拐点高达 1,350。
- **Systolic Array（Weight-Stationary）**：权重预先驻留在 256×256 网格寄存器中，激活从左流入、部分和沿对角波前累加传递，消除每次 MAC 读写中心大 SRAM 的高能耗。
- **加速器的 CISC 哲学**：CPU 用定长精简 RISC 是因为片上取指便宜且分支多；TPU 指令跨慢速 PCIe 从 host 下发，故回归 CISC——一条 12 字节指令驱动硬件干几千个周期。
- **TDP / TCO / Energy Proportionality**：**TDP** 决定机房供电制冷基建成本（CapEx），**TCO** 综合采购、基建与电费；**能量比例**衡量 10% 低负载时是否能相应降耗（TPU v1 几乎恒定高功耗，说明缺细粒度时钟/电源门控）。
