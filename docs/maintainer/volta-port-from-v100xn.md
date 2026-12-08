# V100xN → ninfer-all 的 Volta 移植方案

本文是 `ninfer-v100xN` 的 Volta（sm_70）优化向 `ninfer-all` 的移植方案。目标形态是**一份代码库
（ninfer-all）在单卡 Tesla V100-SXM2-16GB 上以最快速度跑通并服务**：

- Ternary Bonsai 2.5 27B（PTQ1_0 / PQ2_0）
- Qwen3.8-27B GSQ-RCO（IQ3_S，含 Vision 与 DFlash2）
- Qwen4-35B-A3B（MoE，256 专家）

移植对象是**执行路线**，不是模型：三个模型的产物、转换器、数学与调度已在上游 ninfer-all 里，
本文只把它在 V100 上的跑法换成 v100xN 里已经验证过的那一套。

> 现状前提（2026-12-06）：ninfer-all 已能加载并跑这三个模型（见
> [Tesla V100 measurements](performance/tesla-v100-2026-10.md)），但它的 V100 路线是
> "反量化成 FP16 slab + cuBLAS"，v100xN 是"寄存器内反量化 + CUTLASS"。本方案原打算把后者搬过来，
> 并把 v100xN 的 attention / MoE / KV / TP 的 Volta 变体一并接入；逐项量完之后，**只有 MoE 一条
> 留了下来并进了树（S5），GEMM 引擎（S2）与 attention（S4）的候选都量到为负、或没有实现可搬**。
> 各条的证据在对应小节里，结论按"移植是为提速，不提速就不进树"执行。

---

## 1. 结论

1. **基座是 ninfer-all，不反向合并。** 两棵树同源（共同根提交 `c7619424`），ninfer-all 4010
   commits、v100xN 1064；v3 产物容器、三种模型、IQ/T2/PTQ1、qwen4 target 只在上游。
2. **移植物是"路线（schedule）"，落点是 ninfer-all 已有的 `DeviceTier::Volta` 与
   `device_route` 校准表。** 不新增产物格式、不改 artifact 层、不复制 v100xN 的 target/绑定代码。
3. **原以为收益集中在两处，量完两处都不是**：prefill 的 GEMM 路线（含融合投影）与长上下文/INT8
   的 attention 都量到为负或没有可搬的实现（S2、S4）。真正进树的三处（S5、S8、S9）原本都不在
   这张清单上——它们是同一个判断被反复推翻之后剩下的。三模型全是 gguf 块格式（PTQ1_0 / T2 /
   IQ3_S / Q2_0），V100 没有整数张量核，上游靠"dequant→FP16 slab→cuBLAS"绕开它；v100xN 用
   CUTLASS 在寄存器内做同一件事、少一遍 weight 尺寸的显存往返，但同一 slab 上换引擎实测 −4~8%
   （S2.1），所以那条没有进树。
4. **TP2/TP4 与 QPN（nvfp4 打包）不是本次的性能来源**：单卡不触发 TP，三个模型的产物都不含
   nvfp4。它们按"完整性"要求排到最后（S6），带独立开关，默认关闭。
5. **进树的提速共三处，全都是"路线"，没有一处是格式**：S5 的 MoE prefill（op 级 1.65–1.98×）、
   S8 的视觉塔 packed attention（算子 4.05–4.43×、视觉塔 2.0–3.4×）、S9 的 T5 ternary 直读 dp4a
   （算子 3.92–4.47×、prefill 3.07–3.34×）。后两项都不是移植：S4③ 判"没有可搬的实现"是对的，
   它们是把 Volta 的真实指令写成上游没有的形态。三者与 S2.1（同 slab 换 CUTLASS 引擎，−4~8%）
   的对比就是判据——省掉重排、省掉一次显存往返是正的，换一个已经饱和的引擎是负的。

---

## 2. 事实基线

| 维度 | ninfer-all | ninfer-v100xN |
|---|---|---|
| 血缘 | 主线，4010 commits | 同根分叉，1064 commits |
| 产物容器 | v3 原生（`components/objects/bindings/uses`，`src/artifact/` 4125 行） | v2 扁平目录 + 两个硬编码 v3 adapter（`reader.cpp` 1418 行） |
| 模型 | qwen3_5（Bonsai/Qwen3.8 族）、qwen4_exp、gemma4、deepseek_v41、hy4_flash、dspine… | 仅 qwen3_6_27b、qwen3_6_35b_a3b |
| 格式 | 全部 ggml（IQ*/Q*_K/Q4_0/Q2_0/MXFP4/NVFP4/PTQ1_0）+ row-split q4/q5/q6/q8/q2 + T2 + STQ + MXFP8 | q4/q5/q6/w8、NVFP4、FP8、GGML_K、GGML_PTQ1_0、GGML_Q4_0 |
| V100 档位 | `ops/common/device_tier.h` 有 `Volta`；`ops/linear/sm70/`（dequant→FP16 slab + cuBLAS，≥65 列）；`ops/softmax_attention/.../{sm70,int8}`；`ops/linear/gguf/ggml_bridge_sm70.cuh`、`ggml_bridge_ptq1_tc.cuh`；`ops/linear/t2/`（mma/simt/gemv） | 无 device tier 抽象；`#ifdef NINFER_VOLTA_BUILD` + 每格式 `*_dispatch.cpp` |
| CUTLASS | **无**（全树 0 处引用） | 有，`v4.4.2`，CMake `FetchContent` |
| QPN / 打包权重 | 无 | `nvfp4_prepack_qpn_sm70`、fp8/q4/q5/w8 的 `*_volta_qpn_gemm` |
| TP | `--devices` 流水 / `--tensor-parallel`（Ampere+ 为主） | TP2/TP4 全套 Volta 协作解码、packet allreduce |
| Windows | 已支持（MSVC ≥19.44、`/utf-8`、DirectStorage、`cmake/Dependencies.cmake`） | 已支持（本次 bonsai 移植时补的） |
| Volta 相关代码量 | — | 200 个文件 / 56,749 行（含被 `#ifdef` 引用的 runtime 文件） |

### 2.1 v100xN 独有的 Volta 资产（按子系统）

| 子系统 | 代表文件（行数） | 对三模型的价值 |
|---|---|---|
| 公共 MMA 原语 | `ops/common/volta_mma.cuh`(159)、`volta_mma_splits.h`(80)、`rowsplit_grouped_mma.cuh`(378)、`mma.cuh`(212) | 所有 CUTLASS/QPN 路线的基础 |
| ggml 块 prefill | `ops/linear/ggml_k/ggml_k_cutlass_sm70.cu`(250)、`ops/linear/ggml_blocks/ggml_blocks.cu`(377) | **最高**：IQ3_S / PTQ1_0 / Q4_0 / Q4_K / Q6_K 的 pp |
| row-split prefill | `ops/linear/{q4,q5,q6,w8}/*_cutlass_sm70.cu`、`*_volta_mma_gemm.cu` | 中：qwen3.8 官方 groupwise-int 产物、Vision 塔 |
| nvfp4/fp8 | `nvfp4_cutlass_sm70.cu`(278)、`fp8_cutlass_sm70.cu`(194)、`*_volta_qpn_gemm.cuh`(~1000) | 低：本次三模型不含 nvfp4 |
| 融合投影 | `ops/attn_input_proj/*`、`ops/gdn_input_proj/*`、`ops/linear_swiglu/{q4,nvfp4,fp8}`、`ops/linear_add/{q5,bf16,nvfp4,w8}`、`ops/gdn_gating_proj/*` | 中高：省掉独立 dequant/残差/激活 launch |
| attention | `ops/kernel/gqa_attention_decode_i8_tc_volta.cuh`(725)、`gqa_attention_prefill_volta.cuh`(471)、`swa_volta.cuh`(141)、`ops/launcher/gqa_attention_volta_splitd.cu`(882)、`..._volta_flash.cu`(623)、`vision_attention_volta_flash.cu`(312) | 中高：长上下文 tg、16K+ 稳定性 |
| MoE | `ops/sparse_moe/prefill/sparse_moe_prefill_kernels.cu` 的 `NINFER_VOLTA_BUILD` 段（weight-stationary grouped expert GEMM） | 高：qwen4-35b-a3b |
| KV / 量化 | `ops/kernel/gqa_attention_kv_quant.cuh`(105)、`core/paged_kv_cache.cpp` 的 INT8 G64 细节 | 中：`--kv-dtype int8` 下的 attention |
| 预测/取词 | `ops/proposal_argmax/q4_sm70.cu`(242)、`ops/kernel/argmax.cuh`(233)、`ops/launcher/argmax.cu`(152) | 低：MTP 取词 |
| TP | `ops/common/allreduce.cu`(1428)、`ops/kernel/allreduce.cuh`(632)、`ops/launcher/gqa_attention_qpn_volta.cu` | **上游已有 `core/tensor_parallel.cu`(2486)，无需搬**（S6） |
| 服务开关 | `--volta-fast-decode`、`--volta-long-attention`（`serve/serve_options.cpp`） | 作为 A/B 开关沿用 |
| Windows | `build.bat`、MSVC `/Zc:twoPhase-`、CUTLASS 头在 MSVC 下的别名模板问题 | 见 §8 |

---

## 3. 不可直接复制的五类差异

移植失败的典型原因是只改 `#include`。以下五处必须在 S1 之前定好，否则每个 kernel 都要返工。

### 3.1 枚举命名不同（机械但必须逐处核对）

| v100xN `QType` | ninfer-all `QType` | 备注 |
|---|---|---|
| `Q4G64_F16S` / `Q5G64_F16S` / `Q6G64_F16S` | `Q4_G64_FP16` / `Q5_G64_FP16` / `Q6_G64_FP16` | 同义 |
| `W8G32_F16S` | `Q8_G32_FP16` | v100xN 的 `ops/linear/w8/` ↔ 上游 `ops/linear/q8/` |
| `GGML_K` | `GGUF_Q4_K` / `GGUF_Q6_K`（每对象单一类型） | v100xN 用一个类型承载 K-quant 混排 |
| `GGML_PTQ1_0` / `GGML_Q4_0` | `GGUF_PTQ1_0` / `GGUF_Q4_0` | 块编码逐位相同（已核实） |
| `NVFP4`、`FP8_E4M3FN_ROW_BF16S`、`FP8_E4M3FN_BLOCK128_BF16S` | `NVFP4`、`FP8_E4M3FN_ROW_BF16`、`MXFP8`（部分语义不同，S4 再定） | — |
| 无 | `T2_G128_FP16`、`Q2_G64_FP16`、`STQ`、`GGUF_IQ*`、`GGUF_MXFP4`… | 上游更全 |
| `QuantLayout::{VoltaQpnPrepacked, BlockScale128, GgmlPtq1, GgmlQ4}` | 无对应；上游用 `GgufBlocks` + 定长行 | 见 3.2 |

`QuantLayout::VoltaQpnPrepacked` 与 `GgmlPtq1/GgmlQ4` 是 v100xN 为"描述符平面"引入的布局。
在上游它们不需要存在——见下条。

### 3.2 ggml 块的行寻址：描述符平面 vs 定长行（关键）

- v100xN：`GGML_K` / `GGML_PTQ1_0` / `GGML_Q4_0` 的每个对象前面有 `align_up(rows*8, 256)` 字节的
  行描述符平面，元素 `i` 的偏移是 `descriptors[row] >> 1`（`ggml_blocks.cu:169`、
  `ggml_k_code_offset()`）。它需要这一层，因为一个对象里可以混排 Q4_K/Q6_K 两种行。
- ninfer-all：`GgufBlocks` 布局的对象**只有块本身**，一个对象一种 `QType`，行是定长
  `K / block_elements * block_bytes`。（实测 GSQ-RCO 产物的 11 种 ggml 格式全部满足
  `bytes == blocks × blocksize`，无前缀。）

**决定**：移植时**不引入描述符平面**，改写 kernel 的行寻址为 `qdata + row * row_bytes`。
理由：不改产物、不改 artifact 层、不动转换器，且上游的对象本来就不混排；代价是每个 kernel 少
一处 `>> 1` 取值。

### 3.3 `Weight` 字段

两侧 `struct Weight` 高度一致（同一批字段、同名），差异是：

| 字段 | 归属 | 处理 |
|---|---|---|
| `volta_fp32_scale` | v100xN 私有（NVFP4 执行 profile） | 随 nvfp4 路线一起进（S4），或改为 Op 参数 |
| `w8_dflash_projection` | v100xN（W8 归约顺序） | 同上 |
| `hadamard_signs` | v100xN（Bonsai 旋转） | 上游已有等价机制（`ops/kernel/hadamard_transform.cuh` + Bonsai 转换器的 `text/rotations/*`），按上游既有方式接，不新增字段 |
| `weight_divisors` / `weight_divisor_rows` / `input_columns` | 上游 | v100xN 侧 kernel 不了解这三个字段；凡读 NVFP4 合并平面或 GGUF 列置换的 kernel，移植时**必须**保留其语义（`sm70_gemm.h` 的饱和补偿也依赖前者） |

### 3.4 路由机制

- v100xN：编译期 `NINFER_VOLTA_BUILD` + 每格式 `*_dispatch.cpp` 里手写宽度阈值。
- ninfer-all：`DeviceTier` + `device_route` 校准表：`device_route_schedule("q4_linear_swiglu/34816x17408x5120", width)`
  返回该宽度带上的 schedule 名，profile 在 Engine 启动时按设备安装，可按硬件类覆盖
  （`ops/common/device_route.h`）。

**决定**：每条新路线以一个**新 schedule 名**进入 profile（例如 `cutlass_sm70`、`cutlass_sm70_tail`），
不替换现有名字。缺省（无 profile / 无该 key / 宽度超出最后一档）继续走今天的路线。这样：
回退 = 删 profile 项；A/B = 两份 profile；不会因为移植引入全局行为变化。

### 3.5 数值契约

- 上游 `sm70_gemm.h` 的路线带 **BF16 饱和补偿**（FP16 操作数超过 65504 时补 `saturated_excess`），
  v100xN 的 FP16 路线没有；移植后必须保留上游语义，否则长 prompt 上会出现数值分叉。
- v100xN 的 `--volta-fast-decode` 明确"允许改变输出"（FP32 scale-after-reduction、packed MTP W8）。
  这类路线默认关闭，只作为实验开关，与 `docs/maintainer/quality-trade-experiments.md` 的口径对齐。
- 每条路线必须配 FP64 oracle（dequant + dot），并在同一 prompt 上比对 greedy 输出 ID。

---

## 4. 迁移清单（按阶段；源 → 目标）

路径均相对各自仓库根。`类型`：**C** 直搬（改 include/枚举）、**A** 适配（寻址/ABI/精度）、
**R** 重写（按上游结构实现同一策略）。

### S1 基础设施 + 路由骨架 → **取消（2026-12-06）**

- 原计划搬 `volta_mma*`、`rowsplit_grouped_mma`，再新增 schedule 名与 `NINFER_V100XN` 开关。它的唯一
  作用是为**要搬的内核**提供落点；S2/S3/S4 逐项核查后落地清单为空，骨架不再产生任何性能，反而与
  上游已有的 `device_route` / `DeviceTier::Volta` 重复，增加长期维护面。
- 两项资产也已覆盖：`volta_mma.cuh` 的 `mma.m8n8k4` 片段在上游 `small_t_common.cuh:40-52` 的
  `hmma()` 与 `ops/common/mma.cuh` 里已有；`rowsplit_grouped_mma` 对应 `sm70_small.cuh`（725 行，
  本就用 `m8n8k4`）。搬过来等于第二份等价实现。
- 结论：基础设施等到**第一个真实路线**出现时再建；当前收益点改为窄形状并行度与 T=8 断崖（见 §6）。

### S2 GEMM（prefill / decode）→ **核查后收口，清单未落地（2026-12-06）**

下表是当时的迁移清单。逐项核查后：引擎级替换实测为负（S2.1），合并写反量化上游已有（S2.2），
所以**没有一条进树**；`cutlass_sm70` 这个 schedule 名也不再计划。

| 源 | 目标 | 类型 |
|---|---|---|
| `ops/linear/ggml_k/ggml_k_cutlass_sm70.{cu,h}` | `ops/linear/gguf/ggml_cutlass_sm70.{cu,h}` | A：按 `QType` 选块解码，行寻址改定长 |
| `ops/linear/ggml_blocks/ggml_blocks.{cu,h}` | `ops/linear/gguf/gguf_ptq1_q4_sm70.cu` | A：PTQ1_0/Q4_0 的 GEMV + 反量化 slab |
| `ops/linear/{q4,q5,q6}/*_cutlass_sm70.cu` | `ops/linear/{q4,q5,q6}/` | C/A |
| `ops/linear/{q4,q5,q6}/*_volta_mma_gemm.{cu,cuh}` | 同上 | A（`QuantLayout::RowSplit` 已存在） |
| `ops/linear/w8/*_cutlass/_volta_mma` | `ops/linear/q8/` | A（W8↔Q8_G32） |
| `ops/linear/bf16/bf16_cutlass_sm70.cu` | `ops/linear/bf16/` | C |
| `ops/linear/{fp8,nvfp4}/*_cutlass_sm70` | 对应目录 | A（S4，含 `Weight` 三字段决策） |

接入点：`ops/linear/linear.cpp` 的 `sm70::project_for` 分支（`linear.cpp:109/115`）与
`ops/linear/gguf/gguf_linear.cpp:460` 的 `sm70_project`，改成"先问 `device_route_schedule`，
命中 `cutlass_sm70` 再走新路线"。

### S3 融合投影

`ops/attn_input_proj/*`、`ops/gdn_input_proj/*`、`ops/linear_swiglu/{q4,nvfp4,fp8}`、
`ops/linear_add/{q5,bf16,nvfp4,w8}`、`ops/gdn_gating_proj/*` 的 `*_plan.cpp` + `*_sm70.cu`。
上游同名模块已存在（`src/ops/attn_input_proj`、`gdn_input_proj`、`linear_swiglu`、`linear_add`、
`gdn_gating_proj`），移植 = 在既有 plan 里增加 Volta schedule，不新建模块。类型 **A**。

### S4 attention / KV

| 源 | 目标 | 类型 |
|---|---|---|
| `ops/kernel/gqa_attention_decode_i8_tc_volta.cuh` | `ops/softmax_attention/dense/causal_cache/int8/` 的新路线 | R：上游的 paged KV 寻址不同 |
| `ops/launcher/gqa_attention_volta_splitd.cu` | 同上 + `device_route_schedule("attn_*", width)` | R |
| `ops/kernel/gqa_attention_prefill_volta.cuh` | `dense/causal_cache/{int8,prompt}` | R |
| `ops/kernel/swa_volta.cuh` | `dense/sliding_window/` | A |
| `ops/launcher/vision_attention_volta_flash.cu` | `ops/launcher/vision_attention*` | A |
| `ops/kernel/gqa_attention_kv_quant.cuh` | `ops/kernel/` | C |

### S5 MoE / 小算子

| 源 | 目标 | 类型 |
|---|---|---|
| `ops/sparse_moe/prefill/sparse_moe_prefill_kernels.cu` 的 `NINFER_VOLTA_BUILD` 段 | `ops/sparse_moe/`（上游同名模块） | A |
| `ops/proposal_argmax/q4_sm70.cu`、`ops/kernel/argmax.cuh`、`ops/launcher/argmax.cu` | `ops/proposal_argmax/`、`ops/kernel/argmax.cuh` | A |
| `ops/launcher/hadamard_transform.cu` | 与上游 `ops/kernel/hadamard_transform.cuh` 合并 | A |

### S6 TP / QPN / PDL（默认关闭）→ **核查后无移植项（2026-12-06，见阶段计划）**

`ops/common/allreduce.cu`、`ops/kernel/allreduce.cuh`、`nvfp4_prepack_qpn_sm70`、
`*_volta_qpn_gemm`、`quant_engine`、`core/pdl.cuh`（PDL 仅 120a，不必移植）。
核查结果：**TP 上游已有 `src/core/tensor_parallel.cu`（2,486 行，比 v100xN 的 1,428 行更完整，
且无 `__CUDA_ARCH__` 分支）**，QPN 是 sm_70 的 t≤8 瘦形状专用 tile、只吃 nvfp4/fp8/bf16 权重而
本机没有前两种产物，PDL 与 sm_70 无关。多卡无法实机，已用单卡模拟把 TP 测通（`442ae12c`）。

---

## 5. 阶段计划

每阶段都按"能编译 → 单测 → 真机 A/B → 文档"四步收口，上一阶段不回退才进入下一阶段。

### S0 构建可用（0.5 人日）

- 修 `build.bat`（§8），使一条命令完成 configure + build + 运行库暂存；`ninfer-serve --help` 可执行。
- ~~CUTLASS 改为**本地 vendored**（§8.2），去掉对 GitHub 的运行时依赖。~~ **作废（2026-12-06）**：
  S2.1 量到换引擎为负，引擎连同这套构建接入已从树里删除（不提速的路线不进树；§8.2 留作参考）。
- 退出条件：`build/ninfer-serve.exe` 产出；`ctest` 全绿；`git status` 干净。
- 状态（2026-12-06）：构建与运行已验证（846/846 目标，`ninfer-serve --version` 可执行）。
  `build.bat` 不在本仓库提交，改动见 §8.1 与附录 A。

### S1 基础设施 + 路由骨架（1–2 人日）

- 搬 `volta_mma*`、`rowsplit_grouped_mma`；新增 schedule 名与 `NINFER_V100XN=0|1` 开关。
- 退出条件：全树编译；开关打开但不命中任何路线时输出与 HEAD 完全一致（同 prompt 同 ID）。

### S2 GEMM 路线（3–5 人日）

- 顺序：ggml 家族（IQ3_S → Q4_K/Q6_K → PTQ1_0/Q4_0）→ q4/q5/q6/q8 → bf16 → fp8/nvfp4。
- 每条路线：宽度阈值先用 v100xN 的常量（`kCublasMinTokens=65` 附近）起步，再用校准表细化。
- 退出条件：FP64 oracle 通过；`ninfer_bench` 在 GSQ-RCO(IQ3_S) 与 Bonsai(PTQ1_0) 上
  pp512/pp2048 ≥ 基线 1.2×，tg 不退化超过 2%；输出 ID 与基线一致。
- **S2.1 已完成（2026-12-06）：引擎级 A/B，结论为负、代码已删。** 当时 `sm70::gemm()` 多了一条
  CUTLASS 实现（`Gemm<half,RowMajor, half,ColumnMajor, float, ColumnMajor, ... Sm70,
  128x128x32/64x64x32/8x8x4, 2 stages>`），其余（激活转换、权重 slab、饱和 epilogue）完全共用，
  由环境变量切换做同二进制 A/B。GSQ-RCO(IQ3_S)、868 prompt tokens、单卡 V100、一次 greedy 32 token：

  | 引擎 | prefill tok/s | decode tok/s |
  |---|---:|---:|
  | cuBLAS（默认） | 785.1 | 43.2 |
  | CUTLASS | 725.7（另一轮 756.4） | 43.2 |

  **结论：同一 slab 上换 GEMM 引擎没有收益，CUTLASS 反而慢 4–8%**（cuBLAS 在 V100 上已接近该形状
  的上限）。所以 S2 的收益不在引擎，继续调 CUTLASS tile 是死路。**量完即删**：引擎、它的 CMake
  接入与 `NINFER_CUTLASS_DIR` 变量都已从树里撤掉（判据：移植是为了提速，提不速就不留开关）。
- **S2.2 已完成（2026-12-06）：原计划的两项里，一项上游已有、一项不可用。**
  1. 合并写的反量化 kernel **不需要移植**：上游 `ggml/ggml_bridge_vec.cuh:2652-2688`
     的 `vec::slice_dequantize_kernel` 就是 v100xN `dequant_rows` 的等价物——一线程一个 32 值
     slice、四次 `store8`（16 B）合并写、256 线程 + 占用率定 grid，覆盖除 `IQ1_M`、`PTQ1_0`
     之外的**全部** ggml 类型（`ggml_bridge_vec_launch.cuh:94`；这两型仍走 `dequantize_rows_kernel`
     的逐值 2 B 写）。该 kernel 的注释已记录了理由：「one 32-thread block a super-block with 2-byte
     stores, about a quarter of the write rate on a Tesla V100」——即上游在 V100 上已修过这一项。
     所以本节原定的「搬 `dequant_rows`」作废，只剩 `IQ1_M`/`PTQ1_0` 两型可补。
  2. 模型层的 A8/cuBLAS 预填路由在 sm70 构建里**被编译掉了**：`models/qwen3_5/execution/
     parameters.cpp:35,55,81,105` 的 `integer_route` / `integer_route_pair` / `t2_share_route` /
     `t2_parts_route` 全部在 `#if defined(NINFER_SM8X_COMPAT)` 内（注释也写明「the integer-activation
     route is an sm_86 addition」）。因此 16 GB V100 上 qwen3.8 的 prefill **只有** A16Only → 本文
     §S2.1 的 slab 路线，没有 A8 备选可切。这也解释了为什么 GSQ-RCO 的 pp 完全由 slab+cuBLAS 决定。
- 单请求 prefill 实测（GSQ-RCO IQ3_S、`ninfer-serve`、单卡 V100、greedy 32）：35 tok → 259 tok/s
  （TTFT 136 ms）、137 tok → 294（465 ms）、273 tok → 514（531 ms）、545 tok → 756（721 ms）。
  速率随 token 数上升 = 存在**与 token 数无关的固定项**（权重 slab 流水：10.9 GiB 读 + 21.8 GiB
  写 + 21.8 GiB 读 ≈ 54 GiB/次 prefill pass，V100 上约 60–70 ms 量级）。token 越少，固定项占比
  越高，这也是小 prompt 上「slab 转换」而非 GEMM 主导的证据。彻底消掉它要靠寄存器内反量化
  （即 S2.1 试过的那条路线），但当前 tile 质量不足以补偿，需要重写 tile + 每格式 fragment 迭代器，
  优先级低于 S3/S4/S5。
- **唯一还缺的 kernel 项：`IQ1_M` / `PTQ1_0` 的合并写反量化。** 这两型被 `kSliceDequantize`
  （`ggml_bridge_vec_launch.cuh:94`）排除，走的是 `dequantize_rows_kernel` 的逐值 2 B 写；上游注释
  自己写着「2-byte stores，约是 Tesla V100 写速率的一半」。它只在**含这两型的产物**的 prefill slab
  路径上出现（Ternary Bonsai 2.5 27B 是 PTQ1_0），收益未测；按"不提速不进树"的判据本轮**先忽略**，
  若 Bonsai 的 pp 成为下一个目标，一轮 `ninfer_bench` 就能判定要不要补。
  **注意别和 S5 的 IQ1_M 混起来**：IQ1_M 的 **routed 专家**已经有矩阵路线了（S5 的 ②，`a12d3bcf`），
  这里缺的是它的 **dense** 产品的那条 slab 反量化（`kSliceDequantize` 排除它，所以 dense 的 IQ1_M
  仍逐值 2 B 写）。两件事互不相干，routed 那条已解决。
- **S2 收口结论（2026-12-06）**：不再在「换 GEMM 引擎 / 搬反量化 kernel」上投人力——前者实测为负、
  后者上游已有。S2 的实际基线就是 slab+cuBLAS：GSQ-RCO(IQ3_S) pp 785 tok/s @868 tok、tg 43.2，
  Bonsai(PTQ1_0) 待测。剩下的收益点按此排序：S3 融合投影（省掉中间 plane 的读写）→ S4 decode
  的 attention/INT8 路线（tg 是 10.9 GiB/step 的带宽题，43.2 对比 ~65 的理论上限有空间）→
  `IQ1_M`/`PTQ1_0` 两型的 slice 反量化补齐（唯一还缺的 kernel 项）。
- 数值契约：矩阵引擎输出的 C 必须是 **column major**（`plane[t*ldc + r]`），写成 row major 会让
  引擎读到非有限值。这条已踩过；那版内核虽已删除，重写 tile 时同样适用。

### S3 融合投影（2–4 人日）→ **核查后取消（2026-12-06）**

上游 sm_70 路线里，S3 要搬的四件事**都已经接好了**，没有代码可移：

| 融合算子 | 上游 sm70 落点 |
|---|---|
| `linear_add`（投影 + 残差） | `src/ops/wrapper/linear_add.cpp:244-250` → `sm70::project_for`，残差通过 `Destination{... , add=true}` 在 epilogue 里加；ggml 格式走 `detail::gguf_linear_add` |
| `linear_swiglu`（gate/up + SiLU） | `src/ops/wrapper/linear_swiglu.cpp` → `sm70::swiglu`（`sm70_project.cu:119`：两次 dequant + 一次 GEMM + `swiglu_epilogue_kernel`） |
| `attn_input_proj`（q/k/v 一次） | `src/ops/wrapper/attn_input_proj.cpp`（18 处 `detail::sm70::`） |
| `gdn_input_proj` / `gdn_gating_proj` | `src/ops/wrapper/gdn_input_proj.cpp`（20 处 `detail::sm70::`） |

另外 `sm70_project` 本来就把同一份激活只转换一次、多个 product 共用（`gguf_linear.cpp:212-231`
的 `activations` 去重，按 `input_columns` 归并），即 v100xN `*_input_proj` 的语义。**结论：S3 取消**，
不再投人力。

### S4 attention / KV（4–6 人日，风险最高）→ **核查后无移植项（2026-12-06）**

下表是当时的候选。结论在下方逐条：① 上游本来就是 sm_70 的 TC 路线、② prefill 由 GEMM 决定、
③ 视觉注意力 v100xN 那版是标量实现（`mma.sync` 0 次），没有可搬的指令级优势。

- **现状核查（2026-12-06）**：上游 sm70 的 attention 不是空的，S4 只该补差额：

  | 能力 | 上游（ninfer-all） | v100xN 独有 |
  |---|---|---|
  | decode bf16 KV | `softmax_attention/dense/causal_cache/bf16/small_t_sm70.cuh`(+`_launch`) | — |
  | decode INT8 KV | `.../int8/small_t.cuh`（dp4a） | `kernel/gqa_attention_decode_i8_tc_volta.cuh`(725 行)：mma 走 TC、`..._i8_qpn_volta.cuh`(288) |
  | split-KV 长上下文 | `.../k8v4/small_t_reduce.cu` + `bf16/small_t_sm70.cuh` 的分区 | `launcher/gqa_attention_volta_splitd.cu`(882)、`..._i8_tp4_long_reduce.cuh`(125，TP 用不上) |
  | prefill attention | `.../causal_cache/sm70/prompt.cu`：32 keys/tile、head_dim 256、Turing 形状分支 | `kernel/gqa_attention_prefill_volta.cuh`(471)、`launcher/gqa_attention_volta_flash.cu`(623) |
  | KV 编解码 | `kv_cache/{int8_g64,e8_root,fp8_e4m3_row,nvfp4_group16}_codec.cuh` 全在 | — |
  | Vision attention | 未见 sm70 分支 | `launcher/vision_attention_volta_flash.cu`(312) |

  所以 S4 的待办收窄成三件：① **INT8 KV 解码的 mma 路线**，② **flash prefill**
  （`prompt.cu` 是分块 flash 的老版本，对比 v100xN 那 471 行的 volta 版），③
  `vision_attention_volta_flash.cu`（GSQ-RCO 带 vision，多模态请求才触发）。
- **先测了 ① 的前提，结论是 ① 不必做（2026-12-06）**：同一 prompt（545 tok，greedy 96）在
  `--kv-dtype int8` 与默认 bf16 下，decode **43.4 vs 43.2 tok/s**（无差别），prefill **684 vs 756
  tok/s（−9%）**。也就是说 V100 这个尺寸上 decode 不是 KV 带宽题：每步要读的是 10.9 GiB 权重
  （43.4 tok/s = 23 ms/step ≈ 474 GB/s 有效带宽，约为 V100 可及 800 GB/s 的 60%），KV 从 bf16 压到
  int8 省下的那点流量在总时间里看不出来，反而给 prefill 加了反量化开销。**所以「INT8/TC 解码
  attention」对 tg 的收益接近零，v100xN 的 `int8_tc_volta` 不建议先搬**；tg 的 23 ms vs 13.6 ms
  （纯流式）差距在 gguf 权重 vec 解码 kernel 的取数与占用率上，属于 kernel 级重写，不是 attention。
- 调整后顺序：①' **gguf vec 解码 kernel 的带宽效率**（IQ3_S/PTQ1_0，t=1；先量单层 matvec 的实测
  GB/s 对标 800，再决定是否重写取数），② flash prefill，③ vision attention。
- **①' 核查完成（2026-12-06）：不建议重写取数。** 源码上看，vec 乘积的行寻址已经是合并的：
  `ggml_bridge_vec.cuh:838-842` 的 `lane_offset = (lane / kPerBlock) * kBlockBytes`、`sub = lane %
  kPerBlock`（IQ3_S：`kPerBlock = 8`、`kBlockBytes = 110`）⇒ 一个 warp 覆盖 4 个连续块（440 B
  连续），每个 lane 在自己的块内读固定的 q/qh/signs/scale 四段，全部落在同一行的 128 B 行内。
  474 GB/s 的缺口因此不在取数模式，而在 IQ3_S 的 **slice 解码本身**：`Decoder<IQ3_S>::decode`
  每个 32 值 slice 要做 8 次 grid 查表（`iq3s_grid`，常驻 L1）+ 符号扩展 + `sc` 折半取半字节，再
  加 4 次 dp4a。也就是指令受限，不是带宽受限；改它属于换算法（重排 grid / 换编码），风险高、
  收益不确定，且**本机无法验证**（见下）。
- **② flash prefill 核查（2026-12-06）：不是能力缺口，不能盲搬。** 上游 sm70 的 prefill attention
  （`causal_cache/sm70/prompt.cu`，661 行，比 v100xN 的 471 行更大）**已经在用 Volta tensor core**：
  `prompt.cu:378` 起走 `sm70_attention::attend_tile`，其内部是 `small_t_common.cuh:40-52` 的 `hmma()`，
  即 `mma.sync.aligned.m8n8k4.row.{row,col}.f32.f16.f16.f32`；并按 Turing 形状分支、覆盖
  int8_g64/nvfp4/e8_root/fp8 全部 KV 编解码、位置切分与 `beyond_bits` 溢出标记。v100xN 的
  `gqa_attention_prefill_volta.cuh` 用同一族指令（经 `ops/common/volta_mma.cuh`），差异在
  **tiling / flash 调度**（每 CTA 的 query 行数、K 分块与 softmax 重标定粒度），不是指令集。
  所以 ② 应先量上游在 2K/4K/8K prompt 下的 pp（`ninfer-serve` 一条请求即可）；若明显低于 v100xN
  量级再按 tiling 移植，否则只是换一套等价实现——盲搬 471 行要把已验证的 KV 编解码、mask、位置
  切分全部重写，风险远大于收益。
- **② 结论：量完即关闭（2026-12-06）。** `ninfer-serve` 一条请求一个长度、每次都带唯一前缀
  （避免命中 prefix cache，日志 `cache 0 (0.0%)` 确认）：

  | prompt | prefill | TTFT |
  |---:|---:|---:|
  | 2,066 tok | 887.6 tok/s | 2.3 s |
  | 4,106 tok | 928.7 tok/s | 4.4 s |
  | 8,186 tok | 907.4 tok/s | 9.0 s |

  配上前面的 545 tok → 756、868 tok → 785，曲线在 2K 之后**升到 ~900–930 并持平**：注意力随上下文
  变长没有拖累 prefill（若 sm70 prefill attention 落后，8K 处必然掉下来）。900 tok/s 对应
  2·900·27e9 ≈ **48.6 TFLOPS ≈ V100 FP16 峰值的 43%**，与 S2.1 里 cuBLAS 的 42.5 TFLOPS 一致
  ⇒ **prefill 的瓶颈是 GEMM，不是 attention**。所以 v100xN 的 flash tiling 在这条数据上没有可争的
  空间，② 关闭，不移植。
- **③ vision attention：核查两遍后确认不是缺口（2026-12-06 二次更正）。** 第一遍说“走 `dense/context`”
  是错的（`vision.cpp:385` 调 `ops::packed_softmax_attention`）；第二遍说“v100xN 是 mma 版、上游没用
  tensor core”也是错的。实际是：
  - 上游 `dense/packed/kernel.cuh` 已是**分块 flash**：`packed_attention_prepare_tiles_kernel` 建 tile 表，
    `packed_attention_flash_kernel` 以 Br 行 query tile 为一 CTA、按 Bc 个 key 分块做在线 softmax；
  - v100xN `bidirectional_gqa_attention_volta.cuh` 里 **`mma.sync` 出现 0 次**：一线程负责
    (q_head, d, token)，`warp_sum<32>` 做 Q·K，按 KV split 出 partial_acc/m/l 再 reduce，是标量流式
    实现（其注释自称是为 tensor-core launcher 配套的 split/reduce 契约）。
  ⇒ 上游已是 flash + query-tile 并行，v100xN 那版没有指令级优势：**③ 没有可取（移植）的实现**。
  但要注意这**不等于视觉没有头 room**——上游 `dense/packed/kernel.cuh` 的 QK 与 PV 都走
  `mma_bf16` / `attention_pv_mma`，在 70 构建里落到 `pre_sm80::mma_m16n8k16`（emulation）。把
  `hmma m8n8k4` 写进那个 tile 是**新工作、不是移植**，收益见下两条的实测。
- **③ 的占比量出来了（2026-12-06，`--vision` + 同一句问题，1024×1024 PNG）：**

  | 请求 | prompt | TTFT | total |
  |---|---:|---:|---:|
  | 纯文本 | 60 | 155 ms | 505 ms |
  | + 1 张图 | 1,086 | 2.3 s | 2.6 s |
  | + 1 张图（第二次） | 1,089 | 2.1 s | 2.5 s |

  图片折 1,026 个 token，按 860 tok/s 的 prefill 只值 ~1.2 s，而 TTFT 多了 2.15 s ⇒ **视觉塔本身约
  0.9–1.0 s，占这张图请求的 ~35–40%**，远超 5% 的门槛；第二次请求只快 0.2 s，说明不是权重装载主导。
- **注意力在那一秒里占多少：量了，比估计小一个数量级（2026-12-06）。** 上面按 FLOP 比（4n²d 对
  8nd²）估的是 20–30%、每图 0.2–0.3 s。用 `ninfer_packed_softmax_attention_bench --entry packed`
  直接量这个算子——它固定 16 heads × head_dim 72（即 d_model 1152），一次调用就是一层：

  | tokens | 一层耗时 | 达到的算力 | 占 FMA 峰值 | 占 TC 峰值 |
  |---:|---:|---:|---:|---:|
  | 256 | 229 µs | 1.32 TFLOP/s | 8% | 0.6% |
  | 1,024 | 1.875 ms | 2.58 | 16% | 1.2% |
  | 2,048 | 7.35 ms | 2.63 | 17% | 1.3% |
  | 4,096 | 22.1 ms | 3.49 | 22% | 1.7% |

  一张 1024×1024 图折 1,026 token ⇒ 每层 ~1.9 ms，27 层量级约 **50 ms**，而视觉塔是 0.9–1.0 s
  ⇒ 注意力只占 **~5%**，不是 20–30%（FLOP 比高估了它，因为 4n²d 那一段在这条 d 上并不主导）。
  **这一句作废，理由见本段末。**
  再往里看：该 kernel 只跑到 FMA 峰值的 8–22%，说明主要时间不在乘积上（emulation 的指令上限约
  12.5 TFLOP/s，实测 2.6–3.5，乘积约占两三成），其余是 ldmatrix 的 emulation 与 softmax 搬运。
  ⇒ 当时据此判"不做"。**这个判断后来被推翻（2026-12-06 夜）：上面把 attention 的 n 当成了 token
  数，实际是 patches = tokens × spatial_merge_size²（默认 4 倍），1024² 图是 4,080 patches 而不是
  1,026 ⇒ 注意力占视觉塔 59%（2048² 图 89%）。把 m8n8k4 写进那个 tile 的结果是视觉塔 2.0–3.4×，
  见 **S8**。
- **① 的最终核查（2026-12-06）：上游本来就是 TC 路线，不用移植。** 上游有专门的
  `int8/small_t_sm70.cuh`（479 行，配套 `small_t_sm70_launch.cuh` 79 行）：注释写明 INT8 家族缓存
  （int8 / rk8v4 / rk4v4 / rk4v4-e8 / rk2v4-e8）在 sm_70 上「解码成 FP16 后进 Volta 的乘加」
  （`int8x4_to_f16x2` → `sm70/small_t_common.cuh` 的 `hmma`，即 `mma.sync.m8n8k4`），并且已经是
  split-KV。所以 v100xN 的 `gqa_attention_decode_i8_tc_volta.cuh`(725) 是同一思路的平行实现，
  **不是缺口**；这也解释了为什么开 int8 KV 实测不涨（解码开销换来同样走 TC 的乘积）。
- 至此 S4 三项全部核查完毕：① INT8 KV 解码无收益、①' 缺口在 slice 解码指令（已记为待办）、
  ② prefill 由 GEMM 决定、③ vision 没有可搬的实现（但新写 hmma 有收益，见 S8）。
  **S2/S3/S4/S6 的可移植项已经清空**（S6 见下：TP 上游已有且更完整、QPN 无产物可受益）；真正拿回
  了提速的是 S5 的 MoE（见下），decode 40% 的结论则已收口在 §"decode 的 40%：第二轮"。
- 工具说明（2026-12-06 更新）：`ninfer_benches.exe` 在本机已能直接跑（早先那次
  `error while loading shared libraries` 是还没补 UCRT 前转 DLL 时的现象，现已不是限制）；
  算子级量测命令：
  `cmake -S . -B build ... -DNINFER_BUILD_BENCHMARKS=ON` 然后
  `build\bench\ninfer_benches.exe ninfer_gguf_linear_bench --format iq3_s --tokens 1,8,64,545`
  （自带 256 MiB L2 驱逐，直接打印 GB/s）；MoE 用 `ninfer_sparse_moe_bench`。
- 退出条件：16K/64K 下 tg 增益可测且不改变输出 ID（greedy）；显存不增加 > 128 MiB。

### S5 MoE / 小算子（3–5 人日）

- 退出条件：qwen4-35b-a3b 专家驻留主机时 pp/tg 增益可测；argmax/hadamard 与上游实现逐位一致。
- **argmax / hadamard：无可搬，天然一致（2026-12-06）。** `hadamard_transform.cuh` 与
  `hadamard_producers.cuh` 在 v100xN 里**不存在**；`argmax.cuh` 两边都有，但 **v100xN 那版是旧的**
  （只吃 BF16、自带一个 `argmax_kernel`、`#ifdef NINFER_VOLTA_BUILD` 才 include `cuda/atomic`），
  上游版更新（BF16+FP32、PDL、面向 248077/131072 词表的 tuned route）。两者都**没有
  `__CUDA_ARCH__` 分支**，所以 sm_70 跑的与 sm80+ 是同一份实现 ⇒ 与上游逐位一致这个条件**自动成立**，
  不需要移植任何东西。S5 至此三项全部收口。
- **核查（2026-12-06）：这是本次唯一真有代码缺口的阶段。** `src/ops/sparse_moe/` 里 `sm70`/`Volta`
  零命中——sm_70 上跑的是同一批 `m16n8k16` 内核，被 `ops/common/sm70_emulation.cuh` 展开成
  shuffle+FMA 形式。用 `ninfer_sparse_moe_bench`（q4-q5、cold、graph replay、同一台 V100）量这个展开：
  权重只读一遍（30 GB/s = 峰值的 3%），时间全花在指令上。

  | T | 现路线 | 逻辑 TFLOP/s | 说明 |
  |---:|---:|---:|---|
  | 512 | 15,664 µs | 1.89 | 12% 的 15.7 TFLOPS FMA 峰值 |
  | 1024 | 17,194 | 3.43 | 列 tile 刚好填满 |
  | 2048 | 27,007 | 4.37 | — |

  ⇒ **是算力受限，不是带宽题**，与 decode 那个 40%（`vec` 内核 slice 解码指令受限、但权重读只到
  60% 带宽）方向相反，这里带宽只用了 3%。
- **移植（2026-12-06 完成，S5 的第一件）：v100xN 的三个 weight-stationary 标量内核。**
  router / q4 gate_up / qx down（Q5、Q6）落在 `sparse_moe_prefill_kernels.cu` 的 Volta 段，复用上游
  的 scan/index/route_job/reduce 脚手架（同一份 `route_job_*` 设备端作业表，per-expert 工作不需要
  host 同步）。三处差异全部由这张卡决定：列 tile 就是 route job 的宽度（宽 tile 接缝从 768 挪到
  2048，见下表）、激活按 float 奇数步长上台（成对读在任何对齐下都会撞 bank）、alpha 仍由 reduce 施加。
  delivery 表也接进来了：`Indirect` 下每个 expert 的平面只放自己的行，**行基址必须是 0**，否则常驻与
  流式两条路径不再逐位一致——`ninfer_sparse_moe_streaming_test` 正是这个契约（第一版直接
  `cudaErrorIllegalAddress`，就是把 resident 的 `expert * rows` 偏移带进了 delivered 表）。

  | T | 现路线 | Volta 标量 | 增益 | 逻辑 TFLOP/s |
  |---:|---:|---:|---:|---:|
  | 64 | 8,324 µs | 4,806 µs | **1.73×** | 0.44 → 0.77 |
  | 256 | 13,155 | 6,695 | **1.97×** | 1.12 → 2.21 |
  | 512 | 15,664 | 7,901 | **1.98×** | 1.89 → 3.74 |
  | 1024 | 17,194 | 10,494 | **1.64×** | 3.43 → 5.63 |
  | 2048 | 27,007 | 16,278 | **1.66×** | 4.37 → 7.26 |
  | 4096 | 50,051 | 30,321 | **1.65×** | 4.72 → 7.79 |

  峰值 7.79 TFLOP/s = 这张卡 FMA 峰值的 **50%**：标量扫掠每个 FMA 要一次共享内存读（权重是广播，
  激活是按列分散读），LDS 与 FMA 同速率就是 50% 天花板。宽 tile 接缝同二进制实测：T=1024 上
  32 列 10,478 µs 对 64 列 12,298（32 列快 15%），T=2048 上 32 列 18,737 对 64 列 16,282（64 列快
  13%）⇒ 接缝放 2048 是对的。正确性：`ctest -R sparse_moe` **7/7 通过**（oracle 的 max_abs 界、
  常驻/流式逐位一致、shares、candidates、wide、route-network）。
- **① 窄 tile：实现了、量到为负、已撤（2026-12-06）。** T≤512 时每个 expert 只有约 16 列
  （T=64 约 3 列），32 列 tile 一半以上是零填充，所以把 BN=8/16 做出来了：`VoltaLane<BN>` 让
  2/4 个 lane 合读一列、K 对半切、收尾一次 `shfl_xor` 归约。同二进制交替 A/B（每点 20 次采样，
  正反各两轮）：

  | T | 每 expert 列数 | BN=16 | BN=32 | 结论 |
  |---:|---:|---:|---:|---|
  | 64 | ~2 | 3,548 µs | 3,549 | 打平 |
  | 256 | ~8 | 6,861 | 6,271 | 32 快 9% |
  | 512 | ~16 | 9,634 | 7,816 | **32 快 23%** |

  （首轮 A/B 是在这台机器被别处占用时跑的，量到「T=64 BN=16 快 4.6%、T=512 快 17%」；空闲时重测
  后两处分别是**打平**与 **23% 反向**——所以只有交替、同时段、多轮的数字才用，冷启动那一发不能算。）

  原因不是 FMA：**这条路线是「每 job 的权重重解码」受限**。一个 job 的 32 行 × 2048 权重要解码一遍，
  而只有 16 列时每个权重只被用 16 次，解码与乘积同量级；把 tile 收窄省下的是零填充的 FMA，换来的却是
  偏斜分布下更多 job（同一 expert 的权重被再解码一次），净亏。**窄 tile 因此整体回退**，判据仍是
  «提到 5% 以下算噪声» ——T=64 那 4.6% 不值得多两条路线和一次工作区改动。
  顺带记一个坑：`sparse_moe_prefill.h:119` 的 `max_route_jobs = assignments / 32 + 256` 把「最窄列宽」
  写死在 32 上，**任何 <32 的 tile 都会让 scan 写越 route job 表**（T≥1024 时 `cudaErrorIllegalAddress`
  就是这么来的）；改列宽必须同步改这里。
- **② 真 tensor core：qwen4 的产物到手后，落点不在 `sparse_moe`，而在 `gguf::moe_matrix_kernel`。**
  qwen4-35B-A3B 的产物是 gguf 块格式（gate/up 为 IQ1_S 或 IQ1_M，down 为 IQ2_XXS/Q5_K），走的是
  `gguf::moe_matrix_product` / `moe_vector_product`，**完全不经过本节的三个标量内核**——nsys 在
  prefill 里一次都没出现 `sparse_moe_prefill_*`。而 `moe_matrix_kernel` 本身**已经是** TC 形态：
  `mma.m8n8k4.row.col.f32.f16.f16.f32`，每 lane 把自己的行解码成 A fragment，权重不过共享内存。
  所以「把解码改成 TC 友好形态」这件事在 sm_70 上只差**一个类型**：IQ1_M。
  IQ1_M 的 routed 专家在 sm_70 上被判成「无矩阵内核」，只能走 `vec::moe_kernel`——prefill 里
  96.5 ms / 16 次（6.03 ms 一次），是 MoE 最大的单项（240 ms 里的四成）。补上之后（`a12d3bcf`）：

  | 形状（qwen4：k 2048/512，256 专家，top-8） | 矩阵 | 向量 | 增益 |
  |---|---:|---:|---:|
  | gate_up T=512 | 2,530 µs | 3,186 | 1.26× |
  | down T=512 | 701 | 4,051 | **5.78×** |
  | gate_up T=2048 | 2,653 | 11,812 | **4.45×** |
  | down T=2048 | 1,239 | 15,131 | **12.21×** |

  端到端（同一产物、同一二进制 `--iq1m-experts matrix|vector`）：923 token prompt 的 prefill
  **1.98k → 2.17k tok/s（+9.6%）**；423 token 的 prompt **不变**，因为 gate/up 的门槛是
  「每专家 16 行以上」（`iq1m_moe_matrix_pays`，4090 上标定），423×8 pairs 摊到 256 专家只有 13 行。
  本卡实测 gate_up 的交叉点在 **10 行左右**（T=384 首次反超，1.12×），所以那个门槛对 V100 略保守，
  但 T=384 的余量只有 12%，没有为它加架构分支。decode 不动：它的调用按设计走向量（≤8 列的
  exact fixed-point 契约）。
  顺带修掉一个潜伏的错误：`slice_value` 没有 IQ1_M 分支，落到通用的 `f[0] * c`，而 IQ1_M 每块有
  **两个乘子**（四个 word 一组、共两组），后半 slice 会读前半的乘子。之前没有任何路径走到它
  （`kSliceDequantize` 排除 IQ1_M），新路线正好是第一个。两条路线的对照：rms **3.8e-3**、max
  2.8e-2，比同路线的 IQ1_S（6.0e-3）还紧；`test_gguf_moe_iq1m` 也不再在 sm_70 上跳过——它的
  矩阵 oracle 换成该路线真正乘的 FP16 plane（`Activation::Fp16`：一列一个指数、一次舍入），
  精确权重下的界按 FP16 给（1e-3 / 4e-3，即 2^-11 量级），实测 2.1e-4 / 1.1e-3。
- **③ 端到端：qwen4 产物已到手，S7 的那一行可以补了。** qwen4-35B-A3B 有两个文件：模型
  `Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer`（10.09 GiB）与它的 **n-gram table**
  `...-ngram-table-IQ4_NL-...`（10.73 GiB，全 IQ4_NL 编码，`--ngram-table` 配对用）。同一二进制实测：

  | prompt | table | prefill | decode | MTP 接受率 |
  |---|---|---:|---:|---:|
  | 16 token | 开 | 137–138 tok/s | 143–144 | 71.2% |
  | 16 token | 关 | 142–144 | 144–147 | 72.3% |
  | 923 token | 开 | **2.17k** | 130–133 | **68.8%** |
  | 923 token | 关 | 2.19k | **97–99** | **30.0%** |

  即：**table 的价值在 decode 的长程接受率**（923 token 上 30% → 68.8%，decode +33%），短 prompt
  上它只是净装载开销（prefill −4%，decode 打平）。短 prompt 的 143 tok/s 是**每层固定成本**主导
  （423 token 已有 1.30k ⇒ 固定约 104 ms / 40 层），与 MoE 的算术量无关，所以本节的 MoE 改动
  对它无影响——那是另一条线（每层固定 launch 与权重解码），不在这里冒充收益。

### S6 TP / QPN（按需，3–6 人日）→ **核查后无移植项，只补了测试（2026-12-06）**

清单原列六项（`ops/common/allreduce.cu`、`ops/kernel/allreduce.cuh`、`nvfp4_prepack_qpn_sm70`、
`*_volta_qpn_gemm`、`quant_engine`、`core/pdl.cuh`）。逐项核查：

- **TP：上游已有，且比 v100xN 更完整，不需要搬。** v100xN 的 allreduce 是
  `ops/common/allreduce.cu`（1,428 行）+ `ops/kernel/allreduce.cuh`（632）+ `launcher/allreduce.cu`
  （364）；上游对应的是 **`src/core/tensor_parallel.cu`（2,486 行）**，对外是
  `TensorParallelExchange`（`publish` / `reduce` / `complete`，`Host` / `PeerRead` / `PeerWrite`
  三种传输，`Words` / `Whole` / `Scatter` / `ScatterFlags` 四种形式，两个 slot 轮换，pieces 走 side
  stream，rounded partials 有 bf16/int8 两种）。**它没有 `__CUDA_ARCH__` 分支**，sm_70 上直接可用。
- **QPN：v100xN 独有（41 个文件），但 V100 上没有产物能为它提供收益。** QPN = quadpair-split-N，
  `sm_70 only`，是**极瘦形状（t 1–8）**的专用 tile，三个兄弟分别吃 nvfp4 / fp8 / bf16 权重
  （`nvfp4_volta_qpn_gemm.cu`、`fp8_volta_qpn_gemm.cu`、`bf16_volta_qpn.cu`，共 585 行）。
  本机手上的产物一个都不是 nvfp4/fp8（27B 是 IQ3_S+bf16，qwen4 是 IQ1_S/IQ1_M/IQ2_XXS/Q4_K/Q5_K，
  Bonsai 是 PTQ1_0）；`bf16_volta_qpn` 虽对所有产物可用，但 bf16 权重只占 qwen4 的 **9%**
  （0.94 / 10.09 GiB），而 decode 本身是**带宽受限**（27B：23 ms/step 读 10.9 GiB ≈ 474 GB/s），
  GEMM 效率不是那一步的瓶颈。按「不提速不进树」的判据，**不搬**。
- **PDL：不必移植**（`core/pdl.cuh` 只在 120a 上有效，sm_70 上 `pdl::launch_arch` 退化为普通启动）。
- **`--volta-fast-decode`：评估后不移植（2026-12-07）。** 该开关在 v100xN 里的语义是「QUASAR SM70
  packed NVFP4 的 FP32 epilogue + packed MTP W8 归约」，并且**硬依赖 QUASAR 产物**（`bindings.cpp`
  直接 `throw "volta_fast_decode requires QUASAR SM70 TP1/TP2/TP4 PP1"`）。实现落点全部是 NVFP4/QPN
  路径（`nvfp4_volta_qpn_gemm.cu`、`nvfp4_linear_swiglu_qpn_split.cu`、`nvfp4_gdn_input_sm70.cu`、
  `w8_prepack_sm70.cu` 的 `w8_dflash_projection`）。本机三模型的产物是 IQ3_S/PTQ1_0/IQ1_S 等 gguf
  块格式，一个 NVFP4/FP8 都没有 ⇒ 开关在本机**永远无法触发**；即便有产物，它也「may change logits,
  acceptance and output」，与 §11「不在默认路径上启用任何允许改变输出的数值 profile」冲突。
  v100xN 文档里 TP2 DFlash 122.65 → 168.15 tok/s 的数字是 long-attention + fast-decode **两者叠加**
  在 NVFP4 QUASAR 双卡上的结果，不可迁移到本机单卡 gguf 形态。判据仍是「不提速不进树」——此处是
  「无产物可提速 + 质量换速度」，**不移植、不加开关**。
- **多卡无法实机：把测试修到能在单卡上模拟，并跑通了。** `ninfer_multi_gpu_test` 原本在这台机器上
  永远是红的，两处都是**测试自己的问题**，与交换无关：
  1. 它按 `cudaGetDeviceCount` 把 rank 摊到所有卡上，于是摊到了机器里那张 **GTX 950（compute 5.2）**，
     `cudaErrorNoKernelImageForDevice` 把所有多卡用例带崩。改成**只摊到本镜像有代码的卡**
     （compute ≥ 7.0）——一张卡照样能跑每个 rank 数、每种传输与形式，这正是多卡工作在这里的模拟方式。
  2. `peer preflight` 伪造 sysfs 树，设备目录名是 **PCI 地址（带冒号）**，Windows 不允许路径里有冒号。
     探测本身只在 Linux 读那棵树，所以在 Windows 上**跳过并说明原因**。

  修完后单张 V100 上的实测（`ninfer_multi_gpu_test`，2m27s 全绿）：

  | 项 | 结果 |
  |---|---|
  | 2 ranks / 4 ranks（同一张卡模拟） | 每个 rank 数、每种传输、每种形式、每种 sum 全过 |
  | Host 传输 | whole 336 KiB **146.0 µs**、scatter 1.25 MiB 384.0 µs |
  | PeerRead | whole 1.25 MiB **18.8 µs**（bf16 partials 24.9、int8 26.6） |
  | PeerWrite | whole 1 MiB 22.8 µs、scatter 1.25 MiB 28.0 µs；rows 由 copy engine 或 kernel store |
  | 其它 | reduce-scatter、跨 inbox 的 PeerWrite rows、rounded partials、启动期 route 测量 |
  | stage plan / tensor split / kv pool / stage link | 全过 |

  ⇒ **双卡 V100 上引擎会选 PeerRead**（1.25 MiB 18.8 µs 对 host 146 µs），这正是启动期测量在
  sm_70 上会得出的结论，现在有了一条可复现的单卡证据。提交 `442ae12c`。

### S7 三模型回归与文档（2 人日）→ **完成（2026-12-06）**

- 对照表已进 `docs/performance/tesla-v100-2026-10.md` 的新节（历史数字未改）。协议：每格一个冷进程
  （新权重、无前缀复用）、greedy、thinking off、`--max-new 128`、4,032 / 32,496 / 84,961 token 的
  文档加一个摘要问题，每格两轮，两轮差 ≤1%。二进制 `f203a870`（工作区里另有未提交的
  `NINFER_VEC_STATS` 探针，全部运行都没有设该环境变量）。
- decode（tok/s，括号为对无投机的倍数）：

  | 模型, KV, 投机 | 4K | 32K | 85K |
  |---|---:|---:|---:|
  | Qwen3.8-27B IQ3_S, `rk4v4`, 无 | 43.2 | 41.1 | 38.2 |
  | Qwen3.8-27B IQ3_S, `rk4v4`, MTP 3 | 80.1 (1.85×) | 70.2 (1.71×) | 46.2 (1.21×) |
  | Qwen3.8-27B IQ3_S, `rk4v4`, DFlash2 5 | 65.6 (1.52×) | — | — |
  | Qwen4-35B-A3B IQ1_S, `rk8v4`, 无 | 98.0 | 95.8 | 94.7 |
  | Qwen4-35B-A3B IQ1_S, `rk8v4`, MTP 3 | 125.3 (1.28×) | 135.6 (1.42×) | 112.0 (1.18×) |
  | Ternary Bonsai 2.5 27B | — | — | — |

- **MTP 的收益就是接受率，随深度掉**：27B 71.1 / 66.1 / 41.1% ⇒ 1.85× / 1.71× / 1.21×；qwen4 中段
  最高（54.2% @32K ⇒ 1.42×），85K 上两家都回落到 1.2× 量级（接受率 40.9% / 41.1%）。
- **深度对 dense 是 −12%（43.2→38.2），对 MoE 只有 −3%（98.0→94.7）**：decode 每步要读的 27B KV 从
  96 KiB 涨到 1.45 GiB，而 qwen4 的从 44 MiB 到 674 MiB，相对 10.9 GiB / 8.65 GiB 权重几乎不计。
- 移植没有动 attention、dense GEMM 与 KV 路径，所以这张表是**回归基线**而不是增益声明：它证明
  `032ef9f2`（routed prefill）与 `a12d3bcf`（IQ1_M 的 routed experts）在端到端请求上既没退化也没
  改变输出路线。plain-decode 的 `rk8v4` 对照读 43.0 对 `rk4v4` 的 43.2，和文档里 `int8` 的旧结论一致。
- 两处空格是产物/显存事实，不是漏测：
  - **27B DFlash2 只有 4K 一格**：drafter 驻留后权重 13.4 GiB，runtime 只剩 1.37 GiB；8,192 的预留
    要 1.44 GiB（7,168 起得来、8,192 起不来），32K 要 2.02 GiB。容量表里 32,768 那一格是 Linux 主机
    测的，WDDM 不占那份。
  - **Bonsai 2.5 27B 在本 build 载不出来**：`weight/000194: unknown tensor format: t5_g128_fp16`
    （JGamboa T5 repack，`src/artifact/formats.cpp:71` 抛错，格式表里只有 `t2_g128_fp16`）。
    不为它写解码器是 §11 的既定决定，所以计划里的第三模型没有可跑产物，三行留空——不换 2B 产物、
    也不换模型。
  - qwen4 的产物没带 drafter（`--spec dflash2` 报 "needs an artifact converted with its drafter"），
    只有 MTP；27B 的产物 MTP 与 DFlash2 都带。

### 已试并回退：vec 内核的 CTA 并发（2026-12-06）

第一个假设是窄矩阵（q/k/v/o 的 5120/6144 行）CTA 数不足，于是给
`ggml_bridge_vec.cuh` 的 `kVecWarps` 加了 `NINFER_VEC_WARPS` 宏与同名 CMake 缓存变量，用 4→2
（CTA 数翻倍）做 A/B，`ninfer_gguf_linear_bench --format iq3_s --tokens 1`：

| 形状 | 4 warp（基线） | 2 warp | 变化 |
|---|---:|---:|---:|
| linear 6144x5120 | 366.7 GB/s | 338.5 | −8% |
| linear 5120x6144 | 388.2 GB/s | 347.4 | −10% |
| linear 5120x17408 | 566.7 GB/s | 492.1 | −13% |

**全部变慢，改动已回退**（`src/ops/CMakeLists.txt`、`ggml_bridge_vec.cuh` 恢复原状）。结论：窄形状
的短板**不是 CTA 数**——按 8 行/CTA 算 6144 行已产生 768 个 CTA，对 80 个 SM 足够；变慢说明每个 CTA
的流式效率更依赖 warp 数（更多 warp 带来更好的合并与预取）。下一个假设应按「每次 launch 的固定成本
与每 CTA 的行数」查：单次 launch 已只有 37–40 µs，且每 token 有 ~384 次这样的 launch，**减少 launch
次数（把同层多个投影并成一次，上游 `VecJobs` 已支持最多 4 个产品）比提高单次效率更可能见效**。

### 待办（移植全部完成后再动）：decode 的 40% 去哪了

**已量到的事实（2026-12-06，GSQ-RCO IQ3_S，单卡 V100，context 545）：**

- decode **43.4 tok/s** ⇒ 每步 **23 ms**；每步要读 **10.9 GiB** 权重 ⇒ 有效带宽 **约 474 GB/s**；
- 这张 V100-SXM2 可及带宽约 **800 GB/s** ⇒ 只跑到 **60%**，**40% 的时间花在 slice 解码的指令上**，
  不是花在等内存上（IQ3_S 每 32 值 slice：8 次 `iq3s_grid` 查表 + 符号扩展 + scale 半字节抽取，
  再 4 次 dp4a；见 `Decoder<GGML_TYPE_IQ3_S>`，`ggml_bridge_vec.cuh:733-753`）。
- 检索路径本身没有问题：`vec_rows` 的 `lane_offset = (lane / kPerBlock) * kBlockBytes`、
  `sub = lane % kPerBlock` 让一个 warp 覆盖 4 个连续块（440 B 连续），取数已合并。
- 对照实验：`--kv-dtype int8` 对 decode 无影响（43.4 vs 43.2），印证瓶颈不在 KV 带宽。

**这一步留到移植（S4 的 ② flash prefill、③ vision attention）之后再做**，候选方向按顺序：
① 减少每 slice 的查表次数（IQ3_S 的 grid 是 512 words，能否用更少 L1 次数的位运算替代）；
② 提高访存与 dp4a 的重叠（当前每 lane 串行 8 个 slice，占用率/ILP 可能不足）；
③ 换 SASS 级方案（`__ldg` + `prmt` 解包，减少移位链）。

**分形状实测（用户终端，`ninfer_benches ninfer_gguf_linear_bench --format iq3_s --tokens 1,8,64,545`，
2026-12-06）**——补强了上面的判断，也暴露两个新问题：

| 形状 | T=1 (vector) | T=8 (vector) | T=64 (matrix) | T=545 (matrix) |
|---|---:|---:|---:|---:|
| swiglu 17408x5120（含 gate+up） | 584.4 GB/s | 214.3 | 78.5 | 16.6 |
| linear 5120x17408 | 566.7 | 186.1 | 88.8 | 17.2 |
| linear 10240x5120 | 478.3 | 247.2 | 88.7 | 16.5 |
| linear 6144x5120 | 366.7 | 216.4 | 76.7 | 16.5 |
| linear 5120x6144 | 388.2 | 235.7 | 80.0 | 17.1 |

- **T=1 的带宽随行数变化 366–584 GB/s**：行数少的形状（6144、5120 行）只有 366–388，说明是
  **CTA 数不足/占用率**问题而非取数问题；端到端 474 GB/s 是这些形状的加权结果。
- **T=8 出现断崖**（186–247 GB/s，比 T=1 还低一半）：T=8 仍走 vector kernel，但每个 warp 的行数
  被打散；这正是 MTP / DFlash2 的验证批次走的宽度，**投机解码在 V100 上的收益会被这一层吃掉**，
  优先级应提到 ② 之前。
- **matrix kernel 在 T=64 只有 23 TFLOPS**（2·64·34816·5120 / 0.976 ms），到 T=545 才 42 TFLOPS
  ⇒ 中窄 prefill 同样欠饱和，和 S2.2 里「小 prompt 由固定项主导」是同一个现象的另一面。
- 注：T≥64 的 GB/s 是「权重字节/时间」，此时是算力受限，低 GB/s 本身不代表浪费。
- ⚠️ **这些 GB/s 含一次 12–17 µs 的提交底噪**，不是内核的带宽；2026-12-06 的第二轮把它们重算过，
  见下一节。跨构建比较也不可靠：2026-12-06 用 4 warp 重建后，linear 形状落在本表「2 warp」那一列
  （492.1、338.5），而 swiglu 仍是 584.4——同一列不是一次 `kVecWarps` 改动能解释的。**只看同一二进制内的 A/B。**

### decode 的 40%：第二轮（2026-12-06，单卡 V100 + Windows/WDDM）

**先修量具。** 一次 kernel 提交在本机有 12–17 µs 的底噪（显示卡是另一张 950，V100 走 WDDM）：
纯 float4 读 1 MB 单次 21.5 µs，**连续 64 次背靠背仍是 12.2 µs/次**，而同样代码读 8 GiB 达 **890 GB/s**——仓库自带的
`tools/hbm_bandwidth_probe.cu` 在同一台卡上给出 advertised 898 / `kernel uint4 read` **893 GB/s
(99.4%)**，文档 §"How these were measured" 里容器上的 856 GB/s 与它们一致。`ninfer_benches` 每个采样点都带着这份底噪，所以窄形状的 GB/s 被系统性低估：

| 形状（T=1，iq3_s） | 测量 | 旧值 GB/s | 去掉底噪后 |
|---|---:|---:|---:|
| linear 1536x5120 | 24.6 µs | 137.5 | 268 |
| linear 6144x5120 | 39.9 | 338.5 | 484 |
| linear 10240x5120 | 52.2 | 431.4 | 494 |
| linear 5120x17408 | 77.8 | 492.1 | 582 |
| swiglu 17408x5120 | 131.1 | 584.4 | 643 |

拟合出来是 `t ≈ 17 µs + bytes/550 GB/s`，同机纯读是 `8.9 µs + bytes/860 GB/s`：**内核侧的差距是
1.5–1.6×**，不是原来以为的 2.5×；端到端 474 GB/s 与这张表自洽。

**每行耗时与字节数无关 ⇒ 窄形状不是字节受限。** 6144 行、K=5120 换格式，每行耗时与每行字节数：
iq1_s 1000 B/5.2 ns、iq3_s 2200/6.5、iq4_xs 2720/6.5、q4_k 2880/6.2、q6_k 4200/10.7。1.0–2.9 KB 的行
宽度几乎不改每行时间，而 GB/s 差 2.4×——单位是「每 slice 的解码工作」。查表型慢于算术型：
IQ3_S 每 32 值要 8 次 512-word grid 查表 + 8 次负号展开 + 8 次 dp4a，q4_k 是纯移位/掩码。

**三个假设都被同一二进制内的 A/B 否掉**（探针都是临时的，量完即撤，不进树）：

1. **每 warp 行数 2→4/8**（`NINFER_VEC_ROWS` 探针，只给 IQ3_S 实例化）：K=5120 持平
   （39.9／39.9／44.0 µs），K=17408 反向 −36%／−64%（77.8→121.9→218.1）。原因已量到：IQ3_S
   T=1 K=5120 的内核 **56 寄存器、2 KB shared、无 spill**（`cuobjdump -res-usage`），9 CTA/SM =
   36 warps 已在位，再加行只抬寄存器压力、同时把 CTA 数减半。与上一轮 4→2 warp 变慢是同一件事的两面。
2. **环内 L2 预取**（每 8 条 lane 一条线，把 `it+N` 的权重线用 `prefetch.global.L2` 提前拉进，
   N=2/4/8/16）：没有一格变快，多数慢 3–8%；且 N=0（关掉）时 K=17408 从 77.8 升到 95.2 µs——热循环
   里多一个运行期分支就够破坏 17 次展开的流水。**已整体回退。**
3. **减少 launch**（上一节的新假设）：端到端 `--no-cuda-graph` 只差 **−6%**（43.3→40.6 tok/s），而
   decode 本就是 captured graph（trace 里有 `CUDA_GRAPH_EVENTS`；kernel 的 graphNodeId 由 graph
   提交），warm-up 的 launch/product 统计（临时探针）**1448/1476 = 1.02**。⇒ 合并 launch 的天花板是这 6%。

**发射能力远远没用满。** 6144×5120 需要约 1.72 M warp 指令（每 lane-slice ≈56 条：8 次 2 字节读凑
14 B、8 次查表、8 次负号展开、16 次 dp4a），80 SM × 4 指令/cycle × 1.4 GHz ⇒ 3.8 µs，实测 39.9 µs，
**发射利用率 ≈10%**。即 SM 九成时间在等：每 warp 只有约一个 slice 的 load 在飞（14 B/lane），36 个
warp 也喂不满 890 GB/s，而加行只会撑爆寄存器、预取补不上（见上）。

**顺带记三个端到端事实**（GSQ-RCO IQ3_S，`ninfer.exe --greedy --max-new 48 --max-context 512`，
基线 43.3 tok/s）：
- `--spec none` **43.6**（+0.7%）⇒ 该产物的 DFlash2 在 V100 上没有收益，投机不是一个可动的旋钮。
- `--no-cuda-graph` **40.6** ⇒ graph 值 2.7 tok/s，已经拿到了。
- 权重构成（读 artifact 目录）：IQ3_S 24.3%、IQ4_XS 20.1%、IQ3_XXS 13.8%、Q4_K 13.1%、Q8_G32 12.6%、
  IQ2_S 5.3%，Q4_G64/Q5_G64 合计 1.6%。⇒ decode 优化的对象就是这几种 gguf 格式的 vec 内核，方向正确，
  但剩下的收益只能从**每 slice 指令数**里挤。

**量抖动先说清楚**：同一份代码在不同时间跑，`linear 6144x5120 T=1` 可以是 36.9 / 39.9 / 41.0 µs
（366.7 / 338.5 / 330.0 GB/s），端到端 39.5–43.7 tok/s。**只有同一批跑出来的相对值可用**，跨构建比较
一律不算数（上一节那张旧表的「2 warp / 4 warp」两列就是这么不可比）。

**下一步的两条候选都被量掉了（2026-12-06 下午）：**

① 「每 lane-slice 读指令 8→4」**不可行**，但天花板已量出。PTX 里一个 sub-block 是 9 条标量读
（`ld.global.u16` 成对 + `u8` + `f16`）；块基址 `rowb + (lane/8)*110` 只在 0/2 上过模 4，qs 又落在
`+2`，**一半 lane 天生 2 字节对齐**，u32/u64/int4 都过不了对齐检查；换成「一个 lane 覆盖 2 个
sub-block」也变不宽（相邻两段同样 2 字节对齐），最多省掉每 slice 一次 `half_at(b)`。临时探针
（`NINFER_VEC_PROBE`，已撤）给出这条路的上限——**只读 qs（4 条读）且完全不做查表/展开**：

| 形状（T=1） | 完整解码 | 9 条读、无查表 | 4 条读、无查表 |
|---|---:|---:|---:|
| linear 6144x5120 | 41.0 µs | 41.0（−0%） | 34.8（−15%） |
| linear 10240x5120 | 52.2 | 48.1（−8%） | 44.0（−16%） |
| linear 5120x17408 | 75.8 | 69.6（−8%） | 62.5（−18%） |
| swiglu 17408x5120 | 137.2 | 117.8（−14%） | 105.5（−23%） |

即：查表+负号展开占 0–14%，那 3 条额外读（qh/sg/sc）占 8–10%，**整包结构收益 15–23%**；而 IQ3_S 的
语义就是 512-entry 码本，查表删不掉，读又无法加宽 ⇒ 可实现的只有一小部分。

② 「t=1 也走 matrix/CUTLASS」**直接否掉**：本表 T=64 那一列（同形状、矩阵路线）只有 76–88 GB/s，
nsys 在 t=55 上测到 `mul_mat_q` 平均 ≈100 GB/s，而向量路线是 484–643 GB/s——差 4–7 倍；且 decode
宽度上矩阵路线还要额外 workspace（真机试时直接 `text/layers/0 verify columns=1: bad allocation`）。

③ **不要再碰**：CTA 数、每 warp 行数、环内预取（两轮四次 A/B 全负），以及**在 5 次展开的热循环里
加任何运行期分支**（本轮预取探针关着也把 K=17408 从 77.8 拉到 95.2 µs）。

**结论**：IQ3_S/IQ3_XXS（占权重 38%）在 V100 上离自己的结构性上限只剩 15–23%，做到极致约
+7% 端到端（43.3 → ~46 tok/s）；剩下的差距是 3.06-bit 码本 + 2 字节对齐这个格式本身的性质，改内核
拿不回来。再往上只能改产物格式，而格式扫描显示 Q4_K 每行只比 IQ3_S 快 5%、却多 31% 字节（不划算），
Q8_G32/BF16 更贵。**这条线建议到此为止**，除非换卡或换产物。



工作量合计约 **18–30 人日**（不含 S6），其中 S4 的不确定性最大。

### S8 视觉塔 packed attention 的 m8n8k4（追加项，非移植；1 人日）→ **完成（2026-12-06）**

S4③ 的结论"没有可搬的实现"成立，但**新写**是另一件事：上游 `dense/packed/kernel.cuh` 的 QK 与 PV
已经走 `mma_bf16` / `attention_pv_mma`，在 70 构建里是 `pre_sm80::mma_m16n8k16` 的 CUDA core 仿真。
把这两处换成 Volta 自己的 `mma.m8n8k4` 不需要移植任何 v100xN 代码。

- **先纠一个数**：一度判"注意力只占视觉塔 ~5%"，错在把注意力作用的那一维当成 token 数。它作用在
  **patches = tokens × spatial_merge_size²**（本塔默认 4 倍）：1024² 图 = 1,020 token = **4,080
  patches**，2048² 图 = 4,096 token = **16,384 patches**。按 27 层 × 4n²·1152 与 bench 实测的
  3.75 TFLOP/s 折算，注意力占视觉塔 **59%（1024²）/ 89%（2048²）**，确实是那块时间的大头。
- **实现**：`ops/softmax_attention/dense/packed/kernel_sm70.cuh`（新文件）+ `launch.cu` 的 Volta
  分支。tile 表与在线 softmax 沿用上游，只换两处乘积：
  - QK 用 `.row.col`：一个 quad pair 吃 8 个 key，lane 出 8 个维度里的一段，9 步走完 d=72；
  - PV 也用 `.row.col`：B 来自**转置的 V 瓦片**（72 × 36 FP16，行距 36 让一个 warp 读的 8 个维度
    落在不同 bank），lane 出 4 个相邻 key；
  - P 走每个 warp 一份的 smem FP16 tile（行距 40），A 片段直接从那里取；
  - d=72 = 9 步 QK + 3 轮 PV，第三轮的窗口（d 64..71）只有 quad pair 0 有效，其余 pair 照样发射、
    只是不存结果——`mma.sync` 是 warp 一致的，让部分 lane 跳过会把这个 warp 挂死。
- **正确性**：FP64 oracle 6/6 通过（含 S=2、S=3 的分段用例，判据是 `plain_and_packed.cpp` 的
  2.5e-3 相对 L2）。另用独立探针扫了 110 个形状——分段 1..127 key、S=1..4、uniform 长度 16..192
  × tile 16/32/64（含 tile 不整除长度的情形，视觉塔 4,080 patches 配 tile 32 就是这一类）——
  全过，最差 relL2 **1.704e-3**，即 BF16 输出舍入的底噪（同形状的通用内核也是 1.66e-3）；
  分段隔离输入（Q=K=0、V=±4/−3）逐位精确，无跨段泄漏。模型级：1,045 token 的视觉请求、
  greedy 16 token，两种形态前 12 个 token 一致、第 13 个是平局分叉（264 vs 46026），两轮都稳定
  复现；2,048² 的请求（4,117 token）逐位一致。BF16→FP16 在 <65504 上精确，差异只在累加顺序，
  所以这是数值契约内的分叉，不是路线错误。
- **性能**（同一二进制、`NINFER_PACKED_ATTN=g` 退回通用版、交替两轮）：

  | 量 | 通用（m16n8k16 仿真） | sm_70（m8n8k4） | 倍率 |
  |---|---:|---:|---:|
  | 单层 1,024 patches | 1,872.9 µs（2.58 TFLOP/s） | 462.8 µs（10.44） | **4.05×** |
  | 单层 4,096 patches | 23,396 µs（3.30） | 5,287 µs（14.62） | **4.43×** |
  | 视觉塔 1024²（4,080 patches） | 944–956 ms | 476–565 ms | **2.0×** |
  | 视觉塔 2048²（16,384 patches） | 10.0–10.1 s | 2.9 s | **3.4×** |

  2048² 那张图的整条请求从 ~15.4 s 降到 ~8.3 s。算子只到 FP16 峰值（209.5 TFLOP/s）的 5–7%：
  剩下的时间在 softmax 的 exp2 与 smem 搬运，不在乘积上，所以再往上要做的是流水而不是换指令。
- **切分**：Volta 默认走新内核；`NINFER_PACKED_ATTN=g` 退回通用版（A/B 与数值比对用）。其他架构
  不受影响，仍走 `kernel.cuh` 的原生 m16n8k16。
- **四处坑（都已写进代码注释）**：① `mma.sync` 不能发散；② K/V 的 smem 索引要用 tile 内偏移，
  写成全局 key 会越界读；③ 行和 l 在循环里已按 `mask{2,4,8}` 归约过，循环后再归约一次会让输出整
  8 倍偏小；④ PV 的 lane 一次读 4 个 key，闸门要按**这一组**的第一个 key，按 lane 自己的 key 判会
  把"组里只有 3 个在范围内"整组清零——症状是只有 `d % 4 == 3` 那一列偏小、且只在分段（S>1）用例
  上出现（S=1 的用例 key 数正好是 4 的倍数：4 / 256 / 68×2）。

### S9 T5 ternary 的 int8 乘积：Volta 上没有整数张量核，仿真比指令本身贵（追加项，非移植；1 人日）→ **完成（2026-12-07）**

第三节末尾那句"V100 没有整数张量核"说的是 **gguf 块格式**：上游用 dequant→FP16 slab→cuBLAS
绕开它，v100xN 用 CUTLASS 在寄存器内做同一件事（S2.1 实测为负）。T5（`Bonsai 2.5` 的
`t5_g128_fp16`）是另一条路：它本来就设计成 **A8**，权重在 smem 里解成 int8 码字、激活是 int8，
靠 `mma.m16n8k32.s8` 相乘。sm_70 没有这个形状的硬件，所以 `mma_s8` 落到
`sm70::mma_m16n8k32_s8` —— **仿真**，每 warp 32 次 `__shfl_sync` 把 ldmatrix 的片段重排成
dp4a 要的形状，再 32 次 `__dp4a`。

- **起因是一个 4.6 倍的差距**：S7 的表里 27B IQ3_S 的 prefill 是 900 tok/s，而 Bonsai 2.5 只有
  192–216。两者都在同一张卡上，差在乘积的形态。
- **先归因再改**（`mma_s8_probe.cu`，三个寄存器驻留循环、同一 trip count）：

  | 循环 | TMAC/s | MAC/cycle/SM |
  |---|---:|---:|
  | 仿真整套（32 shfl + 32 dp4a） | 13.65 | 111.5 |
  | 只留 32 dp4a | 29.31 | 239.4 |
  | 只留 32 shfl | — | **0.9 shfl/cycle/SM** |

  ⇒ shfl 在 Volta 是 **1/4 发射率**（每 SM 每周期不到 1 条 warp 指令），dp4a 是半发射率。
  dp4a 的峰值 58.6 TOP/s 被仿真压到 **27.3**，而 `t5_a8` 的 prefill GEMM 实测只有 10.3 ——
  重排比乘积本身贵一倍，kernel 再把剩下的折掉一半。
- **实现**：`mma.m16n8k32.s8` 的 C 布局是 lane (g, t) 拥有 `C[g][2t]`、`C[g][2t+1]`、
  `C[g+8][2t]`、`C[g+8][2t+1]`，所以它要的就是 A 的 g / g+8 两行的 32 列和 B 的 2t / 2t+1 两列
  的 32 列。这两样在 smem 里**本来就是这个布局**：码字按 `gemm_word(row, word)` 的 16 字节块
  swizzle（正好也满足 `LDS.128` 的对齐与无冲突），激活按 token 平铺、每 token 8 个 16 字节
  chunk 按 `token & 7` swizzle。于是 `FourWords` + `dp4a_m16n8k32` 直接读它们：八条 16 字节
  加载、A 每 16 行瓦片取一次、B 每 8 token 瓦片取一次，只剩 32 次 dp4a，**shfl 与 ldmatrix 都
  不需要**。
- **数字**（`bench/ops/t5_project_bench.cu`，新增——这条路线此前没有单独的计时，prefill 只能从
  端到端读；冷缓存、中位数）：

  | 量 | 仿真 | 直读 | 倍率 |
  |---|---:|---:|---:|
  | 算子 T=128 | 4.62 TOP/s | 20.67 | **4.47×** |
  | 算子 T=512 | 9.33 | 41.41 | **4.44×** |
  | 算子 T=4096 | 10.34 | 40.54 | **3.92×** |
  | **端到端 prefill 4,032 token** | 215.6 tok/s | **720.6** | **3.34×** |
  | **端到端 prefill 32,496 token** | 208.5 | **639.4** | **3.07×** |
  | **端到端 prefill 63,799 token** | 198.9 | **556.5** | **2.80×** |
  | **端到端 prefill 84,986 token** | 193.0 | **511.8** | **2.65×** |
  | decode（4K / 32K） | 63.2 / 58.6 | 63.2 / 58.8 | 不变 |

  算子到 40.5 TOP/s = 本卡 dp4a 峰值 58.6 的 **69%**；端到端三轮偏差 0.35%。倍数随深度下滑
  （3.34 → 2.65）是因为 attention 在 prefill 里的占比上升、投影的占比下降：4,032 token 时投影
  占 96%，84,986 时约占 70%。85K 的 emu 读数 193.0 与 S7 记的 192.4 吻合，这条正交性是这个
  深度可信的凭据。decode 不动是因为 T ≤ 4 走 dp4a GEMV，本来就没有 shfl。
- **正确性**：`ninfer_linear_t5_test` 46 个用例全过（FP64 oracle 的判据一个字没改），并且两种
  形式在 T=129（含 narrow 64-token 瓦片）与 T=4096 上输出**逐位一致**——int32 累加只差顺序，
  整数加法在这里可结合且不溢出，所以这不是"容差内相同"而是"同一个值"。
- **切分**：Volta 默认走直读；sm_75 起 `mma.s8` 是**一条真指令**，换 32 条 dp4a 会大幅更慢，
  所以那些架构继续走仿真路径（`if constexpr` 根本不编译直读分支）。`NINFER_T5_DP4A`
  可取 `direct` / `emulated`，只作 A/B 与回退用。
- **没做的部分**：只改了 prefill 主路径（`gemm_tall_tile`，T > 64 且 N % 128 == 0）。`small_t_kernel`
  （T ≤ 32，MTP verify 用）与 `gemm_kernel`（T ≤ 64 与 N % 128 != 0）仍是仿真形态。它们的瓶颈
  在带宽而不是发射率，收益要单独量。

#### 附：`--volta-fast-decode` 的判定 —— 不移植

它看起来像一个"多卡提速开关"，实际是 **QUASAR NVFP4 路线上的使能位**，而且整条路线在
ninfer-all 都不存在：

| 阻断 | 证据 |
|---|---|
| 权重 | `qwen3_6_27b/impl/load/bindings.cpp:1021` 硬校验 `volta_fast_decode requires QUASAR SM70 TP1/TP2/TP4 PP1`；QUASAR 是 NVFP4 的 Volta 打包布局，本仓库只有 `route_catalog.cpp` 一句注释提到它，无布局、无产物 |
| 三处消费点的判据 | `use_mtp_candidate_fold` = `tp==4 && max_concurrency==1 && drafts∈{4,5} && mtp && long_attention && fast_decode`；`set_tp4_fast_greedy_mtp_verifier` = 2/4 卡 + k∈{4,5} + long attention + greedy；`prune_tail` = 2/4 卡 + batch 1 + k==4 + long attention + I8 KV |
| 执行器 | 这三个消费点全部挂在**多卡** MTP 路径上：`mtp_forward_decode_batch` 的多设备重载带 `std::span<const Tensor> accepted / attention_column`（`text_context.h:357-367`），ninfer-all 的 `TextContext` 只有单设备签名 |
| 缺失的 API | `use_mtp_candidate_fold`、`set_tp4_fast_greedy_mtp_verifier`、`volta_long_attention`、`gdn_replay_fold_candidate` 在 `src/` 里都是 **0 处**；`src/targets/` 这一层整个不存在（模型族是 qwen3_5 / qwen4_exp / deepseek_v41…，没有 qwen3_6） |
| 本机 | 单卡，三个产物里没有 NVFP4、没有 W8-QPN（S6 已核查） |

源仓库自己的数字也说明它是**合并效应**而不是独立收益：TP2 DFlash7 的 85K 上 122.65 → 168.15
（long + fast 同开），TP4 192.10 → 231.30（同样同开）；文档写明两个选项都会改变输出，并且没有
fast 单独的 A/B。所以把那个 `bool` 搬过来只会得到一个永远为 false 的使能位。

**结论：不做。** 要拿这块的速度，前置是四件整活——QUASAR NVFP4 产物（S6 已判"无产物受益"）、
long attention 的 kernel、qwen3_6 的 target 层、以及多卡 MTP 执行器的三个 API——不是这个开关。

### S10 16 GB V100 上的 Qwen4-35B-A3B：专家/ KV 分层与 prefill 成本结构（2026-12-08）

目标：在一块 16 GB 的 V100-SXM2 上把 35B-A3B 建起来（Q4 级别权重装不进显存），并回答
"活跃专家进显存、其余留内存；KV 历史一部分留内存" 这条路在 ninfer-all 上是否已经存在、
代价多少。结论先说：**两条分层都已经在树里，代价可测；本轮只改了一个默认值。**

本机：Tesla V100-SXM2-16GB（16,384 MiB，900 GB/s HBM2），驱动 572.83，Windows/WDDM，
硬件加速 GPU 调度开。产物 `Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer` +
`Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer`（表中 "Q4" 指 n-gram 表是 IQ4_NL，
文本权重是 UD-IQ1_S：文件 10.85 GB，**载入 8.65 GiB**）。

#### 显存预算（引擎自报，rk8v4 KV）

| 项 | 4K | 32K | 85K |
|---|---:|---:|---:|
| weights | 8.65 GiB | 8.65 GiB | 8.65 GiB |
| workspace peak | 1.80 GiB | 2.71 GiB | 2.71 GiB |
| state | 99 MiB | 357 MiB | 827 MiB |
| KV payload | 31.9 MiB | 255.0 MiB | 661.9 MiB |
| free after startup | 4.06 GiB | 2.89 GiB | 2.40 GiB |

KV 是 **7.97 KiB/token**（rk8v4，2 个 KV head × 256 个值；40 层里 `layer_types` 每 4 层一个
full attention，共 10 个 QSA 层，其余 30 层是 Gated DeltaNet）。即便 85K 也只要
0.65 GiB —— 在这套产物上**不需要把 KV 放到内存**，`--kv-resident all` 就够。真正装不下的是权重：
Q4 级别（IQ4_NL 全量约 18–19 GiB）单卡 16 GB 必然要分层。

#### 专家分层：`--expert-residency host` 已经在树里

同一产物 4K、128 新 token、仅换专家驻留与设备缓存（其余全同）：

| 专家 | 设备专家缓存 | prefill | decode | expert hits |
|---|---:|---:|---:|---:|
| device | — | 2.29k tok/s | 100.3 tok/s | — |
| host | 1920 MiB | 2.19k tok/s | 48.8 tok/s | 3.3% |
| host | 4096 MiB | 2.19k tok/s | 54.5 tok/s | 4.1% |
| host | 6144 MiB | 2.17k tok/s | 68.5 tok/s | 4.7% |

三点要记住：

1. **prefill 几乎不掉**（2.29k → 2.17k，−5%）：超过 8 token 的调用把 miss 拷进设备 staging、
   由 GPU 算（`--expert-misses staged`、`--expert-prefill-buffers 2`），拷贝与计算重叠。
2. **decode 掉一半**，而且是 PCIe 带宽账：8 专家 × 40 层 × 0.7 MiB ≈ 230 MB/token，PCIe 3.0 x16
   的 ~12 GB/s 就是 19 ms/token（实测 48.8 tok/s）。命中率只有 3–5%，所以缓存越大越接近可用。
3. 命中率低不是因为缓存小（6144 MiB = 8720 槽，全库 10,240 个专家），而是 1-token 粒度的路由
   随机性强。**这是下一步最值钱的一块**：profile 引导填充（`--expert-profile`）、
   `--expert-cache-adaptive`、以及跨层共享的替换策略都还没在本机量过。

Windows 上的一个坑：默认 `--expert-host-mib` 受 **GPU 共享内存段 − 4 GiB** 限制（WDDM 把
pinned host 算进那段），所以 18 GiB 的 Q4 权重里大约只有 12 GiB 能 pin，其余按 disk 专家从文件
读（`--expert-mirror` 双盘、`--expert-direct` 都不适用于 Windows）。这条要在真 Q4 产物上再量。

#### KV 分层：`--kv-resident` 可用，`--kv-host-mib` 不行

- `--kv-resident N|all|auto`（Flash-Next / Qwen4）：每个 sparse-attention 层留在设备上的位置数，
  更长的上下文把 KV 留 pinned RAM、GPU 只留它读的块 —— 这条路与平台无关，本机可用。
- `--kv-host-mib`（VMM 的 host tier，把 pinned host 映射进设备地址空间）在帮助里就写明
  **Qwen3.5 family、单卡、Linux**；本机还多一层：WDDM 对
  `CU_MEM_LOCATION_TYPE_HOST` 先报粒度再对 `cuMemCreate` 回 `CUDA_ERROR_INVALID_VALUE`
  （`src/core/vmm.cu` 的 `host_granularity()` 探针就是为此加的），所以这条**在 Windows 上必然缺席**。

#### 本轮的改动：n-gram 行读取的平台默认

`--ngram-io` 在 Windows 上默认从 `buffered` 改成 `mmap`（`NgramTableOptions::io`）。
理由是有据可查的平台差异：`File::read_resident`（page-cache 命中直接拷贝、不进内核队列）
只有 Linux 实现，Windows 上每个 buffered 行都要过内核 + IOCP 队列。32K prompt、同产物、
两轮（第二轮 page cache 已热）：

| `--ngram-io` | prefill | model elapsed | ngram stalls |
|---|---:|---:|---:|
| buffered（冷） | 1.67k | 20.8s | 5,393 ms |
| buffered（热） | 2.07k / 2.09k | 17.0s / 16.9s | 1,597 ms / 1,448 ms |
| mmap（热） | 2.29k / 2.29k | 15.5s / 15.5s | 37.6 ms / 13.1 ms |

4K 上 buffered 冷启也有 941 ms 停顿。85K 上 mmap 仍有 3.1 s（1.9 GB 行随机读，page cache 装不住
11.5 GB 的表），所以长上下文还有 `--ngram-residency ram-hot` 的空间，但它需要 profile
（`ninfer-ngram-profile`），本轮没做。

#### prefill / decode 的成本结构（prefill 与 T 线性，decode 与上下文无关）

同一产物、device 专家、mmap、`--spec none`：

| 深度 | prompt | prefill（扣掉 ngram 停顿） | decode |
|---|---:|---:|---:|
| 4K | 4,044 | 2.35k tok/s | 100.3 |
| 32K | 32,508 | 2.30k tok/s | 97.4 |
| 85K | 85,000 | 2.27k tok/s | 95.3 |

prefill 的 tok/s 在 4K→85K 几乎不动，**说明长上下文的瓶颈不是 attention 的 O(T²)**（sparse
attention 每 query 只取 2048 个 key，indexer 在压缩 4× 的 key 上打分）；decode 在 4K 与 85K 也
几乎一样，**说明也不是 KV 带宽**。成本全在每 token 的稠密工作量上，两块已量：

| 组件 | 实测（每 1024-token chunk） | 折算 85K prefill | 占总 prefill |
|---|---:|---:|---:|
| MoE（`ninfer_gguf_moe_matrix_bench`，IQ1_S 1924.1+741.4 µs/层） | 107 ms | 9.0 s | ~24% |
| GDN（`ninfer_gated_delta_net_bench` 2189 µs/层 × 30 层） | 66 ms | 5.6 s | ~15% |
| n-gram 行（mmap） | ~0 | ~0 | 0（buffered 时 8–28%） |
| attention / indexer / shared expert / norms / hyper-connection | 未单独量 | ~22 s | ~60% |

两块已量的都跑在峰值的 5–15%：MoE 矩阵核在 Volta 上走的是 m8n8k4 FP16（`ggml_bridge_sm70.cuh`），
GDN 的 124.88 MiB 流量只跑到 59.8 GB/s。剩下 60% 没拆开，**下一轮第一件事就是拆它**
（ncu 在本机被 `ERR_NVGPUCTRPERM` 挡住，需要管理员权限给 GPU 计数器；替代方案是在
`src/models/qwen4_exp/executor.cpp` 加一个 env 门控的 cudaEvent 计时探针，不入树）。

decode 侧：CUDA Graph 是命脉（`--no-cuda-graph` 时 100.3 → 55.3 tok/s）；开了图之后
10 ms/token 里有多少是 40 层的小 kernel 延迟、多少是 GDN 的 14.3 µs 状态更新，同样要那支探针。

#### 拆那 60%：探针结果与本轮的第二个改动

`ncu` 在本机被 `ERR_NVGPUCTRPERM` 挡住（Windows 的 GPU 计数器要管理员在 NVIDIA 控制面板放行），
退路是一支 **env 门控的 cudaEvent 探针**：在 `run_segment` 的层循环里给 prep / ple / attn_hc /
mixer / mlp_hc / moe / head 各打一对事件，区间归给"发起它的那个桶"，跨段的间隔单独记
`between`。探针只用于测量，未进树。

4K prompt（UD-IQ1_S，device 专家，`--no-cuda-graph`，1024 chunk）逐趟读数：

| 趟 | mixer | moe | attn_hc | mlp_hc | ple | prep | between |
|---|---:|---:|---:|---:|---:|---:|---:|
| 第 1 趟（1024 token） | 131.9 (42%) | 127.8 (41%) | 4.0 | 3.7 | 30.6 (10%) | 10.4 | 3.3 |
| 第 2 趟（1024 token） | 167.6 (33%) | 130.4 (26%) | 122.8 (24%) | 82.8 (16%) | 1.6 | 0.1 | 1.5 |
| 单 token（decode） | 5.8 (30%) | 8.7 (44%) | 1.8 | 2.0 | 0.2 | 0.1 | 0.7 |

两点结论：

1. **层循环内的 GPU 工作只占 prefill 墙钟的一半左右**（4K：两趟 312 + 507 ms 对 1.8 s；
   32K：只标到两趟 819 ms 对 14.2 s）。剩下的一半在层循环之外 —— 每趟/每块的准备
   （`stage_rows` 的 n-gram 行上载、路由 settle、页表与 KV append），探针没覆盖到那一段。
   这就是 prefill 与 T 线性、而 tok/s 只有 2.3k 的真实原因：**不是 kernel 慢，是每块都有一次
   与 token 数不成比例的固定开销**。
2. 层循环内 steady state 的排序是 **mixer（attention + GDN）> MoE > hyper-connection**，
   第 2 趟起 attn_hc + mlp_hc 合计反而超过 10%（超连接读写在 inp/out 之间反复读写 stack +
   workspace，是下一个值得看的算子）。

由此得到本轮第二个改动：**单卡的 Qwen4 / Flash-Next core 在显存允许时自动把
`--prefill-chunk` 从 1024 抬到 4096**（`qwen4_exp_core.cpp`，判据与已有的 tensor-parallel 抬宽一致：
`free >= workspace/3 + 384 MiB`，不够就保持 1024）。85K、128 新 token、两轮：

| chunk | prefill | decode | workspace | free after startup |
|---|---:|---:|---:|---:|
| 1024 | 2.25k / 2.25k | 94.6 / 94.7 | 2.71 GiB | 2.40 GiB |
| 4096 | 2.79k / 2.78k | 92.8 / 93.4 | 3.55 GiB | 1.63 GiB |

4K：2.30k → 2.89k（+26%），32K：2.29k → 2.87k（+25%），85K：2.25k → 2.78k（+24%）；decode
在 4K/32K 持平，85K 掉 1.8%（页表与 append 的粒度变了，未深究）。显式给 `--prefill-chunk 4096`
在 27B 上也 +14%（891 → 1.02k），但那条路走的是 Qwen3.5 core，本轮的自动抬宽**没有覆盖它**。

**Qwen3.5 core（27B）为什么还没自动抬宽**：它的 `--prefill-chunk` 默认在
`model_instance.cpp:1130` 就定了（device 专家 1024、host/disk 4096），那时权重还没载入，
拿不到"能不能装下更宽 chunk 的 workspace"这个判据；而 qwen4 的抬宽是在 executor 建好之后
用 `memory() + rank_free_bytes()` 量一次再重建，qwen3_5 这边对应的是 Program 的布局，
没有同样廉价的二次报价。显式给 `--prefill-chunk 4096` 在本机是安全的，也可以更快：

| 27B IQ3_S | prefill | decode | workspace peak | free after startup |
|---|---:|---:|---:|---:|
| 85K，chunk 1024 | 614 | 37.7 | 288 MiB | 1.89 GiB |
| 85K，chunk 4096 | 659 | 37.8 | 816 MiB | 1.35 GiB |
| 4K，chunk 1024 | 891 | 42.7 | 288 MiB | — |
| 4K，chunk 4096 | 1.02k | 42.7 | 816 MiB | — |

注意 85K 上只 +7%（4K 上 +14%）：chunk 抬宽摊薄的是每块的固定开销，而 85K 时每块的注意力
本身已经很重。要把它做成默认，需要在 Qwen3.5 的 layout 报价上再加一次"宽 chunk 能不能装下"
的探测，而不是改 `model_instance.cpp` 那个全局默认——那会让内存更紧的卡片在载入时硬失败。

---

## 6. 度量口径

- 工具：`ninfer_bench`（引擎口径，一次请求、三次取均值）、`ninfer-serve` + `tools/bench`（服务口径）。
- 指标：`pp512`、`pp2048`、`tg128`、`16K prompt`、`tg after 16K`；显存用引擎自报的 idle/peak。
- 基线（单卡 V100-16G，来自现有 V100 文档）：

| 模型 | pp512 | pp2048 | tg128 | tg after 16K |
|---|---:|---:|---:|---:|
| Ternary Bonsai 2 27B | 984 | 1,072 | 73.6 | 66.7 |
| Qwen3.8-27B IQ3_S | 944 | 1,044 | 45.3 | 42.6 |

- 判定：性能提升 ≥10% 记为"有效"，<5% 记为噪声；任何输出 ID 变化必须先归因（是路线还是数值
  契约），不得默认接受。
- A/B 必须交替、反序各跑一轮（避免热/冷偏差），两次结论一致才记录。

---

## 7. 风险与回退

| 风险 | 触发条件 | 回退 |
|---|---|---|
| BF16 饱和补偿丢失 | 长 prompt、极值激活 | 保留 `saturated_excess` 分支；单测用 >65504 的合成输入 |
| attention 路线与 paged KV 寻址耦合 | S4 移植期 | 只接 decode 路线，prefill 保持上游 |
| 描述符平面假设残留 | S2 首次跑 IQ3_S 即报错或结果错 | 逐个 kernel 检查 `>> 1` 与 `qhigh` 使用 |
| 性能不达预期 | S2 收口 | 只保留有增益的路线，其余关闭；文档如实记录 |

---

## 8. 构建

### 8.1 `build.bat` 当前失败的原因

现象（普通 cmd 直接跑 `build.bat`）：

```
include\ninfer/kv_cache_storage.h(6): fatal error C1083: 无法打开包括文件: "cstdint"
apps\perplexity\corpus.h(3):      fatal error C1083: 无法打开包括文件: "cstddef"
```

这不是源码问题：`cl.exe` 找不到 **STL/SDK 头**，说明 `INCLUDE`/`LIB` 没有初始化——脚本没有
自举 MSVC 环境，只有在 "x64 Native Tools Command Prompt for VS 2022" 里运行才成立。
如果在 vcvars 之后仍报 `corecrt.h` 找不到，则是 Windows SDK 未安装或 vcvars 未执行完。

其它已核实的条件（本机均满足）：CUDA 12.8（CUDA 13 不再支持 sm_70，CMake 会直接
`FATAL_ERROR`）、MSVC ≥ 19.44（本机 14.44.35207）、vcpkg 树 `D:\vcpkg\installed\x64-windows`
（`cmake/Dependencies.cmake` 支持 `NINFER_VCPKG_TREE`）、`third_party/media-sources` 已存在
（不会联网）。

修法见附录 A：在脚本开头按 `NINFER_VCVARS` 自举，已设置 `INCLUDE` 时跳过。等价做法是直接
使用上游的 `scripts/build-native.bat configure|build`（它会 `call vcvars64.bat`，但默认值面向
VS 18 / CUDA 13.4 / `120a`，本机需要覆盖）。

**验证记录（2026-12-06，本机）**：显式给出 `INCLUDE`/`LIB`（MSVC 14.44.35207 +
Windows SDK 10.0.19041.0，SDK 在 `D:\Program Files (x86)\Windows Kits\10`）后，
`cmake --build build --target ninfer-serve` 完成 **846/846** 个目标并链接出
`build/portable/infer-serve.exe`（243 KB）与 `backends/cuda12/infer-runtime.dll`（295 MiB），
零编译错误。

### 8.1.1 第二个坑：`Windows error 126`

首次运行 `ninfer-serve.exe` 时报：

```
ninfer-serve: Cannot load <build>\portable\backends\cuda12\infer-runtime.dll (Windows error 126)
```

`build.bat` 原本只把 FFmpeg 的 DLL 放进 backend 目录，CUDA 与 vcpkg 的运行库既不拷贝也不在
搜索路径上；便携启动器按自己的规则加载 backend DLL，**不依赖 `PATH`**，所以 `PATH` 里加
`cuda\bin` 也不生效。必须在 `backends\cuda12` 下补齐：

| 来源 | DLL |
|---|---|
| `%CUDA_BIN%`（`nvcc.exe` 所在目录，可用 `NINFER_CUDA_BIN` 覆盖） | `cudart64_12.dll`、`cublas64_12.dll`、`cublasLt64_12.dll` |
| `<NINFER_VCPKG_TREE>\bin` | `openblas.dll`、`libcurl.dll`、`libz.dll` |

现在 `build.bat` 在构建后自动补齐（CUDA 目录从 `CMakeCache.txt` 的 `CMAKE_CUDA_COMPILER` 推导，
因此 `nvcc` 不在 `PATH` 上也成立）；补齐后 `ninfer-serve --version` 返回 `untagged+9d125d2b`。

### 8.2 CUTLASS：试过，已删（留着给下次重试的人）

S2.1 量到「同一 slab 上换 GEMM 引擎」为负（785.1 对 725.7/756.4 tok/s，−4~8%），所以这条路线连同
它的构建接入一起从树里删了：`sm70_cutlass_gemm.{cu,h}`、`sm70::gemm()` 的分派、顶层与
`src/ops/CMakeLists.txt` 的 `NINFER_CUTLASS_DIR` / `NINFER_CUTLASS_SM70`，以及 `sources.cmake` 里那条
`/Zc:twoPhase-`。**ninfer-all 仍然全树 0 处引用 CUTLASS**（§2 的表因此不变）。

留下的四条经验，是重写 tile 时会再撞上的：

- v100xN 用 `FetchContent` 拉 `github.com/nvidia/cutlass` 的 `v4.4.2`；本机对 GitHub 不可达，
  configure 直接失败。要用就把 CUTLASS 当**普通头文件目录**（缓存变量指向含
  `include/cutlass/cutlass.h` 的 checkout），不要 FetchContent。
- 该 checkout 在本机现成：`C:/Users/yj/ninfer/ninfer-v100xN/build-win/_deps/cutlass-src`（v4.4.2）。
- MSVC 严格两阶段查找会报 C3203（别名模板），只对含 CUTLASS 的那一个 TU 加 `/Zc:twoPhase-`。
- `NINFER_CUTLASS_SM70` 是 target 级定义，**首次启用/停用会让 `ninfer_ops` 全量重编**（本机约 25
  分钟）；A/B 之后要删掉它，就得再付一次这个代价（本轮就付了）。

### 8.3 常见错误对照

| 报错 | 原因 | 处理 |
|---|---|---|
| `C1083: cstdint / filesystem / algorithm` | 未初始化 MSVC 环境 | 附录 A / 开发者提示符 |
| `C1083: corecrt.h` | Windows SDK 缺失或 vcvars 未完成 | 安装 SDK；确认 `vcvars64.bat` 返回值 0 |
| `Volta sm_70 requires CUDA 12.8` | 用了 CUDA 13 | 换 12.8 工具链 |
| `MSVC ... older than 19.44` | VS 版本低 | 升级 VS 2022 17.14+ |
| CUTLASS `C3203` / 别名模板 | 严格两阶段查找（该路线已删，仅留作重试参考） | `/Zc:twoPhase-` |
| `FetchContent` 超时 | 无外网（该路线已删，仅留作重试参考） | §8.2 用普通头文件目录 |

---

## 9. 附录 A：`build.bat` 的两处关键段落

两段都已落在仓库的 `build.bat` 里，下面是它们的形状，便于移植到其它脚本或 CI。

```bat
REM 1) MSVC/SDK 环境自举（INCLUDE 已设置时跳过，开发者提示符里不重复执行）
if not defined NINFER_VCVARS set "NINFER_VCVARS=...\VC\Auxiliary\Build\vcvars64.bat"
if not defined INCLUDE (
  if not exist "%NINFER_VCVARS%" ( echo [build] ... & exit /b 1 )
  call "%NINFER_VCVARS%" >nul
  if errorlevel 1 exit /b 1
)

REM 2) 构建后把运行库放进 backend 目录（否则 Windows error 126）
set "NINFER_BACKEND=%NINFER_BUILD_DIR%\portable\backends\cuda12"
if not defined NINFER_CUDA_BIN if exist "%NINFER_BUILD_DIR%\CMakeCache.txt" (
  for /f "tokens=1,* delims==" %%a in ('findstr /b "CMAKE_CUDA_COMPILER:" "%NINFER_BUILD_DIR%\CMakeCache.txt"') do (
    for %%p in ("%%b") do set "NINFER_CUDA_BIN=%%~dpp"
  )
)
REM CUDA: cudart64_12 / cublas64_12 / cublasLt64_12
REM vcpkg: openblas / libcurl / libz
```

## 10. 附录 B：一次 A/B 的操作步骤

```bat
REM 基线
ninfer_bench --artifact models\<model>.ninfer --pp 512 --tg 128 --repeats 3
REM 新路线（仅切换 schedule，不改产物）
set NINFER_V100XN=1 && ninfer_bench ... 同一命令
REM 反序复测
set NINFER_V100XN=0 && ninfer_bench ...
```

记录：`pp512 / pp2048 / tg128 / tg-after-16K`、输出 ID 的 hash、峰值显存、以及命中的
schedule 名（`NINFER_LOG=ops` 时打印路由决策）。

## 11. 附录 C：不做的事

- 不把 v100xN 的 v2 artifact 层、target 绑定代码、`variant.cpp` 搬进来（上游 v3 + 模型层是基座）。
- 不为 `t5_g128_fp16`（JGamboa T5 repack）写解码器：该格式不在任何主流产物里，且位打包无公开规范。
- 不在默认路径上启用任何"允许改变输出"的数值 profile。
- 不移植 v100xN 的 `--volta-fast-decode`：它是 QUASAR NVFP4 + 多卡 + long attention 的使能位，
  这四件在基座都不存在，搬过来只是一个永远为 false 的开关（见 S9 附）。
