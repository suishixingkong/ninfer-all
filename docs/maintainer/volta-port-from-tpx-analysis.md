# ninfer-v100-tpx → ninfer-all (master) Volta 优化移植分析

日期：2026-12-16  
对象：`C:/Users/yj/ninfer/ninfer-v100-tpx`（`main` @ `9913bc22`）对 `C:/Users/yj/ninfer/ninfer-all`（`master` @ `cfa034382`）  
测试卡：本机 Tesla V100-SXM2-16GB（驱动 572.83 / CUDA 12.8 / Windows WDDM）；tpx 侧数字来自其文档与提交记录（V100-SXM2-32GB / Linux，按算子级口径对比，跨机差异按 ±5% 看待）。

## 0. 结论摘要

1. **tpx 仓库实际上有两层 Volta 资产**：
   - **继承自 upstream `ninfer-v100`（geoffwatts）的 Volta 底座**：`sm70` small-T attention、`Q4/W8/FP8/NVFP4` 的 Volta **QPN 小 T 线性层内核族**、预打包（prepack）、software NVFP4 等。它们都在 tpx 历史里（`71eb3565` 等，早于 fork 点 `b37d0dd`）。
   - **tpx 自有增量（`b37d0dd..HEAD`，20 个提交）**：INT8 small-T attention v2、prompt flash 两个常量调优、TP2 全套、split 长度调参、split reduce 空闲线程利用、MTP 窗口、d256-h12-kv2 几何、QPN 激活预转 FP16 与预取/融合 epilogue。

2. **真正会显著提升 ninfer-all V100 性能、且 ninfer-all 目前确实缺失的，是继承层的 Volta QPN 内核族 + 快解码 + 预打包 + 激活预转 FP16**，不是 tpx 自己的 attention 重写。本机同卡算子实测差距（ninfer-all 现状 vs tpx 文档同形状数字）：
   - **NVFP4 5120×17408, T=4**：**523.3 µs** vs **94.2 µs** → **约 5.5×**
   - **NVFP4 5120×8704, T=4**：**297.0 µs** vs **57.3 µs** → **约 5.2×**
   - **FP8 5120×3072, T=4**：**53.2 µs** vs **29.4 µs** → **约 1.8×**
   - 对比 ninfer-all 自己的 Q4（同 5120×17408 T=4，**172.0 µs**）和 BF16（**518.1 µs**）：NVFP4 用 1/8 的权重字节却比 BF16 还慢，属于明显的解码器实现病态（`sm70_small.cuh` 的 `Nvfp4Decoder` 走 `__nv_fp4x2_e2m1` → float2 → half 的慢路径，sm70 无原生 FP4 转换）。

3. **tpx 自有增量的逐项判定**：
   - **INT8 small-T decode attention v2：不需要移植**。ninfer-all 现有 `int8/small_t_sm70.cuh` 已更快/持平：本机 186K、T=4、h24kv4、`int8` **1101.8 µs**（tpx v2 最好记录 1130 µs，默认 1260 µs）；h16kv2 686.1 µs（tpx h12kv2 861 µs）。tpx 的 `2.79 ms → 1.29 ms` 是相对它自己的旧 v1 内核，不是相对 ninfer-all。
   - **长窗口 split 调参：已覆盖**。ninfer-all 的 `SmallTMaximumSplits = 85` + 整波策略在 186K 自动得到约 2188 keys/split，正好等价于 tpx 手动调出的 1920 keys/split；实测 1102 µs 已印证。
   - **PRMT/magic int8→fp16、FP32 累加 PV：已有**（ninfer-all 用同一 1152-bias/`__byte_perm` 技巧和 `hmma` f32 累加）。
   - **split reduce 空闲线程利用：可选小改动**。ninfer-all 的 `small_t_reduce.cuh` 在 `DChunk=64`（`GroupSize != 6`，如 h16kv2）时 256 线程只用 64 个；可借 tpx 的 4 组拆分（tpx 实测 29→13 µs/T=4、21→9 µs/T=1），但会改变 FP32 累加顺序，需过 ninfer-all 的逐位/容差契约。
   - **prompt flash 调参（ncols 64 / 8 warps）：无可直接搬的代码**。tpx 只改了 llama.cpp `fattn-mma-f16.cuh` 两个配置常量，ninfer-all 用的是自己的 `sm70/prompt.cu`（kTile=32、64 query rows、寄存器预取），当前 prefill 900–1078 tok/s 且 S2/S4 已判 GEMM-bound；85K+ 长 prompt 注意力占比上升可作为后续独立课题，不是拷贝。
   - **`d256-h12-kv2` 几何：不需要**。ninfer-all 的 `CausalAttentionGeometry<GroupSize, ModelKVHeads, SplitScale>` 把 KV head 数作为运行时量，`group=6, kv_heads=2`（12/2）已由 `with_causal_geometry(12,2)` 原生支持。
   - **MTP attention window：已有更优实现**。ninfer-all 的 `--mtp-attention-window auto`（前 64 keys + 最新 4096，从 32768 位起；Qwen3.5-core 默认）比 tpx 的“只看最后 W 个 key”（默认关，接受率掉 0.72→0.59）更完整。
   - **TP2 全套：无代码可搬**。ninfer-all 已有更通用的 `src/core/tensor_parallel.cu`（2486 行，Host/PeerRead/PeerWrite 三种传输、peer flags、inbox、reduce-scatter、rounded partials、启动期路由实测、head 按行切分 `project_head`、单卡模拟多 rank 验证通过）。tpx 的 `src/targets/qwen3_6_27b_tp2` 在 ninfer-all 的 `models/qwen3_5` 架构里没有对应层；其主机锁页信箱/NVLink IPC 信箱/LL all-reduce/启动期探测都已被 ninfer-all 现有实现覆盖。tpx 的 lockstep 代理监督属于可靠性机制，不是性能项，若 ninfer-all 多进程服务缺故障看门狗可另作参考。
   - **vision 编码加速、DFlash2 等**：属于 upstream 合并或 ninfer-all 已有/更强（S8 sm70 packed attention 视觉塔 2.0–3.4×），不属 tpx 增量。

4. **适用条件（重要）**：
   - 若目标仍是 **Qwen4-35B-A3B / Qwen3.8-27B IQ3_S 这类 gguf 产物**（用户本机现有产物），tpx 的 QPN NVFP4/FP8 路线不会触发；tpx 增量里几乎没有可提速项（只剩 reduce 微优化），ninfer-all 当前瓶颈在 gguf slice 解码（既有文档 S2/S9 已量）。
   - 若使用/转换 **NVFP4 / FP8 产物**（ninfer-all 已有 `qwen3_8_27b_nvfp4`、`_nvidia`、`_orcarouter` 等 v3 转换配方；官方 NVFP4 27B 权重区约 19.7 GiB，16GB V100 放不下，面向 **32GB V100** 或更小 NVFP4 模型），QPN 移植是数量级级别的真实缺口，能让原本基本跑不动的 NVFP4 路线达到 tpx 文档的单卡 186K 56 tok/s / 8K 97 tok/s 量级。
   - **groupwise-int（Q4/Q4/Q5/Q6/Q8 row-split）产物**用的 Q4/W8 小 T 路径在 ninfer-all 也偏慢（Q4 34816×5120 T=4 318 µs；Q5 5120×17408 279.6 µs；Q8 head 248320×5120 T=4 4118.5 µs），tpx 的 Q4/W8 QPN 是候选；但 tpx 没有 Q5 QPN，16GB V100 上能拿多少需实测后决定。

## 1. 关键实测数字（本机 ninfer-all，V100-SXM2-16GB）

命令形式：

```bash
CUDA_VISIBLE_DEVICES=0 ./build/bench/ninfer_benches.exe ninfer_linear_bench \
  --qtype {Q4|Q5|Q8|BF16|NVFP4|FP8} --n N --k K --t T --warmup 5 --repeat 20
CUDA_VISIBLE_DEVICES=0 ./build/bench/ninfer_benches.exe ninfer_causal_softmax_attention_bench \
  --entry append --geometry d256-h24-kv4 --kv-dtype int8 --tokens 4 --context 186000 \
  --execution eager --cache cold --warmup 3 --repeat 10
```

说明：`build/bench/ninfer_benches.exe` 构建于 2026-12-09；相关的 `src/ops/linear/sm70/` 与 `sm70` attention 源文件最后一次改动早于该构建（Nov 13 / Dec 7），与当前 HEAD 该路径一致。

### 1.1 线性层小 T（冷缓存，median）

| 形状 N×K, T | ninfer-all 现状 | tpx 同形状已报 | 倍率 |
|---|---:|---:|---:|
| **NVFP4 5120×17408, T=4** | **523.3 µs**（96.2 GB/s） | **94.2 µs**（QPN+FP16 激活预转） | **5.5×** |
| NVFP4 5120×17408, T=1 | 513.0 µs | — | — |
| NVFP4 5120×17408, T=16 | 579.6 µs | — | — |
| NVFP4 5120×8704, T=4 | 297.0 µs | 57.3 µs | 5.2× |
| NVFP4 34816×5120, T=4 | 1132.5 µs | — | — |
| NVFP4 6144×5120, T=4 | 239.6 µs | — | — |
| **FP8 5120×3072, T=4** | **53.2 µs** | **29.4 µs** | **1.8×** |
| FP8 5120×3072, T=1 / T=16 | 51.2 / 68.6 µs | — | — |
| FP8 34816×5120, T=4 | 500.7 µs | — | — |
| FP8 248320×5120, T=4 | 3410.9 µs | — | — |
| Q4 5120×17408, T=4 / 8 / 16 | 172.0 / 169.0 / 220.2 µs | QPN 待测 | — |
| Q4 34816×5120, T=4 | 318.5 µs | QPN 待测 | — |
| Q5 5120×17408, T=4 | 279.6 µs | 无 Q5 QPN | — |
| Q8 5120×17408, T=4 | 312.3 µs | QPN 待测 | — |
| Q8 248320×5120, T=4 | 4118.5 µs | QPN 待测（其 W8 头旧路线 4469 µs @T=4） | — |
| BF16 5120×17408, T=4 | 518.1 µs | — | — |
| NVFP4 34816×5120, T=64 / 128 / 2048 | 2873 / 2852 / **11325 µs（64.5 TFLOPS）** | tpx wide-T MMA 31.3 ms（23.3 TF） | ninfer 2.8× |

关键观察：NVFP4 的 T=1/4/16 时间几乎不变（513/523/580 µs），且 **NVFP4 比 BF16 还慢**、只有 Q4 的 1/3 速度；这定位到解码器而不是带宽/GEMM。**prefill 宽 T 不要搬 tpx 的 `nvfp4_volta_mma_gemm.cuh`**：ninfer-all 现有 dequant slab + cuBLAS 在 T=2048 是 64.5 TFLOPS，快于 tpx 的 23.3 TFLOPS。

### 1.2 sm70 attention（append entry，冷缓存，186K 上下文，int8 h24kv4）

| 形状 | ninfer-all 现状 | tpx 文档/提交 |
|---|---:|---:|
| int8, h24kv4, T=4, 186K | **1101.8 µs** | v2 最优 1130 µs（480→1920 split）；默认 1260 µs；初版 v1 2788 µs |
| int8, h24kv4, T=1, 186K | 606.2 µs | — |
| int8, h16kv2, T=4, 186K | 686.1 µs | h12kv2 861 µs |
| int8, h24kv4, T=4, 8K | 122.9 µs | — |
| rk4v4, h24kv4, T=4, 186K | 1553.4 µs | tpx v2 不支持 rk4v4 |

结论：ninfer-all 的 sm70 INT8 small-T 内核（`int8/small_t_sm70.cuh` + `sm70/small_t_common.cuh`，Bc=32、按 row group 数选择 4/2/1 个 key warp、page 预取、PRMT 解码、85-split 整波）已经在同一水平或更快，**不存在 tpx v2 的移植收益**。它唯一值得单独测试的是 rk4v4 长上下文（1553 µs）上“寄存器双缓冲下一 tile”的提示，但 tpx v2 并不支持 packed int4/Lloyd4，需要新写和单独 A/B。

## 2. tpx QPN 内核族是什么、为什么能提速

文件（tpx 仓库）：

- `src/ops/linear/nvfp4/nvfp4_volta_qpn_gemm.cuh`（543 行；含 checkpoint-native 非打包版与 `VoltaQpnPrepacked` 版；`SPLITK`/`NACC` 模板；主循环 4 组双缓冲预取 `NINFER_NVFP4_QPN_UNROLL=4`）
- `src/ops/linear/nvfp4/nvfp4_prepack_sm70.cu`（75 行；载入时片上重排 code/scale 平面到 QPN fragment 顺序）
- `src/ops/linear/fp8/fp8_volta_qpn_gemm.cuh`（287 行）+ `fp8_prepack_sm70.cu`（54 行；把 code 平面按 [N/32][K/128][8 slice][lane] 重排，一次 512B 合并事务）
- `src/ops/linear/q4/q4_volta_qpn_gemm.cuh`（261 行，kBlk=4 组=128B/ lane 访存）
- `src/ops/linear/w8/w8_volta_qpn_gemm.cuh`（253 行）
- 融合路径：`src/ops/attn_input_proj/fp8/*_volta_qpn*`、`src/ops/gdn_input_proj/fp8/*_volta_qpn*`、`src/ops/linear_add/fp8/*`、`src/ops/linear_swiglu/{nvfp4,fp8}/*`、`src/ops/linear_add/nvfp4/nvfp4_linear_add_plan.cpp`、`src/ops/linear/nvfp4/nvfp4_dispatch.cpp`（FP16 激活预转 workspace，带容量不足回退）

核心机制：

1. **快解码（E2M1 / E4M3 位运算）**：
   - E2M1（NVFP4）：`nvfp4_decode_e2m1_quad` 用移位/掩码把 8 个 4-bit code 直接拼到 FP16 指数+符号位（乘 `2^-14`），再用 `rebias16384` 修正；每个 32-bit word 产出 `(j, j+4)` 配对的 FP16x2，全位精确，指令数与 `__nv_fp4x2_e2m1` 的 float2 软件转换差一个量级。非打包权重用激活端两条 `PRMT`（`nvfp4_stage_pairs`）做同样配对，无需改权重；预打包权重在载入时一次性把 code/scale 重排好。
   - E4M3（FP8）：`fp8_decode_quad` 两次 `PRMT` + 移位/掩码进 FP16 位域（注意掩码是 `0x3F80` 不是 `0x7F80`，`0x7F80` 会把符号位当指数导致负 scale 溢出 inf）。
   - ninfer-all 的 `Fp8Decoder` 已有类似移位技巧（`e4m3_lanes_to_f16x2_scaled`），但 `Nvfp4Decoder` 仍是 `static_cast<float2>(__nv_fp4x2_e2m1)` + `__floats2half2_rn`（`sm70_small.cuh:409–453`），且 `sm70_dequantize.cu:224–245` 的 slab 反量化同样走它。这解释了 NVFP4 比 BF16 还慢的反常数字。
2. **访存布局**：NVFP4 采样/权重平面在 FP8/NVFP4 预打包后，warp 32 lane 的每次读取形成连续 512B 事务（tpx 实测 FP8 QPN DRAM 吞吐 90%，NVFP4 69–72%）；ninfer-all 当前每个 lane 读自己一行（行距 K 字节），32 条分散请求，是 FP8 仍差 1.8× 的主因。
3. **调度**：`mma.sync.m8n8k4` 采用 8 token(M) × 32 output(N) 的 quadpair-split-N tile；用 `SPLITK`（4/8/16 warp 切 K，block 末尾一次 shared reduce）保证 n=5120 只有 160 CTA 时也有足够在飞访存；`NACC` 拆分累加器依赖链；NVFP4 预打包主循环 4 组双缓冲预取（Nsight Compute：long-scoreboard 为主停等，8 组会溢出 ~300B 寄存器不可用）。
4. **激活预转 FP16**：tpx 揭示 BF16 激活在 kernel 内逐元素转 FP16 代价巨大（NVFP4 5120×17408 T=4：151.5→94.2 µs；FP8 5120×3072：42.8→29.4 µs）。ninfer-all 当前 `kSmallDirectTokens=8`（`sm70_small.h:26`）让 T≤8 走 per-CTA 的 shared 内现场转换 `stage_direct`（`sm70_small.cu:236–238`），每 CTA 重复读/转激活、且每元素是标量 `__ldg` u16；改为在 workspace 里预转一次 FP16（P8 顺序）并保留零 workspace 回退，是独立于 QPN 的第二项收益。
5. **融合 epilogue**：tpx 的 `Nvfp4ResidualOutput` 在 QPN 输出阶段直接累加残差（一次 BF16 舍入），SwiGLU 分半独立 QPN launch。ninfer-all 的 `DestinationEpilogue`（`sm70_epilogue.cuh`）本来就支持多 destination/行范围/`accumulate` 残差/FP32 输出，wrapper 也已把所有 dense 格式在 `sm70::covers(w,t)` 时导到 `sm70::project_for`（`wrapper/linear_add.cpp:251–257`、`linear_swiglu.cpp:265–270`）；QPN 路线接进 `sm70_small` 的 destination epilogue 即可自动获得残差/SwiGLU 融合，不需要照搬 tpx 的 output policy 结构。

## 3. QPN 移植到 ninfer-all 的接入点与风险

### 3.1 接入点（已有机制，不需要新造架子）

- `src/ops/linear/sm70/sm70_small.{h,cuh,cu}`：`with_decoder(w)` 当前把 `QType::NVFP4`/`FP8` 映射到 `Nvfp4Decoder`/`Fp8Decoder`，统一走 `small_project_kernel`（32 行/CTA、8 warps、`by_columns` 分 Tiles/Direct、`DestinationEpilogue`）。QPN 可以：
  - 最简第一步：**只替换/优化 decoder + 激活预转**，保持现有 32×8 tile 框架；预计能吃掉 NVFP4 大部分差距（同字节量级的 Q4 是 172 µs，理论上 NVFP4 应更快进入 ~100 µs 档）。
  - 完整第二步：增加独立 QPN schedule（新 `device_route` schedule 名，例如 `qpn_sm70`，按 shape/宽度路由，不替换原 schedule），覆盖 `linear`、`linear_add`、`linear_swiglu`、`attn_input_proj`、`gdn_input_proj` 的 Volta 分支；保留现有 fallback。
- **载入时 prepack 的现成落点**：ninfer-all 已有 device-only 布局先例 `QuantLayout::RowSplitPanel`（`src/core/weight.h:19–26`，注释明确“device-only, produced by load-time permute, never stored in .ninfer”），实际转换在 `src/artifact/permute_row_split.cu`、`src/artifact/materializer.cpp:1107–1110`、`src/models/qwen3_5/load/storage_trades.cpp:90,157–159`（Volta 设备触发 `binder.panel_device`）。QPN prepack 可完全复用这套通道：
  - 新增 `QuantLayout::VoltaQpnPrepacked`（或设备侧布局标志），对 `NVFP4`/`FP8_E4M3FN_ROW_BF16` 在 Volta 设备 materialize 时调用 prepack kernel；
  - 不写回 artifact；仅改 GPU 常驻权重平面（plane 大小不变，tpx prepack 就是同尺寸重排）；
  - **坑（tpx 曾踩过）**：`text/token_embedding` 不能被 prepack（embedding gather 按 row-major 读）；同理需排查 ninfer-all 里所有共享/别名该 Weight 平面的 Uses，只对确实由 QPN 消费的投影权重 prepack；多卡/多 tier 时 prepack 只能作用于 Volta rank 的设备副本。
  - 若担心修改 `Weight` 的 const/多消费者语义，第一版先用 tpx 的 **非打包 QPN 内核**（`nvfp4_volta_qpn_gemm_kernel` + 激活 `nvfp4_stage_pairs`，无需改权重），确认收益后再上 prepack 追 FP8/NVFP4 的合并访存上限。
- **数值/接口契约（ninfer-all 比 tpx 多出来的东西，必须保留）**：
  - `Weight::weight_scale_divisor` 以及多源合并平面的 `weight_divisors`/`weight_divisor_rows`（`core/weight.h:62–73`）：tpx QPN 只带一个标量 `inverse_weight_divisor`；移植后输出 epilogue 必须按行乘 `RowFactor`（`sm70::row_factor(w)`），不能只乘标量。
  - FP8 的 per-row BF16 scale（`RowFactor::Bf16Row`）与 NVFP4 的 2^-8 / 2^-14 折叠常数要合并正确；BF16 激活超出 FP16 范围的饱和补偿（`sm70_bf16_f16.cuh`/`saturated_excess`）在 `Direct=true` 现有路径由 `stage_direct`/`beyond_chunks` 负责，新预转 FP16 路径要保留 `beyond` 标记与回退逻辑；若只做激活预转不做饱和补偿会破坏 ninfer-all 的“BF16 范围保持”契约。
  - workspace 尺寸查询必须精确：`covered_bytes`/`small_workspace_bytes`/`linear_workspace_capacity_bytes`/`linear_add_workspace_capacity_bytes`（`sm70_project.cu:166–186`、`sm70_small.cu:207–210`）都按 width 区间精确报字节；加 FP16 激活 staging 后 T≤8 也要报 staging 字节，同时 `prepare_for` 做容量不足回退，否则会破坏调用方（engine/graph）的 arena 预算契约。
  - CUDA Graph：prepack 在载入期一次性完成，QPN kernel 内不得 host 同步；保持可被 graph 捕获。
  - 精度/测试：ninfer-all 有严格 oracle 与逐位复现测试（`tests/ops/linear/...`、`ninfer_linear_*`、`ninfer_qwen3_5_loading_real_test` 等）；tpx 的稀疏 E2M1 位解码本身逐位精确，但 QPN 的 FP32 累加顺序与现有 sm70_small 不同，会改变 greedy 输出边界（类似 tpx 文档说的“同一 MMA 但累加顺序不同”），需按 `docs/maintainer/quality-trade-experiments.md` 的口径走 oracle 容差，必要时提供环境变量 A/B 回退或在 profile 里逐步切换。
- 宽 T 保持现状：不要接 tpx 的 `nvfp4_volta_mma_gemm.cuh`；ninfer-all 的 slab+cuBLAS 已在 64.5 TFLOPS（T=2048）。但修完小 T 解码后需复测 `cublas_min_tokens = 65` 边界（当前 T=64 NVFP4 走 sm70_small 2873 µs，T=128 走 slab 2852 µs，几乎打平；解码修复后交叉点会右移/左移，按实测调路由）。

### 3.2 建议实施顺序（按“先小后大、先通用后专用”）

| 阶段 | 内容 | 预计工作量 | 验收 |
|---|---|---:|---|
| P0 | 固化基准（本文 §1 命令 + CSV 留档）；确认目标产物：NVFP4/FP8 还是 groupwise-int/gguf | 0.5 人日 | 可复现基线表 |
| P1 | `sm70_small.cuh` 的 `Nvfp4Decoder` 换位运算 E2M1 解码（`nvfp4_decode_e2m1_quad` + 必要时 `nvfp4_stage_pairs` 到激活）；同时加 workspace FP16 激活预转（T≤8，带容量查询/回退）；同步修 `sm70_dequantize.cu` 的 slab nvfp4 解码以统一正确性/加速 mid-T | 1–2 人日 | NVFP4 5120×17408 T=4 接近 ≤150 µs、T=1/4/16 曲线改善；oracle/回归全过 |
| P2 | 新增 QPN schedule + FP8/NVFP4 prepack（`VoltaQpnPrepacked` 设备布局，复用 `storage_trades/permaterializer` 钩子；排除 embedding；处理 `weight_divisors`）；接入 `linear`/`linear_add`/`linear_swiglu`；建 `device_route` 表按 V100 shape/宽度选择 | 3–5 人日 | NVFP4 5120×17408 T=4 ≈94 µs、5120×8704 ≈57 µs、FP8 5120×3072 ≈29 µs；graph 模式一致；输出与基线在容差/逐位要求内 |
| P3 | 接入融合投影 `attn_input_proj/fp8`、`gdn_input_proj/fp8`、`linear_add/fp8` 的 Volta QPN 分支；复用 ninfer-all `DestinationEpilogue` 做残差/SwiGLU 融合 | 2–4 人日 | Qwen3.8-27B NVFP4 v3 端到端（V100 32GB）decode/prefill 对照；检查与 tpx 56 tok/s@186K、97 tok/s@8K 量级 |
| P4（可选） | Q4/W8 QPN（groupwise-int 产物）先做算子级 bench：Q4 34816×5120 T=4 318 µs、Q8 head 248320×5120 T=4 4118 µs；仅当 e2e >5% 且 Q5 缺口可接受时落地 | 2–4 人日 | 算子 ≥1.3× 且 groupwise-int e2e 实测增益 |
| P5（可选小项） | `small_t_reduce.cuh` 在 `DChunk=64` 时用满 256 线程（tpx 4 组拆分 + shared 合并，8 路展开）；注意改变 FP32 加法顺序 | 0.5 人日 | h16kv2 等几何长上下文 reduce 降 ~10–15 µs，且输出契约验证通过 |

### 3.3 收益边界

- 对 **NVFP4/FP8 权重产物**：按 §1 的算子差距，NVFP4 MLP（gate_up 1132 µs + down 523 µs，每层 1.66 ms，64 层 ≈106 ms/verify step）若降到 tpx 量级（约 190+94 µs/层 → ~18 ms），仅 MLP 就省约 88 ms/步；FP8 投影（每层若干次 53→29 µs）也随之下降，端到端是数倍级提升，能把 NVFP4 路线从“能跑但很慢”带到可用区间。注意官方 NVFP4 27B 权重约 19.7 GiB，16GB V100 放不下；这是 **32GB V100**（或更小 NVFP4 产物）的收益。
- 对 **gguf 产物（IQ3_S/UD-IQ1_S/Qwen4）**：上述 NVFP4/FP8 QPN 全部不触发，tpx 没有可提升该路径的增量；仍需走既有的 gguf slice 解码优化线（既有文档已量到剩余结构上限 15–23%）。
- 对 **groupwise-int（Q4/Q5/Q6/Q8 row-split）**：Q4/W8 QPN 有可能改善小 T decode，但 tpx 无 Q5 QPN，需以实际产物测过 e2e 再决定；不能把 NVFP4/FP8 的 5× 倍率套用到 groupwise-int 上。
- tpx 的 TP2 是 2 卡 32GB 场景：ninfer-all 若有两张物理 V100，应直接用自身 `--tensor-parallel` / `--devices` 栈（单卡模拟已验证），不要移植 tpx 的 `src/targets/qwen3_6_27b_tp2`。

## 4. 不建议移植清单（汇总）

| tpx 项 | 判定 | 原因/替代 |
|---|---|---|
| `small_t_i8_volta_v2.cuh`（8 warp Bc=64、寄存器预取、fp32 PV、PRMT） | 不移植 | ninfer-all 现有 sm70 int8 内核实测已更快/持平（1101.8 vs 1130 µs；h16kv2 686 vs h12kv2 861 µs）；PRMT/fp32 累加/整波 split 已具备 |
| `NINFER_SM70_LONG_SPLIT_KEYS`（480→1920） | 不移植 | ninfer-all 85-split 上限 + 整波策略自动给出 ~2188 keys/split，实测对应 |
| `gqa_attention_volta_flash.cu` + `fattn-mma-f16.cuh` 两常量 | 不适用 | ninfer-all 使用自有 `sm70/prompt.cu`（不同 flash 实现，已有寄存器预取/64KiB Turing shape）；prefill 已 GEMM-bound |
| `d256-h12-kv2` 几何注册 | 不需要 | ninfer-all geometry 以运行时 `kv_heads` 支持 group6 的任意 KV head 数（12/2 已通） |
| `NINFER_MTP_ATTN_WINDOW` | 已有更优 | `--mtp-attention-window auto`（前 64 + 最新 4096 自 32768） |
| TP2 target / mailbox / NVLink inbox / LL all-reduce / sharded heads / proxy lockstep / shard 工具 | 不移植 | ninfer-all `core/tensor_parallel.cu` 更完整通用；head 有 `project_head` 按行切分；模型层架构不同；lockstep 仅作可靠性参考 |
| NVFP4 wide-T `nvfp4_volta_mma_gemm.cuh` | 不移植 | ninfer-all slab+cuBLAS T=2048 64.5 TFLOPS，tpx wide-T 约 23.3 TFLOPS |
| 视觉编码加速/DFlash2 等 | 已覆盖/不需要 | ninfer-all 已有 sm70 packed attention（S8 2.0–3.4× 视觉塔）与 DFlash2 上游实现 |
| tpx 自有 reduce 优化 | 可选（低优先） | 仅对 DChunk=64 几何有效，省 ~10–15 µs/次；改变加法顺序需契约验证 |

## 5. 复现与原始数据备注

- 本机测试卡：Tesla V100-SXM2-16GB，WDDM，驱动 572.83，CUDA 12.8；`ninfer_benches.exe` 位于 `C:/Users/yj/ninfer/ninfer-all/build/bench/`。
- NVFP4/FP8/Q4/Q5/Q8/BF16 线性 bench 默认 `--execution eager --cache cold --policy a16`，L2 驱逐 256 MiB；图模式 NVFP4 5120×17408 T=4 为 521.2 µs，与 eager 523.3 µs 一致，排除 launch 噪音解释。
- attention bench 为 `--entry append`、`--cache cold`、`--tokens 4`、`--context 186000`、`--geometry d256-h24-kv4`、`--kv-dtype int8|rk4v4`；测得 append 含 4 token 写入，与 tpx 的 partial 调用口径接近，但跨机/跨实现差异仍按 ±5% 级别看待。
- tpx 侧数字出处：README、`docs/reproduce.md`（第 9 节及矩阵乘段落）、提交 `b45e718e`/`cd13c919`/`11339e9a`/`48d1bca9`/`53f65504`/`2b3f16cd`/`2c9e20c9`/`9913bc22`/`b45e718e` 的提交说明，以及 `src/ops/linear/nvfp4/nvfp4_volta_qpn_gemm.cuh` 头注释的 sweep 记录。
- tpx 相关提交在 ninfer-all 既有文档 `docs/maintainer/volta-port-from-v100xn.md` §S6 曾以“本机无 nvfp4/fp8 产物可受益”为由判定不移植 QPN；本文用同卡实测表明该前提一旦换成 NVFP4/FP8 目标产物就不成立，且 ninfer-all 已具备 `qwen3_8_27b_nvfp4` 等 v3 转换配方，建议按 P0–P3 重新立项评估。
