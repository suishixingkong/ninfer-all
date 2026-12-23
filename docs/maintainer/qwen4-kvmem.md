# Qwen4-35B-A3B 的窗口化 KV（P3 设计）

状态：**P3a、P3b 已实现并实测通过**（`b70fece8c`、`2116acf7a`），P3c（文档/CLI/快照路径）与 §11 的
决策项仍开放。已落地的前序工作见 §0.2：窗口驻留（P1）、拷贝计量与"淘汰策略无收益"的实测（P2）、
以及淘汰路径的清账（P2 诊断）。

本文只讨论 Qwen4-35B-A3B（族名 `Qwen3.8-Flash-Next`，执行器 `qwen4_exp`：40 层 = 30 Gated
DeltaNet + 10 QSA，hidden 2048，native context 1,048,576）这条独立执行器上的有界历史。Qwen3.5
Program 的 layerwise KVMem 是另一套实现，见 [`qwen3_5-model.md`](qwen3_5-model.md)。

---

## 0. 结论

1. **P3 的唯一内容是"把可见历史限制在窗口内"**，让存储不再随 `max_context` 增长。它不是"再加一层
   KVMem"：qwen4 的 30/40 层是定长递推，本来就与上下文长度无关。
2. **P3 不需要 GDN/PLE 状态检查点。** 上一轮的口头结论（"P3 的难点在那 30 层没有 KV 可丢，只能靠
   检查点回滚"）对**跨窗口恢复/回滚**成立，对**前向窗口**不成立，见 §3。
3. 窗口化后，streaming（host 副本 + `kv_stream_resolve`）只在"窗口大于显存"时才有意义。窗口小于
   显存时应让窗口**直接常驻**，host 副本与 prefill staging 一起消失（§5.1）。
4. 随 `max_context` 线性增长的分配有**四处**（§2 表），P3 必须一起收，只收 KV 拿不到内存目标。
   顺带的收益是 indexer 的 scan 与 select workspace 也按窗口缩，长上下文下的选择开销降一个量级。
5. 代价是**质量**：窗口外的 token 真的不再进 attention。这是语义变更，不是缓存策略变更，必须有
   可执行的验收（§8）。

### 0.1 三个决策（结论见 §11）

| # | 决策 | 结论 |
|---|---|---|
| D1 | 首版做 A（窗口常驻）还是 A+B（窗口 + host 归档 + 打分召回） | **A 已交付；B 在上下文超过窗口时启动**（§12，`--kvmem` 的 32K 默认之下就是它） |
| D2 | 窗口大小默认值 | **32,768 位置**（存储 34,816 ≈ 726 MiB 器件）。裸 `--kvmem` 一直是这个值（`default_budget`），16,384 只是早先的验收值 |
| D3 | 窗口外历史是"丢弃"还是"可回升" | A 档**丢弃**；**可回升**在 B（§12） |

### 0.2 前序提交

| commit | 内容 |
|---|---|
| `5061ca7c1` | `perf(kvmem)`：`third_party/kvmem` 便携核心与上游同步（4 文件） |
| `8c057342c` | `feat(qwen4)`：`--kvmem` 接受窗口 + 前缀钉住；`KvStreamMap::pin_blocks` |
| `6a6100bc9` | `feat(kvmem)`：流式池的拷贝计量；计数式 CLOCK 实测无收益并回退 |
| `7d0d09bd5` | `diag(kvmem)`：`displaced` / `evicted` / `evict_calls` / `forgets`，按池打印 |

P2 的结论要在设计里保留：**驻留策略不是杠杆**。11K prompt 下 `displaced=0`、`evicted=0`，pool 从不缺
空闲槽；1,600 token（indexer 选满整个上下文）时 `placed` 停在 427（= 上下文块数）后不再增长，此后命中率
100%。漏只有"冷启首填"和"新被选中的块"两类，都不可消除。所以 P3 不要再去调淘汰，直接改语义。

### 0.3 实现进度

| 阶段 | 状态 | 实测 |
|---|---|---|
| P3a 存储几何 | **已实现** | 窗口 4096：`gpu sequence used` 155.2 MiB、`kv cache payload` 88.0 MiB，在 `--max-context` 8K / 32K / 128K **三次完全相同**（改前 64K 是 503.3 MiB / host 1408 MiB）。P3b 后同一窗口的存储是 5120 位置（多一个 prefill 块的松弛），数值见下行 |
| P3a 位一致 | 通过 | 1,600 token prompt，`--max-context 8192 --kvmem-budget 4096` 与不窗口化的 48 个 greedy token `cmp` 相同 |
| P3a 回退 | 通过 | 不带 `--kvmem` 的 `--kv-resident 16384` 路径与 `7d0d09bd5` 的产物逐位一致 |
| P3b 选择域 | **已实现** | 见 §10.1：扫描域换成环行号 + 每个 query 的可见门 + 一个 prefill 块的松弛。11,415 token prompt、窗口 4096（prefill 回卷 2 次以上）答 `Record 400 shipped 44 crates.`，与不窗口化一致；`Record 950/1000`（28K prompt、7 次回卷）同样答对 |
| P3b 位一致 | 通过 | 1,600 token prompt（`V(p)` 为全集）窗口 vs 不窗口 48 个 greedy token `cmp` 相同 |
| P3b 内存 | 通过 | 窗口 4096 的存储 5120 位置：`kv cache payload` 110.0 MiB、`gpu sequence used` 178.6 MiB，在 8K / 32K / 128K **三次完全相同**；`--max-context 1048576 --kvmem-budget 16384`（存储 17408）为 374.0 MiB / 459.1 MiB |
| T4 needle 基线 | 通过（见 §8.1） | 11 格、上下文 8.9K / 35.9K / 128.8K / 951.8K：命中**只由"针距末尾是否在窗口内"决定**，与总长无关；同一 35.9K prompt 不窗口化命中、窗口化丢失 |

---

## 1. 目标与非目标

**目标**

- G1：一段序列在 `position = 1,048,576` 时，其 KV 相关驻留**不随 position 增长**（器件 + 主机都恒定）。
- G2：语义明确且可测：可见历史 = sink ∪ 最近窗口，窗口外的 token 不参与 attention、不再占用存储。
- G3：与现有能力正交：MTP、prefill 分块、`--temperature`、context 快照/复用、多序列照旧工作。
- G4：开关式回退：`--kvmem` 不开启时行为与今天逐位一致。

**非目标（本阶段明确不做）**

- N1：窗口外历史的**回升**（打分召回进窗口）。这是 §5.2 的 B，等 A 的质量数据。
- N2：磁盘层 / `--kvmem-host-mib` 的归档。窗口 ≤ 显存时没有归档的对象。
- N3：GDN/PLE 状态的检查点与回滚（分支、跨请求前缀复用）。理由见 §3。
- N4：layerwise 打分（`--kvmem-recall-strategy layerwise` 继续拒绝，错误信息改为指向本文）。

---

## 2. 现状：到底是什么随 `max_context` 增长

实测（V100-SXM2-16GB，UD-IQ1_S，`--max-context 65536 --kvmem-budget 16384`）：

```
engine | sparse-attention KV in pinned host memory (1408 MiB), 352 MiB of its blocks on the device
engine | KVMem window of 16384 positions on the device (1024 of them pinned), history of 65536
summary | gpu sequence used 503.3 MiB / 503.3 MiB
engine | ... state 503 MiB, workspace 2901 MiB ...
```

四项按 `max_context` 线性增长，来源都在 `Qwen4ExpExecutor::Impl` 的构造函数里：

| # | 分配 | 公式 | 64K 实测 | 1M 推算 | 代码 |
|---|---|---|---|---|---|
| A | paged KV 的页数 | `pages = ceil(max_context/64)` | 1024 页 / 层 | 16,384 页 / 层 | `executor.cpp` `pages = ...`（构造） |
| B | indexer 的 pooled keys | `pooled_slots = max_context/4 + 1` | 80 MiB 器件 | 1.25 GiB 器件 | 同上；`qsa_pool_kernel` 以绝对 block 索引写入 |
| C | prefill staging 副本 | 每 plane `pages` 页 | 1408 MiB 工作区 | 22 GiB | `allocate_staging`：`kv_plane_bytes(i, 64, pages)` |
| D | select 的 keys workspace | `4 B × pooled_slots × tokens` | 64 KiB / query | 1 MiB / query | `qsa_indexer_select_workspace_bytes` |

页表本身不在此列：`block_table` 是 4 B/页、按**绝对页号**索引（`plane_offset` 里
`page = table[p >> 6]`），1M 下也只有 64 KiB/层，可以原样保留绝对索引、只让内容指向环页。

A 的 22.0 KiB/位置（10 个 QSA 层合计，bf16 K+V）是主项：1M 上下文 = 22 GiB，主机放不下，
器件更放不下——这就是"上下文超过内存"的真正卡点，而不是"窗口里放哪些页"。

C 容易被忽略：**staging 是 host 副本的同尺寸设备副本**，`state` 之外的 2901 MiB workspace 里它占
1408 MiB。P1 的 `--kvmem-budget 16384` 在 64K 上下文下仍然付了这 1408 MiB，因为 staging 跟着
`pages` 走，不跟窗口走。

对照：GDN state 与 PLE 卷积历史都是定长的 —— `LinearAttentionStatePoolSpec`（`slot_count =
sequences`，2 MiB/层/序列 FP32）与 `state.history = width * (ple_conv_kernel_size-1) * ngram_size * 4`
都不含 `max_context`。

---

## 3. 为什么不需要状态检查点

### 3.1 跨 token 的状态只有定长递推

qwen4 的结构性事实：40 层里 30 层是 GDN，对每个序列保存一个**固定尺寸**的递推状态，其余 10 层是
QSA（稀疏注意力，最多选 512 个 block = 2048 位置）。因此：

- 30 层的"历史"已经压进了 2 MiB/层的 recurrent state，它与上下文长度无关；
- 只有 10 层的 KV 随位置增长 —— 有界历史只对这 10 层有意义。

尺寸（见 [`replayssm-gdn.md`](replayssm-gdn.md) §6.2）：Qwen4-35B-A3B 一份 recurrent image 60 MiB，
BF16 conv history 1.41 MiB，合计 **61.4 MiB / 序列 / checkpoint**。

### 3.2 前向窗口不改变递推的正确性

窗口只影响"注意力能看到谁"。GDN 的 recurrence 逐 token 前向执行，`S_p` 只依赖 `S_{p-1}` 与该 token
本身。丢掉 `p-W` 之前的 QSA 页不会让 `S_p` 失效，因为 `S_p` 从来不是"从 KV 重建"出来的。

所以：**前向滑动窗口不需要在任何位置保存/恢复 GDN 状态**。这是 P3 规模从"数千行 + 检查点"降到
"一个存储几何 + 一个选择范围"的原因。

### 3.3 什么时候才真的需要检查点

| 场景 | 是否需要 | 成本 |
|---|---|---|
| 前向滑动窗口（P3） | **不需要** | 0 |
| 分支 / 回滚到更早位置 | 需要一份 61.4 MiB 快照 | 每 checkpoint 61.4 MiB |
| 用 replay 从旧 checkpoint 重建 | 记录 0.828 MiB/token（30 层合计） | 窗口 16K → 13 GiB，不可行 |
| 跨请求前缀复用 | 已由 context 快照提供 | 与窗口正交，见 §7 I7 |

最后一行值得强调：`replayssm-gdn.md` 的 raw record 是给短窗口（T=6/16）的 speculative commit 用的，
倍率约 74×，**不能**用来跨几千个 token 重建 state。所以"窗口外回升"如果要做，代价是每个可回升点
一份 61.4 MiB 快照，不是一条 replay log。

---

## 4. 语义

### 4.1 可见集合

```
position p（当前已写入的最后一个位置），页 = 64 位置，block = 4 位置

  固定 sink ──┐                     环（最近 P-S 页）                    ┌── p
  ┌───────────┴──┐ ┌───────────────────────────────────────────────────┐
  │ 0 .. S*64-1  │ │  ring: 最近 (P-S) 页，页粒度回卷                    │
  └──────────────┘ └───────────────────────────────────────────────────┘
                    ↑ 窗口起点 W = max(0, (p+1)/64 - (P-S) + 1) * 64（页对齐）

  可见 block 集合 V(p) = [0, S_blocks) ∪ [W/4, (p+1)/4)
  indexer 在这两个区间里选 ≤512 个 block；注意力只看选中的 block + 自己的不完整 block
```

三条规则：

- **R1 页粒度对齐**：窗口按整页滑动。窗口长度因此在 `(P-S-1)*64+1 .. (P-S)*64` 之间浮动，这是
  环复用与"覆盖仍在窗口内的位置"这两件事不可能同时满足的直接后果（§6.2）。
- **R2 存储即窗口**：只为 `P` 页分配物理存储；写入 `p` 的页复用的是 `p - (P-S)*64` 那一页，
  该页此时整页都已出窗。
- **R3 选择域 = 可见集合**：`qsa_indexer_select` 只在 `V(p)` 里打分。这是"窗口外不进 attention"的
  落点，也是唯一会改变数值的地方。

### 4.2 与"截断 prompt"的区别

不是把 prompt 砍掉。`position` 继续单调增长，RoPE、n-gram 表、MTP 草稿、`context` 记账都不变；
变的只有 QSA 层能看到的 block 集合。因此**首 token 的 logits 在 position < W 时与今天逐位一致**
（`V(p)` 在 p < W 时就是全集），这条是可测的强不变量（§8 T1）。

---

## 5. 实现方案

### 5.1 方案 A：窗口常驻 + 环形页（推荐）

窗口（sink + 最近）全部常驻器件，**不分配 host 副本、不分配 staging 全尺寸副本**。四处分配一起改成
按窗口：

- `pages = P = sink_pages + ring_pages`，`pooled_slots = P * 16 + 1`；
- `block_table[p] = ring_page(p)`，**索引仍是绝对页号**（表只有 4 B/页）；
  pooled 的行号 `row(b) = ring_block(b)`（block 粒度）——两者是同一个函数在不同粒度上的实例，
  放在一个头文件里共用（§6.1）；
- staging 变成 `window + prefill_chunk` 页的环（deepseek_v41 的 `prefill_ring` 就是这个形态）；
- select 的 `capacity` 从 `max_context/4` 变成存储 block 数（窗口 + 一个 prefill 块，见 §10.1），
  workspace 与 scan 一起缩短。

适用条件：`window` 能放进器件（16K 位置 = 352 MiB，32K = 704 MiB）。这是单机的主流场景。

代价：每段序列各占一个窗口，并发 N 条序列就是 N 个窗口（今天也是 N 份 KV，只是各自更小）；
`--kvmem-budget` 大于显存时走 §5.3 的组态。

### 5.2 方案 B：窗口 + host 归档 + 打分召回

窗口在器件，窗口外的页归档在主机环（`--kvmem-host-mib`），indexer 的选择域扩到"窗口 ∪ 召回的
归档页"，被召回的页由 `kv_stream_resolve` 取回槽位。

这就是 KVMem 的本义，也是唯一能在"窗口小于任务需要"时救回质量的手段。但 P2 已证明它不省时间
（拷贝是首读成本，~2% 的 decode），只省内存——而内存目标 A 已经达到。所以 B 的定位是**质量补偿**，
不是性能特性。触发条件定在 §8 T4：A 的 needle 命中率低于阈值。

### 5.3 组态：窗口 > 显存

`window > 器件容量` 时回到"器件池 B' + host 窗口 H"的分层，也就是 P1 已建的 streaming 路径，
只是 `pages` 与 staging 都按窗口而非 `max_context`。此时 `--kvmem-budget` 等于 B'，
`--kvmem-sink-tokens` 沿用 P1 的钉住语义。

A 与 5.3 是同一套几何的两个档位（`B' = window` 时退化为 A），所以先做 A 不会白做。

---

## 6. 方案 A 的改动清单

### 6.1 `src/core/kv_window.h`（P3a 已实现）

一个纯算术映射，host 与 device 共用，`tests/test_kv_window.cpp` 覆盖：

```cpp
struct KvWindow {
    std::int32_t sink_pages;      // 保留前缀：绝对页 [0, sink) 永在
    std::int32_t capacity_pages;  // 物理页数（含环）

    bool enabled() const;         // capacity_pages > 0
    std::int32_t ring_pages() const;                        // capacity - sink
    std::int32_t page(std::int32_t absolute) const;          // 绝对页 -> 物理页
    std::int32_t block(std::int32_t absolute, std::int32_t blocks_per_page) const;
    std::int32_t first_recent_page(std::int32_t used) const; // max(sink, used - ring)
    std::int32_t first_recent_block(std::int32_t used_pages, std::int32_t blocks_per_page) const;
};
```

`page()` 只对窗口仍持有的页有意义（`< sink` 或 `>= first_recent_page(used)`）；更老的页映射到已被更新的
页占用的物理页，不得读取。未溢出前（`used <= capacity_pages`）映射是恒等 —— 这正是"prompt 短于窗口
就逐位一致"的原因。

单测断言：未溢出恒等；溢出后可见页到物理页是双射；保留前缀永不重用；环周期 `ring_pages`；
`first_recent_page` 单调且跨度不超过 ring；block 映射 = 页映射 + 页内偏移。

### 6.2 `src/models/qwen4_exp/executor.h/.cpp`

| 位置 | 改动 |
|---|---|
| `ExecutorOptions` | 新增 `kv_window_positions`（0 = 不窗口化，今天的行为）、`kv_window_sink_positions` |
| `Impl` 构造：`pages` | `pages = window ? ceil(window/64) : ceil(max_context/64)` |
| `Impl` 构造：`pooled_slots` | `pooled_slots = window ? window/4 + 1 : max_context/4 + 1` |
| `allocate_sequences`：`block_table` | 由 `std::iota` 改为按 `kv_window_page` 填（host 侧一次填好）；**条目数仍为 `ceil(max_context/64)`** |
| `allocate_attention_state` | 页数与 `pooled` 行数按窗口；`LayerState.history` 不变 |
| `kv_view` 调用点 | `count`（plane 的页数）= 窗口页数；`entries`（表长）= `ceil(max_context/64)`。`kv_view` 今天两处都传 `paged_count`，需要拆成两个实参 |
| `allocate_staging` | 改为 `round_up(window + prefill_chunk, 64)` 页的环；`stage()` 只搬最近一段 |
| `stage()` | 从"复制前 `used` 页"改为"复制 `[W/64, used)` 页到对应环槽"，并维护 `kv_staged_begin` |
| `attention 调用点` | `selected`/`counts` 语义不变（仍是绝对 block 号），注意力按绝对位置经 `block_table` 取页 |
| `kv_only` 分支 | `kv_stream_evict` 只在流式档位（5.3）保留；A 档位不需要（环自己覆盖） |
| `reset` / `load_image` | 环的语义要求写入 `position` 之前的可见页；image 里存的是窗口页，不是全量页 |
| `memory()` / 诊断 | 新增一行窗口/页数/sink，替换今天"history of N positions recalled from host"的措辞 |

`block_table` 用绝对页号寻址，而 `sparse_softmax_attention` 已经通过它取页（`kv_stream` 之外的路径
本来就是这样），所以**注意力内核一行都不用改**。

### 6.3 `include/ninfer/ops/qsa_indexer.h` + `src/ops/qsa_indexer/qsa_indexer.cu`

indexer 侧（pool 写入、key 生成、select）的**键槽统一到环行号**，这是窗口化能同时省内存和降开销的关键：

- `qsa_pool_kernel`：写 `pooled[row(block)]`。`capacity` 的含义从"绝对 block 上限"变成"环行数"，
  所以提前返回的条件要拆成两条：`block >= (first + tokens)/4`（绝对边界，语义不变）与
  `row(block) >= capacity`（防御，正常情况下恒假）。
- `qsa_indexer_select`：分数写 `keys_workspace[row(b)]`，同时把 `keys_block[row(b)] = b` 记进一张
  并行的 int32 侧表（窗口 block 数 × 4 B = 16 KiB）。top-k 仍按行号扫描整个环，但只对
  `b ∈ V(p)`（`keys_block[slot] < sink || >= first_recent`）计数，输出直接取 `keys_block[slot]`，
  **不需要 row → absolute 的逆运算**，`selected` 里仍是绝对 block 号（注意力按绝对位置取页）。
- 图可重放：`window` 的两个边界都由 `*first_position`（device word）与常量推导，构造期只传常量，
  captured graph 照旧在任意位置重放。
- `qsa_indexer_select_workspace_bytes`：`capacity` 换成存储 block 数；`key_bytes` 的 256-block 分
  span 在新的 capacity 下自然缩短，span 边界必须与环行号对齐（不是与绝对 block 对齐）。
- `first_recent` 与 `kv_window_page` 的窗口起点**必须用同一个表达式**，否则会出现"选了但读不到"
  ——这就是 §7 I3 的可测形式。

### 6.4 `src/runtime/engine/engine.cpp` / `qwen4_exp_core.cpp`

- `engine.cpp`：`RecallStrategy::Layerwise` 仍拒绝，错误信息指向本文 §3.3；`Legacy` 接受并解释为窗口。
  校验：`window` 含 sink 与 recent、`window % 64 == 0`、`window <= max_context`、单设备。
- `qwen4_exp_core.cpp`：由 `KvmemOptions` 解析出 `ExecutorOptions::kv_window_positions`
  （`selected_tokens` 即窗口）、`kv_window_sink_positions`（`sink_tokens`，沿用 P1 的 auto 1% 夹
  [1024, 2048]）；启动诊断打印窗口与页数。
- `apps/cli/options.cpp`：`--kvmem-recall-strategy` 的 help 文本更新；`--kvmem-budget` 的校验
  （今天要求 `K+G <= max_context`）对 qwen4 改为 `window <= max_context`。

---

## 7. 不变量

| # | 不变量 | 检查方式 |
|---|---|---|
| I1 | `pages = window_pages + prefill_chunk_pages`，`pooled_slots = pages * 16`，`window_pages >= prefill_chunk_pages + 32`，且 `block_table` 的条目数 = `ceil(max_context/64)`（表按绝对页号索引，不被窗口缩短，可以大于 `pages`） | 构造期断言 |
| I2 | `kv_window_page` 在 capacity 上双射（每页恰一个绝对页） | `kv_window_test` |
| I3 | 选择的每个 block 都能被读到：`block ∈ V(p)` 时其物理页必在窗口内 | 调试断言 + T3 |
| I4 | `position < window` 时输出与不窗口化**逐位一致** | T1 |
| I5 | 任何一次 append 复用的页，其原有位置已整页出窗 | `kv_window_test` + T2 |
| I6 | 器件与主机驻留都与 `max_context` 无关（只与窗口有关） | T5 的内存断言 |
| I7 | context 快照覆盖窗口页而非全量页；恢复后 `position` 与可见集合一致 | T6 |
| I8 | 未开启 `--kvmem` 时所有路径与今天逐位一致 | T7 |
| I9 | 一个 query 可读的行恒 ≥ 512（`own - max(0, written - capacity_blocks)`），且恰好是"自己之前的块"；块自己的写只覆盖它已挡住的行 | `kv_window_test` 的 `readable()` 穷举（5 个起点 × 每块内每个 query × 全部行） |

I5 是 R1（页对齐）的由来：若允许块粒度滑动，`p - window` 那一页里仍有窗口内的位置，覆盖它会破坏
I3。这条约束只能通过"窗口按整页滑动，长度浮动 ≤ 63"来满足。

---

## 8. 验收

全部可在本机跑（V100-16GB + `Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3` + ngram 表）。命令以
`--max-context 1048576` 为背景，窗口按 D2 = 32,768（早期各行是 16,384 下测的，表里按行标注）。

| # | 判据 | 做法 | 通过条件 |
|---|---|---|---|
| T1 | 短上下文逐位一致 | 1,600 token prompt，`--max-context 8192 --kvmem-budget 4096` vs 不带 `--kvmem`，`--temperature 0 --max-new 48` | token 流 `cmp` 相同（`V(p)` 此时为全集） |
| T2 | 环复用正确 | 8K prompt + 128 新 token，`--kvmem-budget 4096`（`pages` = 64，必然多次回卷）；问**窗口内**最后一段的针 | 答对；两次相同启动的结果逐位相同（确定性）；I5 的运行时断言不触发 |
| T3 | 无"选了读不到" | 同上 + `--kvmem --kv-resident 2048`（流式档位）开 `--kvmem-verify-transfers` | `selected` 全部 ∈ `V(p)`（调试断言）；被读页的 `block_table` 目标 = 该块自己的环行（调试断言）；`overflow=0`、`displaced=0` |
| T4 | 质量：needle 命中 | 100 条 needle 分布在 1M 上下文的不同深度，问其中一条 | 深度 < 窗口：≥ 95%；窗口外：记录基线（不设通过线，作为 B 的触发数据） |
| T5 | 内存与位置无关 | 同一窗口下 `max-context` 64K / 256K / 1M 三次启动 | `gpu sequence used`、主机 KV、workspace 三项在三次间**相差 < 1 MiB** |
| T6 | 快照/恢复 | 存快照 → 前进 200 token → 载回快照 → 继续 | 与不存快照的同一路径逐位一致 |
| T7 | 关掉即回退 | 不带 `--kvmem` 跑 T1/T2 的 prompt | 与本设计之前（`7d0d09bd5`）的产物逐位一致 |
| T8 | 选择开销 | 1M 上下文下的 decode 速度 | 相对 64K 不退化（scan 从 262,144 block 降到窗口 block 数） |

T5 是这一阶段的**主判据**：它直接回答"上下文能不能超过内存"。

### 8.1 T4 实测：needle 基线（2026-12-10）

协议：上下文是一段"仓库流水"填充文本，中间插一句 `IMPORTANT: the vault code for depot 37 is <code>.`，
末尾问"depot 37 的码是多少，只答码"。每个格的 code 不同（6 位、互不相同），所以"答对"不可能是猜中；
`--temperature 0`。窗口 `--kvmem-budget 16384`、sink 1,024（默认 1% 夹到 [1024, 2048]），除两格标注外。
判据=生成的文本里出现该格自己的 code。（这张表以及 §12.18 的九存储表用的是**旧措辞**；探针现在的默认
针句是 §12.24 的 `record`，复现旧格要显式 `--needle important`。）

| 上下文（prompt tokens） | 针距末尾 | 窗口 | 结果 | 生成里出现 |
|---|---|---|---|---|
| 8,915 | ~4.5K | 8,192 | **hit** | `314159` |
| 35,874 | ~1.8K | 16,384 | **hit** | `271828` |
| 35,874 | ~34K | 16,384 | miss | "there's no mention of a vault code anywhere" |
| 35,874 | ~34K | **无窗口（基线）** | **hit** | `141421` |
| 128,846 | ~6.4K | 16,384 | **hit** | `173205` |
| 128,846 | ~38.6K | **65,536** | **hit** | `331662` |
| 128,846 | ~71K | 16,384 | miss | "no mention … The premise is false" |
| 128,846 | ~71K | **65,536** | miss | 把问题本身当成"文本里的一行"（假前提） |
| 951,808 | ~9.5K | 16,384 | **hit** | `244948` |
| 951,808 | ~476K | 16,384 | miss | "no mention of any vault code" |
| 951,808 | ~904K | 16,384 | miss | "This is a false premise question" |
| 126,964 | ~19.0K | **32,768** | **hit** | `496044`（同深度的 16,384 格是 miss） |
| 990,690 | ~24.7K | **32,768** | **hit** | `904183`（16,384 下 miss） |
| 990,768 | ~49.5K | **32,768** | miss | "No such code appears anywhere in the log above" |

后三行是 D2 改 32,768 之后补的（`tools/kvmem_needle_probe.py` 一键重跑，每个深度一次 prefill）：
19.0K 与 24.7K 两处深度**从 miss 变 hit**，49.5K 仍然 miss —— 可回忆深度随窗口线性外移，切点仍是
`window + sink`，不是上下文总长。

**读法**：命中与否**只取决于针是否落在窗口内**，与上下文总长无关 —— 951,808 token（artifact 上限
1,004,096）里距末尾 9.5K 的针照样命中，35,874 token 里距末尾 34K 的针照样丢。两格 65,536 窗口把这条
边界整体外移（38.6K 命中、71K 丢失），所以切点确实是窗口，不是模型能力：同一 35,874 token prompt 不
窗口化就命中（第 4 行），窗口化就丢（第 3 行）。

**对 D1 的含义**：

- 用户若需要"超出窗口的历史"，B（host 归档 + 打分召回）是唯一手段，A 无论如何都做不到——把窗口加大
  只是把切点往外推（第 6/8 行的对照就是同一件事的另一档），代价是显存线性涨（65,536 位置 ≈ 1.4 GiB）。
- 窗口内的召回是**干净**的：11 格里窗口内 5 次全命中，无一次"答错某个近似数"；窗口外的回答是明确的
  "文本里没有"，不是胡编——这比"答个错码"更适合线上行为。
- 因此 D1 的触发条件应当是**任务的历史深度**，不是命中率：T4 没有显示窗口内质量下降，B 不会改善窗口
  内，只补偿窗口外。

开销（同机）：prefill 2.08–2.2k tok/s（窗口化，与上下文长度基本无关），951,808 token 的 prefill ≈ 7.7 min、
整轮 478 s；128,846 token ≈ 60–80 s。所以 1M 上下文的**单次 prefill 在本机约 8 分钟**，这是本阶段唯一
真正的成本项（decode 96–139 tok/s 不变）。

---

## 9. 风险与回退

| 风险 | 影响 | 缓解 |
|---|---|---|
| 质量下降（窗口外遗忘） | 长文档问答、跨窗口引用失效 | T4 量化；默认窗口 16K 偏保守；B 作为补救 |
| 页对齐窗口带来 63 位置的抖动 | 同一 prompt 在不同起点上命中率略变 | 文档化（R1），验收允许该抖动 |
| `first_recent` 与环公式不一致 | 选了读不到 → 数值错乱，且难 debug | 单一表达式 + I3 调试断言 + `kv_window_test` |
| prefill 单块大于窗口 | 块内环被自己覆盖 | staging 环覆盖 `window + chunk`，块内注意力仍走 staging |
| 快照/复用路径遗漏窗口页 | 恢复后可见集合错位 | I7 + T6 |
| MTP 草稿位置越过窗口边界 | 草稿读不到 | MTP 与目标同一可见集合；T3 覆盖 verify 宽度 |

回退：`kv_window_positions = 0` 恢复今天的全量 KV；`--kvmem` 不开启时不进入任何新代码路径。

---

## 10. 阶段划分

| 阶段 | 内容 | 验收 |
|---|---|---|
| **P3a** | `kv_window.h` + 单测；`pages`/`pooled_slots`/staging 按窗口；block_table 环化 | I1/I2/I5，T2/T5/T7 |
| **P3b** | indexer 选择域 = `V(p)`（含 sink 两区间）；MTP/verify 对齐 | I3，T1/T3 |
| **P3c** | 文档、CLI help、`--kvmem-recall-strategy` 措辞、快照路径 | I7，T6 |

P3a 单独合入**不是可发布状态**：那时存储已经是环，而选择域还是全量，窗口外的 block 会映射到别的块
的行号，读出错误数据。所以 P3a 的验收只能用"prompt 短于窗口"的负载（`V(p)` 恰为全集，T1/T5 成立），
它的目的是先把内存包络量出来；**P3a 与 P3b 必须同一版发布**。

### 10.1 P3b 的阻塞点与解法（已落地）

"把扫描域换成环行号、选择时用 `absolute_block()` 反查 block"这个做法本身是对的，**decode 期回卷**
第一次就正确（1,600 token prompt、生成越过窗口边界，`Record 60: 49` 与不窗口化一致）。但 prefill 不行：

- 触发：`qsa_part` 对一段 prompt 分块（`--prefill-chunk`，默认 2048 token）先 append 整块、再选、再算注意力。
- 后果：环的页被这一块自己覆盖，而扫描域 `min((p_t+1)/4, capacity)` 在环形地址空间里**不再等价于
  "block < p_t"** —— 它变成"所有驻留行"。于是块内靠前的 query 能"看到"块内靠后的位置，注意力和 KV 都错。
- 证据（同一 prompt，11,415 token，针在第 400 条记录；修复前后）：

  | 配置 | 修复前 | 修复后 |
  |---|---|---|
  | 无窗口 | `Record 400 shipped 44 crates.` | 同左 |
  | 窗口 16384（不溢出） | `Record 400 shipped 44 crates.` | 同左 |
  | 窗口 8192（prefill 回卷） | `Wait, let me check the last line: "Record 400 ... 44 crates of` ⚠️ | `Record 400 shipped 44 crates.` |
  | 窗口 4096（prefill 多次回卷） | `So the answer is 4` ❌ | `Record 400 shipped 44 crates.` |

落地的两件事：

1. **每个 query 的可见门**（`KvWindow::readable()`）：一次调用先写完整块，所以"自己的未来块"是一个从
   `own` 的行开始的**环上连续段**，长度 `written - own`；落在段内的行写哨兵键
   `kUnreadable = 0x7fffffff`（真实键 = `order_key(score)` 且 score ≥ 0 ⇒ ≥ `0x80000000`）。保留前缀
   （`row < sink`）不参与环，单独按恒等判断 —— 这一条是单测里抓出来的真 bug：环距离公式把 sink 行也算成
   了"环上同一行"。
2. **一个 prefill 块的松弛**：`capacity = 窗口 + ceil(prefill_chunk/64)`。没有它，块自己的写会覆盖块内
   query 仍要读的页；有了它，**被覆盖的槽恰好是那些装着"块自己未来块"的槽**，而它们已经被门挡住。于是
   query 真正读到的仍是整整一窗（实测：`readable` 计数 = `own - max(0, written - capacity_blocks)`）。
3. 配套约束：`窗口 >= prefill_chunk + 2,048`（`kKvWindowMinimumPages`），保证排除块自身后仍有 > 512 个
   真实块，哨兵永不入选；`qsa_indexer_select` 另有一条断言 `capacity > 512`，保证不会走"整行全选"的分支。

**代价**：窗口态强制 scalar 打分路线 —— tile / tensor 内核一次为 16/32 个 query 打同一行，而"某行是
某 query 的未来块"对不同 query 结论不同，它们没有这个能力。窗口 ≤ 16K 时行数 ≤ 4608，scalar 路线的
绝对开销与 tile 路线的差在小 prompt 上不显著；1M 上下文时的选择开销仍是"窗口行数"而不是 262,144 块。

`--kvmem-budget` 越界的守卫（"prompt 必须落在窗口内"）已删除：位置可以越过存储，被覆盖的页由门与
松弛共同保证读不到。

---

## 11. 已拍板

| # | 决策 | 结论 | 依据 |
|---|---|---|---|
| D1 | 方案 | **A 已交付；B 在上下文超过窗口时启动**（§12） | §8.1：命中与否只由"针是否在窗口内"决定；窗口内 5/5 命中，窗口外一律"文本里没有" |
| D2 | 窗口默认值 | **32,768**（存储 34,816 ≈ 726 MiB 器件）。65,536 = 1.4 GiB | 裸 `--kvmem` 一直是 32,768：`kvmem::CliOptions::default_budget`，`memory.resolve()` 在 `apps/cli/options.cpp:895` 已经应用它。本文早先写的 16,384 是**验收值**，不是默认值 |
| D3 | 窗口外语义 | **丢弃**（A 档）；**可回升**只在开了 B 之后（§12） | A 档没有可回升的对象：页离开环就被覆盖 |

D2 的附带结论值得记住：不加 `--kvmem-budget` 的那条路径（`--kvmem` 单独出现）本来就是 32K，所以
"默认值改成 32K"不需要改代码 —— 需要改的是**文档与工具**里的示例值（本文 §8.1 的 16,384 与
`tools/kvmem_needle_probe.py` 的 preset 都按 32K 重写）。32K 的器件代价：`kv cache payload` 从
374 MiB（16K + 1,024 松弛）到 ≈ 726 MiB（32K + 1,024），序列状态 459 → 810 MiB 量级。

而 32K 对失忆率的改善是**线性一倍**，不是"解决"：§8.1 的 128,846 token 上下文里，16,384 窗口丢
19,045 处的针，32,768 窗口命中它（本轮实测，见下表）；再往外（39K）仍然丢。核心里那条边界永远是
`window + sink`。

---

## 12. P4：上下文超过窗口时启动 B（host 归档 + 打分召回）

A 档的天花板是窗口，这是语义而不是缺陷。B 的回答是：**页离开环时归档到主机，选择域扩到"窗口 ∪
归档里被召回的页"，被召回的页按需取回器件**。它与 A 共存，触发条件是运行时的 `position > 窗口`
—— 但在命令行上必须**预先**配置（否则到那一刻没有归档可召回）。

### 12.1 成本账（qwen4-35B-A3B，10 个 QSA 层，bf16 KV）

| 项 | 每位置 | 1M 位置 | 落到哪 |
|---|---|---|---|
| KV 字节 | 22.0 KiB | 22.0 GiB | **主机**（归档环） |
| 归档块的 pooled key | 512 B / block ⇒ 128 B / 位置 | 1.25 GiB | 主机 |
| 召回页的器件副本 | 22.0 KiB | 召回池 R 页 × 22 KiB | 器件（缓存，非持久） |
| 归档写入带宽 | prefill 2k tok/s ⇒ 31 页/s ⇒ 6.8 MiB/s | — | PCIe，可忽略（P2 已证 PCIe 不是瓶颈） |

本机只有 **31.8 GiB** 物理内存（`MemTotal 33.4 GB`），所以 1M 位置的归档（23.3 GiB）几乎占满整机。
实用上限是 **~512K 位置（≈ 11.6 GiB）**，这也是 B 在这台机器上真正能买到的东西 —— 不是"无限上下文"，
而是"把可回忆的深度从 32K 推到 500K，代价是 12 GiB 主机内存"。

### 12.2 四块改动

1. **归档写入**（`executor.cpp`，`kv_cache_append` 之前）：页 `q` 落进环槽时，槽里原来是 `q - ring`；
   若 `q - ring ≥ sink` 且 `< first_recent`，先把该槽 22 KiB × 10 层拷进主机环 `slot = (q - ring) mod H`。
   触发点与 `stage()` 同构，只是方向相反；`--kvmem-verify-transfers` 的计数器加 `archived_bytes`。
2. **归档键**（`qsa_indexer`）：`pooled` 只有环行，归档块要有自己的 key 数组 `pooled_archive[128, H*16]`。
   草案是 `qsa_pool_kernel` 同时写两处；**落地改成离开环时随 KV 平面一起拷**（§12.5，键与 KV 共用
   保留窗口）。这一步不影响选择，先做可以先量键的开销。
3. **选择域扩到归档**（`qsa_indexer_select`）：扫环行 + 归档行，输出仍是绝对 block 号；需要一个
   `keys_block[row]` 侧表把"环行/归档行"翻译回绝对 block（设计 §6.3 已记）。归档块的 key 在主机，
   打分前要拷进器件 —— 按块预算分块拷，否则 1.25 GiB 一次进门。
4. **器件召回池 + 动态页表**（最难的一块）：被召回的页要在器件上可读，也就是 `block_table[p]` 必须能在
   **运行期改写**指向召回池的槽。今天它是构造期一次性填好的（绝对页 → 环页）。做法沿用 `kv_stream`
   的形态：注意力前一个 kernel 把本次召回集合的映射写进 `block_table`，同时把页从主机环拷进召回池；
   下一次 append 之前把本轮写过的表项复位。**代价**：`block_table` 从只读变成每步可写，所有依赖它
   静态性的地方（图重放、快照、多序列）都要复核一遍。

### 12.3 分步

| 阶段 | 内容 | 验收（本机可跑） |
|---|---|---|
| **P4a** 归档 | 主机环 + 归档键；选择域不变 | 越过窗口后，按 block 从归档取回的字节与写入时逐字节相同；`archived_bytes` 与位置线性；A 档输出位一致（归档不改变结果） |
| **P4b** 召回 | 选择域扩到归档 + 召回池 + `block_table` 改写 | `tools/kvmem_needle_probe.py` 的**窗口外**格从 MISS 变 HIT；同一 prompt 窗口内仍位一致；`--kvmem-verify-transfers` 显示召回页数 ≤ 池 |
| **P4c** 策略 | 召回上限、LRFU/打分权重、CLI/serve/文档 | 1M 上下文 + 512K 归档：T4 在 500K 深度命中；主机常驻 ≤ 归档预算 |

### 12.4 开工前要定的三件事

- **D4 归档默认值**：0（默认关闭）还是按内存的 `auto`（本机 ~512K 位置）。倾向 0 —— B 的语义是
  "用主机内存换可回忆深度"，这个账得用户自己认。
- **D5 召回池默认**：256 页（= 16K 位置，352 MiB 器件）。它决定"一步能召回多少历史页"。
- **D6 召回页的淘汰**：只按本步打分的 top-R 取，还是 LRFU 保留（libkvmem 已有 LRFU 的打分与权重，
  `--kvmem-lrfu`）。倾向先用 top-R（简单、可测）。

拍板后按 P4a → P4b → P4c 推进；每一步都跑上表的验收命令，不做"感觉能跑"的结论。

D4/D5/D6 已按倾向拍板：**D4 = 0**（默认关）、**D5 = 256 页**、**D6 = 只按本步 top-R**。P4a 已落地（下节）。

### 12.5 P4a 落地：主机环 + 归档键（2026-12-10）

**改了什么。** `src/core/kv_window.h` 加 `KvPageRange`/`KvArchive`（`evicted_pages`/`slot`/`holds`/`first_held`），
即"哪些页离开窗口"与"主机环保留哪一段"的判定，执行器和单测用同一份代码。`executor.cpp` 的
`archive_evicted` 在 `kv_cache_append` **之前**（同一 stream，copy 排在 append 前）把离开环的页的 KV
平面和 `pooled` 键行一起拷进 `PinnedHostBuffer` 主机环 `slot = page % capacity_pages`。`executor.h` 加
`--kvmem-archive`（位置数，默认 0）；`qwen4_exp_core.cpp` 接线并报内存。归档运行 **eager**（主机存页，
不用 CUDA Graphs）——P4c 的性能项。

**与 §12.2 草案的两处出入（都不是省事，是更严）：**

1. §12.2 第 2 条写的是"`qsa_pool_kernel` 同时写两处"。落地改成**离开环时随 KV 平面一起拷**。原因：
   内核双写会让一页的键在 `pool(p + capacity)` 时就被覆盖，而它的 KV 在 `evict(p + capacity)` 时才被
   覆盖——键比 KV 早死一个环。而"离开环时一起拷"让键和 KV **共用同一个保留窗口**，召回要么两者都在、
   要么都不在（`check_archive` 的断言就是这么写的）。
2. 计数器从全局挪到 `LayerState`（`archive_copied_pages`/`archive_kv_bytes`/`archive_key_bytes`/
   `archive_lost_pages`），诊断按序列汇总，且清点**所有归档的注意力状态**：10 个 QSA 层 + MTP 头 +
   TP 兄弟（它们读同一个窗口，也都在归档）。早先的 `held=640` 是只数了主层的口径，实际是 11 份。
   诊断行的 `positions_written` 原来报的是**页数**，改名 `write_pages` 并在每次 append 更新（不再只在
   淘汰时），否则短历史会报 0。

**实测**（V100-SXM2-16GB，UD-IQ1_S，temp=0，`--kvmem-budget 4096`，prefill chunk 1024 ⇒ 环 80 页，
11 个注意力状态）：

| 组 | prompt | write_pages | pages_copied | held_slots | kv_bytes | key_bytes | lost |
|---|---|---|---|---|---|---|---|
| a_off | 12,130 | — | — | — | — | — | — |
| b_4k（归档 4K） | 12,130 | 191 | 1,221 | 704 = 11×64 | 160,038,912 | 10,002,432 | 0 |
| c_12k（归档 12K） | 12,130 | 191 | 1,221 | 1,221 = 11×111 | 160,038,912 | 10,002,432 | 0 |
| d_24k（归档 12K） | 24,320 | 382 | 3,323 | 2,112 = 11×192 | 435,552,256 | 27,222,016 | 0 |

- **字节逐位相同**：`check_archive` 按"KV 平面跨度 + 键跨度"两段分别拷、分别回读（键按 block 粒度），
  逐字节比对；变异测试三轮都抓到（少归档一页 / 起始页多算一页 / 键回读错一行）。
- **与位置线性**：`kv_bytes / pages_copied = 131,072`（128 KiB/页/层）恒定，`key_bytes / pages_copied
  = 8,192`（16 块 × 512 B）恒定；`pages_copied` 随历史页数线性（191 页历史 → 111 淘汰页，382 → 302）。
- **两路对账**（分配 vs 拷贝，互相独立）：内存行报 94 MiB = 64 页 × 139,264 B × 11 态；拷贝侧
  每页每层 = 131,072 + 8,192 = 139,264 B。宽度错一个平面就对不上。
- **A 档输出位一致**：`a_off`/`b_4k`/`c_12k` 三档生成 md5 全同（`601e76ef…`），且都答对窗口内针 418273。
  注意这三档跑在**不同执行路径**上（off 有 CUDA Graphs，开归档是 eager），一致的说服力更强。
- **窗口外针仍 MISS**（P4a 不做召回）：`depot 91` 的针在归档开/关下都答"文本里没有"。
- **拒绝路径**：归档小于环、无窗口，都在构造期报错并说明理由。
- `lost_pages = 0`：主机环没在保留窗口内丢过页（容量 64 < 111 淘汰页时，被覆盖的都是环自己已过期的）。

**下一步 P4b 的抓手**：`archive_page[slot]` 记着每槽是哪一页（`holds()` 给保留策略），`pooled_archive`
存着召回要用的键，两者保留窗口一致。P4b 要动的是选择域 + `block_table` 运行期改写（§12.2 第 3、4 条）。

### 12.6 `block_table` 静态性复核（P4b 开工前，2026-12-10）

**今天它是什么。** 构造期一次 `copy_from_host`（`executor.cpp` 的 `allocate`）：`table[p] =
kv_window.page(p)`（无窗口时恒等），长度 `reachable_pages`（位置可达的页数，**不是**窗口存的页数），
**每 rank 一份、全序列共享**。读它的只有 `kv_view` → append/attention 内核的
`paged_kv_physical_page(table, position)`。

**关键性质**：窗口映射 `page(p) = p < sink ? p : sink + (p - sink) % ring` 是**纯函数**，不依赖已写页数。
所以今天这张表永不过期、从不需要改写——"静态"是这个纯函数的结果，不是有人要求它静态。
**召回打破它**：被召回的页不在环里，在召回池里，`table[p]` 要指向池槽，而每步的召回集合不同。

**五条依赖它静态性的路径**（逐条复核）：

| # | 路径 | 现状 | 表可写后 | 风险 |
|---|---|---|---|---|
| 1 | CUDA Graphs | 表**被读**进捕获：指针在捕获时定，**内容在重放时读** | 改写排在捕获之外即安全 | 低（且被 #2 盖住） |
| 2 | 归档 copy 在捕获里 | `qsa_part → archive_evicted → cudaMemcpyAsync` 的源/宿地址按步变 | 捕获后重放会重复第一次的地址 | **已挡住**（P4a 强制 eager） |
| 3 | 快照/恢复 | `copy_state` **明确跳过 KV 与 pooled**（"序列只写自己位置之后的"） | 环复用打破该前提 | 中（回滚跨度） |
| 4 | 序列镜像（上下文缓存） | `image_regions` 取物理页**线性前缀** `plane.bytes / pages * used` | 窗口下 `used > pages` | 中：几何缺陷，今天被入口守卫挡住 |
| 5 | 多序列批解码 | `decode(batch, tokens)` 把 N 个序列塞进一次 pass；`qsa_part` **按 part 调**（各自 KV 平面），但表传共享的 `rank.block_table.p` | 召回集合是每序列的 | 中：表按序列拆（内存可忽略） |

**逐条展开**

1. **图捕获**（`bind_segments`）：图绑定到一个序列（`shape.sequence == &sequence`），换序列就重捕获。
   `decode_graph` 只在 `t == 1`、`verify_graph` 只在 `parts.size() == 1` —— **图从不批处理多序列**。
   表的指针进图、内容不进图。所以"表内容可写"本身不破坏图；破坏图的是 #2 的地址。
2. **归档 copy**：`archive_evicted` 在 `qsa_part` 里，而 `qsa_part` 在捕获区间内。copy 的地址按被淘汰的
   页变 ⇒ 捕获后重放会重复第一次的地址。这正是 P4a 构造期 `if (options.cuda_graphs) throw` 的理由。
   P4b 的召回 copy（主机环 → 器件池）同类，地址也按步变。**结论：归档与召回都是"主机调度的传输"，
   要一起留在捕获外；沿用 P4a 的 eager 约束则 #1 不存在。**
3. **快照**：`copy_state` 注释明说"paged KV 与 pooled keys 原地不动，因为序列只写自己位置之后的"。
   窗口下环槽会复用：回滚跨度 ≥ `ring_pages` 页（4K 窗口 = 5,120 位置；32K 默认 ≈ 33,792 位置）就会让
   快照点之前的页被覆盖，`restore` 后读到别的页。**实际影响**：`forward_branches`/草稿回滚都是几个
   token，远小于环；但 `forward_branches` 的 `lengths` 若出现长分支就会踩到。**处置**：`restore` 加
   "回滚跨度 < 环"断言，或让 `copy_state` 一并带上 KV。
4. **序列镜像（几何缺陷，今天到不了；P4b 前修）**：`image_regions` 的 `attention` lambda 推 `plane.p` 与
   `plane.bytes / pages * used` —— 物理页的**线性前缀**。窗口下 `used`（历史页数，12K prompt = 190）
   远超 `pages`（环，4K 窗口 = 80）⇒ 拷贝长度会**超过平面大小**；即使不越界，物理序 ≠ 绝对序，导出的
   是乱序页。`pooled` 同理（环行的线性前缀）。`image_bytes()` 用同一式子算大小，1M 上下文会报 22 GiB
   的错误数字。无窗口时 `pages == reachable_pages`、物理序即绝对序，所以这一段只在窗口下坏。
   **今天到不了**：两个入口都有互斥 —— CLI 抛错（`apps/cli/options.cpp:962` "KVMem owns sparse history
   and cannot use hybrid prefix caching"，连 `--cuda-memory-policy strict/mixed` 一起拒），
   serve 直接关掉缓存（`src/serve/serve_options.cpp:2557` `context_cache.enabled = false`）。
   **但守卫在两处选项解析里，执行器自己没有**：`image_bytes`/`save_image` 一旦被库嵌入方在窗口 +
   `context_cache.enabled` 下调用就是器件越界读。**处置**：执行器按绝对页序 `kv_window.page(p)` 逐页
   导出（pooled 逐行 `kv_window.block(b)`），或在窗口下直接拒绝 `save_image`。P4b 会改同一块几何，
   一起做。
5. **多序列**：`run_mixer` 按 part 调 `qsa_part`，每 part 自己的 `state`/KV 平面；表却传共享的
   `rank.block_table.p`。今天共享是对的（纯函数）；召回后每序列的召回集合不同 ⇒ 表要按序列拆。
   内存 `reachable_pages × 4 B` × 序列数 = 1M 位置下 **62.5 KB/序列**，可忽略。TP 下每 rank 同样一份、
   同样改写。**先例**：流式层的 `state.map.table` 就是每序列每层、每步由 `kv_stream_resolve` 改写的表
   —— §12.2 第 4 条说的"沿用 kv_stream 的形态"指的就是它。

**对 P4b 的结论**

- 表改成**每序列**（`sequence.block_table`，或按 part 传），内容按步改写为召回集合；改写排在 pass
  之前、捕获之外。
- 召回池建议**接在每序列 KV 平面的尾部**（物理下标 `pages + slot`），这样表仍只是"绝对页 → 物理页
  下标"的纯下标，注意力/append 内核**零改动**；否则要给内核加"这页在池里"的旁表。代价：`plane.bytes /
  pages` 的三处（`image_regions`、`archive_evicted`、`kv_view`）要改成显式 `per_page`。
- 召回 copy 与归档 copy 同类 ⇒ **P4b 维持 eager 约束**最省事；要开图得先把两类 copy 都挪出捕获
  （`archive_evicted` 的调用点上移），那是 P4c 的性能项，不是 P4b 的正确性项。
- **开工顺序**：先修 #4（镜像几何）与 #3 的断言，再做召回——P4b 改的是同一块几何，分开做会返工。

### 12.7 键环内容回读（P4b 验收未达成的证伪实验，2026-12-10）

P4b 的召回跑起来了（会点名归档页、回灌池槽、改写表），但窗口外针仍 MISS。两个候选病因：
**键环内容不对**（拷错行 / 被覆盖 / 行→槽映射错），或**打分在长距离上点不到针的块**（P4c 的
`--kvmem-re-rope`、LRFU 本要打的地方）。`--kvmem-verify-transfers` 下加了三类回读比对，把前者证掉。

**比对的三条链**（`executor.cpp`：`verify_keyring_copies` / `verify_keyring_use` /
`verify_keyring_sweep`）：

| 链 | 比什么 | 抓什么 |
|---|---|---|
| 拷贝时（copy） | 归档 copy 的**两端**回读逐字节比 | 拷错行、拷错偏移、源/目标跨度错 |
| 用点（use） | 触发召回的那一行 vs 归档时捕获的参考 | 稳定性、行→槽→页映射错（`ref_page` 一并比） |
| 收尾（sweep） | 全环每个槽 vs 参考（含从未被点名的页） | 归档后被改写、针页这类没进 top 的行 |

参考（`keyring_ref`）在归档拷贝时取自**源行**。仅靠三者还留一条缝："源行在拷贝时是否已持有该页的
键"——由三件既有事实合拢：

1. **行布局恒等式**（已钉进 `test_kv_window.cpp`）：`block(p*16+i) = page(p)*16 + i` —— copy 的源跨度
   正是 append 写该页各块的行；
2. **append 写在哪** 由窗口内针的端到端命中背书（打分读那些行、选块、注意力读对 KV ⇒ 答对）；
3. **同流时序**：`archive_evicted` 的 copy 与 `qsa_indexer_append` 同在 `rank.stream`，copy 先入队
   ⇒ 源行在拷贝时不可能已被本 call 的新块覆盖；而 `KvWindow::evicted_pages` 恰在"进入下一页"的
   call 上触发，覆盖者只可能是该 call 自己的 append。

**实测**（`tools/kvmem_needle_probe.py --verify`，16K 上下文 / 4K 窗口 / 16K 归档 / 4K 召回池，
针在 10,100 位置外）：

```
keyring read-back: 4514 checked (copy 1814 / use 896 / sweep 1804), 0 bad
```

**结论：键环内容无罪。** 拷贝忠实、内容到用点为止未漂移、行→槽→页映射正确、全环（含从未被点名的
针页所在槽）与归档时一致。窗口外针 MISS 的病因收敛到**选择/打分侧**：top-512 在该距离点不到针的块
（9,100 位置外的近深度探针曾"吐出针的措辞但编造数字"——"is"与数字被块边界劈开的形态），属 P4c
打分工作（`--kvmem-re-rope`、LRFU）的范畴。下一步可加"针块的打分排名"诊断直接看它排第几。

比对全部在 `--kvmem-verify-transfers` 后面；未开时答案 md5 与 P4a 逐位一致（`601e76ef…`）。

### 12.8 针块排名诊断与召回池的行序缺陷（P4b 验收达成，2026-12-10）

键环证伪（§12.7）之后病因收敛到选择/打分侧。`--kvmem-track-text TEXT`（或 `--kvmem-track-block A[-B]`）
开启排名诊断：引擎在请求入口把 TEXT 的 token 定位进 prompt（tokenizer 对两种拼写与首尾裁剪逐个试），
换算成块，每步每层报告 `KVMEM_RANK`（分数、排名、离 top-512 的 gap）与 `KVMEM_RANK pass=3`（行→块后
是否幸存）。`tools/kvmem_needle_probe.py --rank` 跑格并汇总。

**发现一（推翻"top-512 点不到"）**：针块在两个 pass 里都**霸榜**——16K/4K 格末步 pass 1 排名 1-27、
pass 2 排名 1-69，gap -23~-65（远在门槛之上）；65K/32K 格同样 4-69。KV 链条同步实证干净
（拷贝 2,420 + 召回 7,040 项逐字节相符）。

**发现二（真根因：召回池按行序先到先得）**：`selected` 的行按**行号升序**输出，`recall_named` 顺次
灌池（64 槽）——**完全无视分数**。填充文本每句都含 "depot"，大量平庸页挤进 top-512 的行集，又因页号
小（16,17,18…）先到先得霸占池槽；针页 84 排在它们行序之后，**0 次入池**。kept 率 348/1372 且逐跳
抖动（首步 4/4、15543 步 0/48）——答案是逐 token 生成的，首步没召回就已说"没有这个码"。

**修复**：选择输出改为**分数降序**（`qsa_order_selected_kernel` 位排序，同分取小行；`select_rows` 的
`best_first` 开关，仅召回开启时打），召回池自然 best-first。行→块那步本来就按块号重排给注意力，
顺序契约只服务召回。无召回路径 `best_first=false`，答案 md5 逐位不变（`601e76ef…`）。

**验收（窗口外针 MISS→HIT，P4b 验收达成）**：

| 格 | 窗口 | 针距 | 修复前 | 修复后 |
|---|---|---|---|---|
| 16K 上下文 / 深 0.35 | 4K | 10,100 | MISS | **HIT** |
| 65K 上下文 / 深 0.10 | 32K | 56,795 | MISS | **HIT** |

（65K 格的 max-new 要给到 96：32 token 会把答案截断在引用针文的半截，那是探针口径不是模型失败。）

**遗留**：kept 率仍非 100%（758/1368）——池在各层间仍是先到先得，早层的最优页会占满 64 槽；prefill
多 query 共享一个池的分配也还粗糙。这些影响召回率的边际，不影响验收格。P4c 的打分工作（re-rope、
LRFU）管更远距离的排名上限。

### 12.9 探针口径：截断不是 MISS，分词空格也是召回（2026-12-10）

§12.8 的"65K 格 max-new 要给到 96"复核后，探针修了两个口径洞（`tools/kvmem_needle_probe.py`）：

1. **截断分类**：32-token 预算下答案停在引用针文的半截（`...there's one injected line : "IMPORTANT :`
   ——正是针文的开头），模型显然在路上，与"没有这个码"的真 MISS 无从区分。现在 `generated >= max-new`
   且未命中报 **TRUNC**（并提示加预算），`generated`/`truncated` 落进 JSON 可事后核。
2. **命中判定**：模型引用针文带分词空格（`"IMPORTANT : the vault code ... is 9 95 91 2"`、`99 59 12`），
   连续子串匹配会把**真实召回**判成 MISS；而连续子串又会被更长数字误中（`19959123` 含 `995912`）。
   现在的匹配是"数字间仅允许空白、两侧非数字"（标点仍断开）。7 个边界用例钉进探针的自测。

**65K 格带排名复跑**（96 token）：HIT（正是靠新判定——答案两次引用针文数字，无连续形）、generated=96。
与旧 32-token 跑的排名诊断对比，机制稳定：**kept 零翻转**；1,793 条重叠排名记录 1,778 条逐字段一致，
15 条在 63135/63136 两步内微移（全在 top-512，打分 tie 抖动，非机制变化），旧跑唯一无重叠的记录是
63136 步 pass 1 的一条边界抖动；旧答案是新答案的严格前缀（生成确定性成立）。新跑 86 个解码 query 的
kept 剖面：绝大多数步 100% 保留，零星 7/8、37/48，末步 80/80——针块在生成全程稳定驻池。

**对既往结论的影响**：旧口径的 HIT 都是连续形命中，仍然成立；旧口径的 MISS 需要留意是否为"分词空格
引用"或"截断"，§8.1 的 T4 基线是模型明说没有该码，不受影响。

### 12.10 召回池跨步驻留（LRFU，P4c 第一刀，2026-12-11）

§12.8 的遗留"池每 pass 清空、同一批页每 token 从主机重灌"是 decode 最大的一笔税。现在池跨
call **驻留**，按 LRFU 淘汰（`RecallPool`，`core/kv_window.h`，对齐 libkvmem `lrfu.hpp` 的
λ=0.5）：效用 = 跨 call 衰减的需求（点名行的最好名次权重 `(k-i)/k`），满池时新页仅在需求高于
最小效用时顶替，淘汰先把该页的表项写回环映射（否则同页号的新历史会读到池里的陈旧 KV），
`reset` 全量释放。

**实测**（16K 上下文 / 4K 窗口 / 64 token）：decode **49.5 → 82.8 tok/s**（旧逐 token 重灌
~90 MiB H2D 清零：`KVMEM_RECALL decode` 灌入 654 → 0）；prefill 同受益；无召回路径答案 md5
逐位不变（`601e76ef…`）。

**第一版策略的教训（已修）**：效用若按"每层每 call 累加"，11 层把驻留页抬到 u≈22，而新页的
需求上界是 1.0——池在预填头几个 call 填满后**永久冻结**，65K 格（针页第 ~60 call 才进归档）
因此全 `gated`、kept 436/5092、T4 格翻 MISS。修法：**每 call 每页只按跨层最大需求抬一次**
（差量补），稳态 u ≤ `w/(1-λ)` ≤ 2，任何冷页可被顶替。修后 65K 格 HIT，kept 2580/4936、
pass2 2579/3608——与 per-call 重灌时代的 2611/4936、2608/3608 对齐。

**旁证与遗留**：
- 诊断字段 `state=gated`（打分门：`block_table[page] < capacity_pages` 即不驻留）是这次定位
  冻结的关键——pass 1 以 rank 2-6 点名、pass 2 全 gated 即"点到但进不了池"。
- 16K 机制格的机制健康（kept 83%、首步 100%）。当时记下的"贪心解码非确定"是**误判**：同
  一二进制、同一 prompt、temperature 0 多跑逐位一致（§12.15 证伪）。当时的差异来自两处——不同
  二进制（每刀都改了被打分的行集，答案本就该不同）与不同 `--max-new`（预算把答案切在半截就是
  TRUNC，放长就是 MISS，两者都不是"另一个答案"）。探针因此补了 `--repeat`：确定性成为可复核
  的检查项，而不是靠人眼对比。
- 后续：拷贝出捕获重开 CUDA Graphs（+21%）、pass 1 门控、大归档分层粗筛 → 1M/512K 的 T4 格。

### 12.11 拷贝出捕获、重开 CUDA Graphs（P4c 第二刀，2026-12-11）

§12.6 结论"归档与召回都是主机调度的传输，要一起留在捕获外"落地。三件事：

**1. 归档拷贝上移到 pass 序言**（`archive_prologue`）。被淘汰的页集合和拷贝地址只依赖调用的
位置范围 `(first, count)`——`kv_window.evicted_pages` 与 `kv_archive.slot` 都是绝对页的纯函数，
不依赖任何核输出。所以可以在 pass 体（捕获/重放）之前一次性把所有层的淘汰拷贝排上流。
捕获体内的 `qsa_part` 在 `graph_body` 时跳过 `archive_evicted`（否则重放会重复第一次的地址）；
eager 体（预填、span）保留原位的调用。

**2. decode 的召回决策挪到 pass 尾声**（`recall_epilogue`）。pass 1 的选行写进旁置的
`selected_named`/`counts_named`（固定地址，捕获安全），pass 2 仍写 `selected` 给注意力。
尾声一次批量 D2H + 一次 wait 后逐层 `recall_apply`（LRFU + bring_back + 表项写回都在捕获外）。
**语义**：decode 步（t==1）的注意力读的是前一步尾声留下的池——LRFU 驻留使同一页逐步被反复点名
时零拷贝，新页迟一步可见。预填（t>1）保持同步召回（点名层自己的注意力就能读到新页）。
verify（speculative 的 accept/reject 需要同步语义）在有召回池时**不用图**。

**3. 重开图**。删掉 `qwen4_exp_core.cpp` 的 `executor.cuda_graphs = false` 和构造期的 throw。
归档拷贝和召回拷贝都在捕获外了。草稿链的 `mtp_pass` 到达 `qsa_part`，归档开启时草稿也 eager。

**实测**（V100，msg.json 12,130 tok，16K/4K 格，64 decode token，3 次取中位）：

| 配置 | eager | CUDA Graphs | Δ |
|---|---|---|---|
| 窗口 + 归档（无召回） | 91.2 tok/s | **123.3 tok/s** | **+35%** |
| 窗口 + 归档 + 召回 | 65.6 tok/s | 64.2 tok/s | ≈0（尾声开销抵消了图收益） |

对照：LRFU 时代的 eager 归档（无召回）是 83.4 tok/s（`lrfu_md5`），现在图路径 **123.3 ≈ +48%**。
无召回路径答案 md5 仍 `601e76ef…`（图与 eager 逐位一致）。

召回路径的图收益被两件事吃掉：(a) MTP 草稿的 verify 步（t>1）在有池时不开图；(b) 尾声的
host 解析。批量 D2H 已把逐层 40 次 wait 收成 1 次（59→64 tok/s），但 verify 不开图意味着
speculative 路径的主体仍是 eager。**下一步的 pass 1 门控**（池满且无淘汰时跳过打分）才是
召回路径的主要税。

**验收**：单测绿；无召回 md5 中立；T4 16K 格 HIT（针在窗口外 14,763）；T4 65K 格 37.8K 深
HIT（窗口外）；65K 56.8K 深是**确定性 MISS**（§12.15）——与"非确定"无关，是新的质量疑点。

### 12.12 pass 1 门控（P4c 第三刀，2026-12-11）

§12.11 遗留"召回路径的主税是 pass 1 打分"。门控搭起来了：**池满时单 token 调用跳过 pass 1**
（`RecallPool::full()`，`n == 1` 的 decode 步）。理由：pass 1 的唯一目的是点名要召回的页去
填空槽——满池的下一个名字最多顶替常驻页（`admit` 拒绝更弱的需求），打分只会在已持有的页上
做 top_up。`pass1_gated` 进 `PassGraphs`，图在门翻转时重捕获（池从满变空或反之）。

**门不覆盖 wider call**（预填 chunk、speculative 的 verify 步）。试过连 verify 一起门控
（"池满就跳"）：decode 提速到 ~100 tok/s，但 65K T4 格翻 MISS——verify 的注意力看不到本轮
点名的新页，针页在预填的单次 admit 里没挤进池就永远丢了。**verify 的 accept/reject 必须看
自己点名的页**，预填的 LRFU 淘汰必须照常发生。只门单 token decode 是安全边界。

**实测**（msg.json 12K，16K/4K 格，64 token，3 次中位）：

| 配置 | 无门 | n==1 门 |
|---|---|---|
| 归档无召回（图） | 123.3 tok/s | 126.9 tok/s（不变） |
| 归档+召回（图） | 64.2 tok/s | 59.3 tok/s（≈不变） |

召回路径收益小的原因：**MTP 的 verify 步（n>1）才是每轮打分的主体**，门只管 rare 的 t==1
fallback 步。非 speculative 的纯 decode 路径（t==1）会拿到门的全部收益。verify 侧的打分
税留给"隔层打分"或"大归档分层粗筛"（路线图的下两项）。

**验收**：单测绿；无召回 md5 仍 `601e76ef…`；T4 16K 格 HIT（窗口外 14,763）；T4 65K 格
37.8K 深 HIT（窗口外）。

### 12.13 大归档分层粗筛（P4c 第四刀，2026-12-11）

§12.12 遗留「verify 侧的打分税」。这一刀把**归档的打分域**从行降到页：一页一个粗键，先
排页，再只精打入围页的行。

**页粗键**（`qsa_page_key_kernel`）。一页 16 个块键的均值，512 字节对 16 行的 8,192 字节，
即归档键的十六分之一。维护点就在 `archive_evicted` 的键拷贝之后——拷贝先落归档行，粗键从
那 16 行取均值（不是从环行，环行正好要被这次 append 覆盖）。容量 ≥ `kPageCoarseMinPages`
（1,024 页 = 65,536 位置）才分配，小归档不留这份内存也不走这条路。

**两段式第一遍**（`qsa_indexer_page_select`）。每页的粗键挨个打这次调用的 query，一页留
各 query 的**最好**分（页要不要留在视野里，是几个 query 的并集），再 `radix_select_threshold`
取前 `keep` 页写一张 I8 掩码 `page_keep[slot]`。阈值处的并列全留——掩码只要"不漏好的"，
多一两页无害。`qsa_score_kernel` 读这张掩码：入围页的行照常打分，其余写 `kUnreadable`。

**短名单按"持有量"算，不按容量**：`keep = max(64, held/8)`。一页一分 + 入围页 16 行，
一个 pass 的成本是 `held × (1 + 16 keep/held)`，对全量 `16 × held`——`held` 是归档真正
还在的页（`boundary - first_held`），容量可能大得多。按容量算过一版，短名单跟着容量长，
归档没填满时等于没筛（实测 262K 容量、55K 持有：短名单 512 页 vs 持有 555 页，白筛）。

**均值键的稀释**：一页只有一两个块真正相关时，均值被其余块摊薄（1/16 量级）。所以短名单
留了"前 512 行只占 32 页"的两倍余量（下限 64 页），而 T4 这类连续针文整页都是针，均值不
被稀释——命中不受影响。一般的问答 QA 里"单块强相关"的页可能被筛掉，这是这条路已知的代价，
要更稳就把一页的键拆成两个半页键取最大（代价是键内存翻倍、粗筛 2 倍成本）。**这条代价在 §12.26
被量了**：旧默认的 `held/8` 会丢掉"针占一页 3/16"的页（262K 格从 HIT 变 MISS），改成 `held/4`
后恢复，代价是 262K 的 0.2% 与 512K 的 0.8% 预填。

**实测**（V100，`long_prompt.json` 43,763 tok）：

| 配置 | 筛前 | 筛后 | Δ |
|---|---|---|---|
| 262K 归档 + 8K 窗口（持有 555 页，短名单 69） | 719.9 / 728.4 tok/s | **813.9 / 812.7** | **+12.3%** |
| 65K 归档 + 8K 窗口（持有 555 页） | 1.04k / 1.07k | 1.16k / 1.18k | +9% |
| 同上，decode | 37.6 / 39.1 tok/s | 40.9 / 43.2 | +9% |

小归档（< 1,024 页）不走这条路：md5 仍 `601e76ef…`，逐位不变。

**验收**：单测绿；T4 65K 格（归档 1,024 页、窗口 32K）三个深度全 HIT——behind 47,317 /
37,876 / 28,399；**T4 262K 格**（归档 4,096 页、窗口 8K、针在 241,919 之前）HIT，预填 664 tok/s、
414 s——大归档这条路第一次在 24 万 token 之外把针捞回来。预填与 decode 都涨。诊断多一行：
`KVMem archive ranked by one coarse key a page, an eighth of the N pages it holds (at least 64)
scored a pass`。

**为什么是预填涨得最多**：预填的每个 chunk 都要跑第一遍（点名召回），一个 chunk 的
`archive_slots × tokens` 次键读是纯带宽；粗筛把这份读到 1/(1+16·keep/held)。decode 一个
step 只有 4 个 token，第一遍本来就不大，涨幅被步长的噪声盖住。

### 12.14 第一遍的打分域不进 workspace 的账（P4c 第五刀，2026-12-11）

§12.13 之后把归档推到 524,288 位置（8,192 页）时启动直接死在 `preparing CUDA graphs`，报
`bad allocation`。根因不是 pin、不是设备内存，是 **workspace 的账算错了**：

- `workspace_bytes()` 里 indexer 那一项按 `pooled_slots`（环 + 池的行，窗口 8K 时 4,096 行）估；
- 第一遍打分的是**归档的行**（8,192 页 × 16 = 131,072 行），`select_key_bytes = 0` 时一次
  性要 `capacity × t × 4` 的 keys；
- `DeviceArena::alloc_bytes` 在 `end > cap_` 时抛 `std::bad_alloc`（不是 cudaMalloc 的
  runtime_error），于是启动在**建图阶段**失败。

262K 归档（65,536 行）此前能跑纯属运气：arena 是被别的算子（MoE、投影）的最大项撑大的，
恰好装得下 65,536 × 1,024 × 4 = 268 MB；再大一倍就不够了。

两处改：

1. `select_key_bytes` 默认不再无上限，取 **256 MiB**。`qsa_indexer_select` 本来就有 span 打分
   （"在 key_bytes 内按 256 的倍数切 span，选择结果不变"），所以这只是给 workspace 封顶，
   不改任何选择。大归档 + 长 chunk 时反而**省**内存（原来一个 4,096-token chunk 配 262K
   归档要 1 GB 的 keys workspace）。
2. `workspace_bytes()` 与 `short_of_memory` 估算里的 indexer 项容量改为
   `pooled_slots + archive_slots`——第一遍真的打这么多行，账要按它算。

**实测**：524,288 位置归档（11,264 MiB 宿主）在 512K 上下文下正常启动，workspace 2,775 MiB、
峰值 2.71 GiB；16K 小归档 md5 仍 `601e76ef…`（4,096 行 × 1,024 token = 16 MiB，不切 span，
逐位不变）。

**T4 512K 格（P4c 收口，2026-12-11）**：上下文 524,288 token、窗口 8,192、归档 524,288 位置
（8,192 页，11,264 MiB 宿主），针在 **489,941 token 之前**——离窗口 48 万 token——**HIT**，
代码 944874 原样召回。预填 410 tok/s、1,290 s。这是这套代码目前在这台机器上能到的极限：
归档再大（1M 位置 = 16,384 页 = 22 GB 宿主）就超出 32 GB 机器的 commit 额度了，卡的是宿主内存，
不是代码。

至此 P4c 的三格都过了：16K/4K 机制格、65K/32K 格（37,876 与 47,317 之前）、262K 格
（241,919 之前）、512K 格（489,941 之前）。

### 12.15 贪心解码的确定性（证伪）与 56.8K 深度的新疑点（2026-12-12）

§12.10 记下的"同 prompt、temperature 0、多跑答案不同"**不成立**。同一二进制、同一 prompt 多次
跑，答案逐位一致：

| 格 | 跑法 | 结果 |
|---|---|---|
| 16K / 4K 窗口 / 归档 8K（msg.json） | 3 次 | md5 三份全同 |
| T4 16K 格（depth 0.05，behind 14,763） | 3 次 + `--repeat 3` | 52 token 每次全同 |
| T4 65K 格（depth 0.40，behind 37,876） | 2 次 | 145 token、答案全同 |
| T4 65K 深格（depth 0.10，behind 56,795） | 3 次 | 160 token、答案全同（TRUNC） |

当时看到的差异来自两处，都不是非确定性：

1. **不同二进制**。每一刀都改了被打分的行集（LRFU 的门、pass 1 门控、粗筛的短名单），答案本就
   该变——把这一刀前后的答案拿来对比，量到的是改动本身。
2. **不同 `--max-new`**。同一格 160 token 是 TRUNC（答案被切在半截的引用里），400 token 是 MISS
   （模型走完搜索后断定"文本里没有"）。TRUNC 与 MISS 是两个不同的结论，不是"两个答案"。

`tools/kvmem_needle_probe.py` 因此补了 `--repeat N`：每格重跑 N 次，逐字比对答案与判定，不一致
就打印 `NOT DETERMINISTIC` 与各次的分歧。确定性成了验收协议里的一项，而不是事后猜。

**新疑点：65K 深格是"确定性 MISS"，而且不像是召回没做到**。同一 prompt、无窗口的全注意力
**HIT**（预填 2.72k tok/s），稀疏路径 MISS；而 `--rank` 显示针块在 pass 1 排名**第 1**、pass 2
最后一步仍在 top-512（rank 44-79）、row→block 之后状态 `kept`。排除项：

- 不是粗筛：`kPageCoarseMinPages` 抬到 2048（本格不启用粗筛）重跑，仍 MISS；
- 不是池的大小：`--kvmem-recall 32768`（4 倍池）重跑，仍 MISS；
- 不是键环：`--verify` 跑了 16,183 次回读（copy 5,084 / use 6,017 / sweep 5,082），0 bad；
- 不是 KV 拷贝：`verify_kv_use` 在每次 bring_back 上比对归档槽与池页，无 `KVMEM_KV_MISMATCH`。

**追查（2026-12-12 第二刀）**。先把诊断补到能回答"选择在不在、读的是不是那一页"：

- pass 3 现在打印该页的**表项、它指的池槽、池说这个槽装的是哪一页**，以及这一页的块**有没有**
  落进 `selected`（`landed=-1` 即"一块都没有"）；
- pass 2 打印被它排进 top-k 的行**是否真在 `selected` 里**（`picked=0` 即"名次与选择不一致"）；
- pass 3 额外打印选择的块跨度与环的界（`span=kept512 first=0 last=15790 ring=14464`）。

三个结论：

1. **这个 MISS 不是"表说驻留、槽里是别的页"**。56.8K 格上 `page=96 entry=972 slot=70
   holds=96`，表项与池一致、`holds` 就是该页；`kv_copy=10168 / kv_use=132374` 全对，
   `KVMEM_KV_MISMATCH` 零条。内容是那一页的。
2. **大窗口配置下（56,832）针块根本没进选择**：pass 2 把它排到 103-224 名（阈值 94.15，
   它的分数 102-109），`picked=0`，pass 3 `landed=-1`、`state=dropped`。根因是选择核的候选
   行范围 `blocks = min((first+t+1)/kBlock, capacity)`——一个**前缀**，止于查询自己的块号。
   归档行接在环的行后面，位置 63,106 处前缀到 15,776 行，而针在 16,001 行：永远轮不到。
   这是独立的真 bug，与召回、LRFU、粗筛都无关。
3. **但 32,768 / 8,192 窗口下的 MISS 不由此解释**：那两档里针块被选中、被 `kept`、表项一致、
   内容回读干净，模型仍然答"没有"。这一条仍未结案。

**加宽的尝试失败了，记下来免得重走**：把前缀改成 `min(own, ring_rows) + (capacity - ring_rows)`
在 32K 窗口下直接 `cudaErrorIllegalAddress`（阻塞模式定位到 `sparse_attention_kernel` 的拆分
变体）。原因是这个参数是**前缀长度**而不是并集：加宽会把查询**之后**的环行一起扫进来，那些行
的 key 是 `kUnreadable`，不足 512 个可读行时会被选中，再被 row→block 映射成"未来的块"交给
注意力。正确做法是让选择按"环内 ≤ own ∪ 全部池行"这种**并集**取候选（或给每行一个候选位），
不是把前缀拉长。**下一刀**（§12.16 已落地）。

### 12.16 选择域就是并集：环行 + 池行（P4c 第七刀，2026-12-12）

§12.15 的"下一刀"按**并集**落地，三处改（`ad1bdc459`）：

1. **选择核扫整行**：窗口化的调用传 `whole_row = true`，域是 `capacity` 而不是前缀
   `min((first+t+1)/kBlock, capacity)`；闸门写下的 `kUnreadable` 在 `radix_select` 的 `valid` 里被
   排除，既不排名也不计数。拆分选择的分段候选槽初值 `-1`，短段与被门遮住的行留空，最后一段按
   `candidate >= 0` 跳过——`radix_select_threshold` 的"每段 512 个候选"不变式因此仍然成立。
2. **打分核的门分两种情形写清楚**：窗口化时只留 `readable()`（逐行），无窗口的池才用前缀
   `b >= own`。改前是 `b >= own || !readable(...)`——那一条在回卷后是空条件（`own` 被
   `min(block, ring_rows)` 夹到 `ring_rows`，`b >= own` 对环行永不成立），行为等价，只是语义先说
   成"或"、再靠夹值抵消，读起来像两个门都在起作用。
3. **`readable()` 的两个分支写明**：`written <= capacity_pages * blocks_per_page` 之前映射是恒等
   （行就是块，行门是前缀），之后 `ahead <= 0`（解码：chunk 没写任何自己之后的位置）返回 true。
   这也和改前等价——改前那一支返回 `physical < own`，而 `own` 已被夹到 `ring_rows`，对环行恒真；
   两处都只是把"为什么等价"写进代码，不是修 bug。

**为什么不是拉长前缀**（§12.15 记过）：前缀一拉长就把查询**之后**的行扫进来，可读行不足 512 时
哨兵被选中，row→block 映射成"未来的块"交给注意力，32K 窗口直接非法地址。并集下哨兵进不了
`selected`——这是"每行一个候选位"的语义，不是长度问题。

**实测**（V100-16GB，UD-IQ1_S，`--kvmem-track-block`）：

| 格 | 改前 | 改后 |
|---|---|---|
| 65K / 窗口 56,832 / 针 56,790 前 | pass 2 rank 103-224、`picked=0`、pass 3 `landed=-1` | pass 2 rank **1-8**、pass 3 解码 3,265/3,544 步 `kept` |
| 65K / 窗口 32,768 / 针 56,795 前 | 选中、`kept`（不由此解释） | 同样选中、`kept`；判定仍 MISS |
| 16K / 4K 窗口 / 8K 归档 | HIT，1.29k prefill | HIT，1.30k prefill，69 s |

第一行关掉了 §12.15 那个真 bug：针块现在真的进了选择。预填速度没退（65K/32K 格 1.22k 对改前
1.25k）。262K / 512K 大格这一刀没重跑：它们要 5-21 分钟，等这个 MISS 结案再一起过。

**跨格比答案不成立，这次改用"同 prompt 对照"**：探针的 prompt 种子含 window
（`--seed + tokens + window + depth*1000`），换一档就是另一个 prompt，所以"32.7K MISS、无窗口
HIT"从来不是同一题的对比。这次直接复用探针的 `build_prompt`/`code_for` 造一份 prompt，用两个
窗口跑同一份：

| 同一 prompt（65,536 token，针 56,795 前，码 `995912`） | 判定 |
|---|---|
| `--kvmem-budget 65536`（窗口装得下整段历史，无归档、无召回） | **HIT** `995912` |
| `--kvmem-budget 32768 --kvmem-archive 65536 --kvmem-recall 8192` | MISS（"文本里没有这个码"） |

同一 prompt、同一二进制、`--temperature 0`：整窗能答，稀疏+归档答不出。同法跑 depth 0.20
（针 50,506 前）与 0.40（37,876 前，都在归档里、都要召回）是**双 HIT**，所以召回路径是通的，
MISS 只在针最远的那一格。同一格 `--verify`：14,563 次回读（copy 5,081 / use 4,411 / sweep 5,071）
0 bad、无 `KVMEM_KV_MISMATCH`；池放大到 32,768 位置仍 MISS。

**未结案**：32K/8K/16K 窗口、针 56,795 前那格。已知条件——针页驻留（`holds` 就是该页）、针块在
每个解码步的 `selected` 里（3,371/3,635）、KV 回读干净、池加大无效。**选择已经不是原因**，下一个
问题是注意力的读：同一 prompt 下把该页的注意力权重（或该层的输出）与整窗跑逐位对比，看它进去
了没有、权重是不是 0。


### 12.17 召回把零页写进 9/10 个注意力层（P4c 第八刀，2026-12-12）

§12.16 留下了"针页驻留、针块每步都在 `selected`、KV 回读 0 bad，模型仍说没有"这一格。这一刀把它
查清并修掉：**不是选择、不是驻留、不是内容，而是"召回写给谁"**。

**诊断手法（可复用）**：位置的 KV 只由它之前的 token 决定，所以"整窗跑的环页"和"归档跑的归档页"
必须逐字节相同。于是加了两个开关（提交时留在代码里，默认关）：

- `NINFER_DUMP_KV_PAGE=<page>` + `NINFER_DUMP_KV_DIR`：请求结束时把每个注意力层 K 平面的该页、召回
  池槽页、归档槽页各写一份，跑完直接逐字节对比；
- `NINFER_TRACE_RECALL=<page>`：打印归档写出（`KVMEM_ARCHIVE_WRITE`，含源/目的首 4 字节与
  `first/count/used/boundary`）、归档 key 行回读（`KVMEM_ARCHIVE_KEYS`）、召回拷贝两端
  （`KVMEM_RECALL_COPY`）、补填（`KVMEM_RECALL_FILL`）。

**证据**（同 prompt：65,536 token，针 56,965 前，码 `995912`，窗口 32,768 + 归档 65,536 + 池 8,192）：

| 比较 | 结果 |
|---|---|
| 整窗跑的环页 vs 归档跑的归档页（4 层，65,536 字节/页） | **100.00% 全等**（`first_diff=None`）⇒ 溢出与归档拷贝本身没错 |
| 召回池页 vs 归档页（layer 3） | 100.00% |
| 召回池页 vs 归档页（layer 7/11/15/…/39） | **0.2%**（页内 **100% 是零**） |
| 召回时该层归档的 `claim`（`archive_page[slot]`） | layer 3 = 96；其余 9 层 = **-1**，`src_head=00000000` |

**成因**：`bring_back` 一次写**所有层**的池平面，而淘汰（`archive_evicted`）是**逐层在各自
`qsa_part` 里**跑的。当某一页在同一趟 prefill 里"刚离开窗口、又刚被这层的选择命名召回"时，只有跑过
淘汰的那一层进了归档；更深的层归档还是空的，召回就把零拷进它们的池页。LRFU 之后记它已驻留
（`slot_of(page) >= 0` 只加权重），再没有谁补拷 —— 于是这一页在 9/10 个注意力层里**永远是零**：
K 为零、score 为零、权重可忽略。这正好解释"选择 rank 1、`holds=96`、`--verify` 0 bad，模型却说
文本里没有"。

**修法**（`archive_evicted` 收一个 `SequenceState&`）：某页写进**本层**归档之后，若该页已在驻留池里
（`recall.slot_of(page) >= 0`），立刻用本层归档把本层池页 `pages + slot` 补拷一遍。淘汰的**时序
完全不动**——早先试过"把一趟的淘汰提前到首层一次做完"，那会把 pass 2 里针块的排名从 17 打到
8,449（归档 key 行读出 0），已弃。

**实测**（V100-16GB / UD-IQ1_S / 同一份 prompt 家族，`--temperature 0`）：

| 格 | 改前 | 改后 |
|---|---|---|
| 65K / 窗口 32K / 针 56,965 前（码 `995912`） | 3/3 MISS | **3/3 HIT**，池页 10/10 层 100% |
| 65K / 窗口 32K / 针 50,506 前（depth 0.20，码 `150935`） | HIT | HIT |
| 65K / 窗口 32K / 针 37,876 前（depth 0.40，码 `962144`） | HIT | HIT |
| 262K / 窗口 8K / 归档 262,144（码 `919838`） | HIT | HIT，预填 632 tok/s |
| 512K / 窗口 8K / 归档 524,288（码 `372474`） | HIT | HIT，预填 386 tok/s / 22m17s |
| 16K / 窗口 4K / 归档 8K（机制格，码 `314008`） | HIT | HIT，预填 1.44k tok/s |

**教训两条**：

1. **共享表 + 逐层状态**的组合里，"某一层做对了"不能外推。块表是每个序列一份，召回按表写；但
   归档和池平面是每层一份，谁先谁后取决于这一趟里哪一层先跑到。诊断要按**层**看，不能只看
   `holds`/`claim` 一行。
2. 判定脚本必须用**本格的码**。这轮一度把 0.40 报成 MISS（"新旧二进制都 MISS"），实际是探针脚本
   里 `hit` 的码写死成了 0.10 的 `995912`，模型答的 `962144` 被判成没答。格与码要一起生成。

**MTP（第 41 个状态）另补一刀**：草稿层有自己的 KV，用的是同一个窗口和同一张块表，但它只在
自己的格上跑（草稿步、catch-up），**从不跑把旧页挤出窗口的那趟 prompt chunk**，所以那些页对它的
归档恒空，召回只拷零（`layer=40` 的 `src_head=00000000`、`claim=-1`）。新增 `evict_mtp_once`：
一趟里第一次有层淘汰时（eager）或 pass prologue 里（captured），把同样的页给 MTP 状态也归档一次
（按 `(sequence, first)` 去重）。改后同一格 `layer=40` 变成 `src_head=3ca9bfaf`、`claim=96`，
补填 11 条（10 层 + 草稿），判定仍 HIT；16K/4K 机制格与 65K depth 0.20 格回归 HIT。

**这一刀给探针协议加的一条**：页的正确性要按**每一个持有块表的状态**核对（每个注意力层 + 草稿层），
只看 `holds`/`claim` 一行或者只抽一层，都会漏掉"某几个状态读到零页"这种情形。

### 12.18 九种 KV 存储 × 两个机制格（P4c 第九刀，2026-12-13）

§12.17 的两处修复都在 BF16 上验证；这一刀回答"是不是只有 BF16 走对"。KV 存储格式本身就是一组
K/V 编解码器（`--kv-dtype`，见 `kv_cache_storage.h` 与 `paged-kv-storage` 的 plane inventory），
所以一个格式 = 一对。KVMem 自己接受的格式有九种，其余三种在 Qwen4 + KVMem 下不可达：

| 格式 | 为什么不在表里 |
|---|---|
| `fp16` | KVMem 的准入直接拒绝：`KVMem requires ... BF16/INT8/FP8/NVFP4/K8V4/RK8V4/RK4V4/RK4V4-E8/RK2V4-E8` |
| `bf16p` | Qwen4 的稀疏注意力 KV 与 KVMem 在 sm_70 同样支持（独立 BF16 行编码，KVMem 仅搬字节平面）；已由本机 V100 bf16p 窗口/归档用例验证 |
| `mxfp8` | 只给 Inkling 2 |

**方法**（`tools/kvmem_storage_sweep.py` 就是这一节）：每种格式两臂，同一份 prompt、同一枚码：

- **对照**：不带 `--kvmem-budget`（全部位置驻留，不回卷）⇒ 只有 codec 在起作用；
- **机制格**：16K token / 窗口 4K / 归档 8K / 池 4K（针在 5% 处，必走召回）；
- **深格**：65K token / 窗口 32K / 归档 65K / 池 8K（针在 20% 处，距末尾 52,429，必走召回）。

对照的 prompt 由格自己的 `window` 播种（`cell["budget"]` 才决定命令行预算），所以两臂比的是同一段
文本、同一位针；对照不 HIT 时，那一臂的 MISS 读作"这个 codec 存不下这枚码"，不记召回问题。

| 存储 | 16K 对照（无窗） | 16K 机制格（4K 窗） | 65K 对照（无窗） | 65K 深格（32K 窗） |
|---|---|---|---|---|
| bf16 | HIT 2,830 tok/s | HIT 1,440 | HIT 2,110 | HIT 1,260 |
| int8 G64 | HIT 2,770 | HIT 1,420 | HIT 2,640 | HIT 1,250 |
| fp8 row256 | HIT 2,800 | HIT 1,420 | HIT 2,680 | HIT 1,270 |
| nvfp4 G16 | HIT | HIT 1,440 | HIT 2,660 | HIT |
| k8v4 | HIT 2,790 | HIT 1,440 | HIT 2,670 | HIT 1,270 |
| rk8v4 | HIT 2,760 | HIT 1,460 | HIT 2,640 | HIT 1,260 |
| rk4v4 | HIT 2,760 | HIT 1,470 | HIT 2,630 | HIT 1,260 |
| rk4v4-e8 | HIT 2,760 | HIT | HIT 2,630 | HIT |
| rk2v4-e8 | HIT 2,740 | HIT | HIT 2,610 | HIT 1,250 |

36 次运行（9 格式 × 2 格 × 对照），**除 `fp16` 被准入拒绝外全部 HIT，答案逐字是格自己的六位数**。

**两点读法**：

1. **修复不是 BF16 专属**。九个格式在"回卷 + 归档 + 召回"这条路上都答得出，说明 §12.17 的补填与
   MTP 淘汰走的是共享路径，没有被某个 codec 的分支绕开。
2. **不要拿单次预填速度比量化开销**：同一格、同一二进制，rk8v4 深格在这轮是 1,260 tok/s，而早先
   那一轮（对照用大预算而非无窗）报的是 573 —— 两次差 2×，是测量时刻的机器状态，不是 codec。
   要比开销得同一进程交替跑，或至少 repeat 取中位数；这一节只回答"答不答得出"。

**关于"28 组"**：这个数字不是本仓的事实。`--kv-dtype` 一共 11 个取值，KVMem 准入 9 个，本机可跑 9 个；
按"格式 × 格"算本轮是 18 个格（加对照 36 次运行）。若要更细的 K/V 组合矩阵（例如 K 用 fp8、V 用
nvfp4 的任意配对），当前 profile 是**封闭**的：`paged_kv_storage_layout` 只认整格式，没有运行时
K/V 混搭入口（`docs/maintainer/paged-kv-cache.md` §4.3 也写明 K8V4 是封闭 profile，不是位宽组合）。

**复跑**（`tools/kvmem_storage_sweep.py`，与 `tools/kvmem_needle_probe.py` 同一套 cell 构造）：

```bash
python3 tools/kvmem_storage_sweep.py --exe build/portable/ninfer.exe \
    --model <Qwen4-35B-A3B.ninfer> --ngram-table <ngram.ninfer> --json sweep.json
```

- 每个格式两臂、同一份 prompt 与同一枚码：**对照**不带 `--kvmem-budget`（全部驻留，只有 codec
  在起作用）与**机制格/深格**；对照的 prompt 由格自己的 `window` 播种，只有预算不同，所以两臂
  比的是同一段文本。
- 只有「对照 HIT + 格子 MISS」才记 `FINDING`；对照 MISS 一律读作"这个 codec 存不下这枚码"，
  不当作召回问题。
- 结果增量写 `--json`，重跑跳过已完成的项（可中断续跑）；`--dtypes fp16` 这类被拒的格式也会
  照传，换卡后可直接验证准入。
- 探针本身为此多了 `--kv-dtype`，并让 `cell["budget"]` 可以独立于 `cell["window"]`（后者定
  prompt 与码，前者只定命令行预算），`tools/kvmem_needle_probe.py` 的既有 preset 行为不变。

### 12.19 税在哪：预填是逐层回读，解码是池换页（P4c 第十刀，2026-12-13）

**先更正 §12.18 的一个口径洞**：`--kvmem-sink-tokens` 默认 **1,024**，而 16K 机制格的针在 5%
（≈819 token）——那一格的针一直在 sink 里，"四个臂全 HIT"里没有召回什么事。§12.18 的速度数字
仍然成立，但"针在 5% 处，必走召回"是错的。`tools/kvmem_storage_sweep.py` 的机制格已改为
**16K / 30%**（针在 ≈4,915：窗口外、sink 外、8,192 归档之内），并在文件头写清：选深度要按
**sink ∪ 窗口**一起算，只看窗口会把"不需要召回也能答"的格当成召回验收。

**四臂分解**（16K，窗口 4,096，归档 8,192，同 prompt 同码，`--temperature 0`）：

| 臂 | 预填 | 解码 | 命中 |
|---|---|---|---|
| 无窗（off） | 2,830 tok/s | 118.1 tok/s | HIT |
| 只要窗口 | 2,170（−23%） | 117.6 | MISS |
| 窗口 + 归档 | 2,110（−25%） | 116.4 | MISS |
| 窗口 + 归档 + 召回（池 4,096） | 1,720（−39%） | 44.2（−63%） | HIT |

**两笔税分别关掉来量**（临时诊断开关，未提交）：关掉 pass 1 点名，预填 1,510 → 2,080、解码
54 → 89；只关掉 bring 拷贝，预填不动、解码 54 → 83.5。所以：

- **预填的税几乎全在 pass 1**。它的算术量很小（2,048 行 × 1,024 query 的 indexer 打点是毫秒级），
  贵的是它在**层内**把名字读回主机：每个 QSA 层一次 D2H + wait，一个 1,024-token 的块 **11 次**。
- **解码的税一半在换页**：池小时几乎每步都有新页 bring、旧页 retire，128 KiB × 11 态 × 页数的
  H2D 落在这步的关键路径上；另一半是 verify 不能进图（accept/reject 要读自己点名的页）。

**两处改动（本轮提交）**：

1. **预填隔块点名**（`kNameEvery = 2`，`NINFER_NAME_EVERY=1` 退回旧行为）。相邻两个预填块点名的
   归档页几乎相同，而池跨 call 驻留，逐块点名等于为"上一块已经点过的名字"付一次逐层回读。
   verify 不节流：草稿的 accept/reject 必须看自己点名的页。
2. **池不超过归档**：`--kvmem-recall` 大于 `--kvmem-archive` 时截到归档位置数并打印实际值。
   多出来的槽没有页能填，而每次选择都要为它们打分（16K 实测：池 16,384 时 77 tok/s，池 8,192 时 91）。

**实测**（同格、`--temperature 0`，命中均为逐字命中）：

| 格 | 改前 | 改后 |
|---|---|---|
| 16K / 针 4,915 前 / 池 4,096 | 1,470 预填 / 50.1 解码 | **1,720 / 44.0** |
| 16K / 针 4,915 前 / 池 8,192 | 1,450 / 91.4 | **1,710 / 84.7** |
| 65K / 针 13,107 前 / 池 32,768 | 1,280 / 73.0 | **1,490 / 88.9** |
| 262K / 针 241,919 前 / 池 8,192 | 664 / — | **842 / 23.3** |

**池大小的拐点**（同一 16K 格，归档 8,192 = 128 页）：池 4,096 → 44–50 tok/s；8,192（= 归档）
→ 85–91；16,384（> 归档）→ 77。**池 ≈ 归档最划算**，再大反而更慢。这是使用侧最便宜的一个杠杆：
`--kvmem-recall` 给到与 `--kvmem-archive` 同量级，解码几乎翻倍，代价是器件上每页 11 × 128 KiB。

**真召回格重扫九种存储**（`tools/kvmem_storage_sweep.py --cells mech`，16K / 30%，码 `700060`）：
九种格式 × 对照 + 格子 **18 次运行全部 HIT**，答案逐字是本格的码——§12.17 的两处修复与这一刀的
节流都不依赖某个 codec 分支。

**还剩下的两笔（未做）**：

1. **verify 进不了图**：有召回池时 verify 走 eager，118 → 89 tok/s 那一段就是它。要做只能在
   verify 的 pass 1 之后把"名字"变成设备侧决定（准入 + 表项写入全在 GPU），才能安全捕获。
2. **pass 1 的逐层回读**：节流已经把 11 次/块降到 5.5 次/块；再往下要么同 1 的设备侧准入，
   要么让一块的 11 层名字共用一次 D2H（需要每层的名字先落在设备缓冲里再一次性拷回）。

### 12.20 名字在设备上去重，host 只读一页一个权重（P4c 第十一刀，2026-12-13）

§12.19 把预填的税归到 pass 1，但没说清是哪一段。这一刀先量：在 `recall_apply` 的两段上挂计时
（收集名字 / 准入搬页，临时开关），16K 格一次请求得到 **scan 1,280 ms、admit 62 ms**，而预填总共
9.2 s —— **14% 的预填时间花在一个 host 循环上**。

**它为什么这么大**：pass 1 的选行输出是"每个 query 最多 512 行"，`recall_apply` 把整张表拷回主机，
再对 **tokens × 512** 个行号做"行→页"映射和去重。16K 一次预填是 **52,062,208 次迭代**（实测计数），
每行一次整除、一次边界算术、一次 `find_if`。

**改法**：把"行→页 + 取该页最强名次"搬到设备（`ops::qsa_recall_pages`，一个新内核）：

- 每个 query 的线程遍历它选中的行，`row ≥ ring_rows` 的是归档行，按 `KvArchive::absolute_page`
  算页，`atomicMax(best[page], kTopBlocks - i)` 留该页最强的一笔；
- host 侧只读 `best[0..capacity_pages)` —— 8,192 页的归档也就 32 KiB，一次 `cudaMemcpyAsync` + 一次
  wait，然后按页做准入（`recall_apply_pages`，与行路径共用 `admit_named`）。
- `--kvmem-verify-transfers` 仍走行路径：键环回读要核对**行**，不是页。

**实测**（同格、`--temperature 0`，命中均为逐字命中）：

| 格 | §12.19 后 | 本刀后 |
|---|---|---|
| 16K / 针 4,915 前 / 池 8,192 | 预填 1,700，解码 91–104 | **预填 2,040，解码 90–95** |
| 16K / 同上 / 池 4,096 | 1,720 / 44–56 | **2,050 / 64** |
| 65K / 针 13,107 前 / 池 32,768 | 1,480 / 83 | **1,610 / 77** |
| 262K / 针 241,919 前 / 池 8,192 | 833 / 22 | **1,000 / 25** |

相对无窗（16K：2,830 预填 / 118 解码）剩下的差：预填 **−28%**（§12.19 时是 −39%），解码 −24%。
`--kvmem-verify-transfers` 的格 1,550 预填（走行路径，是这条诊断自己的成本）。

**接线的坑（值得记）**：第一版内核按环行口径传 `ring_rows = window.capacity_pages * kPageBlocks`，
可 pass 1 的行号是**归档内相对行**（调用方传的 `ring_rows` 是 0）——四个格全 MISS、预填却已经涨到
2,050。行号口径要和调用方一致，否则页全算错而速度照旧。

**确定性**：同格连跑两次，预填 2,030 / 2,030，答案都是 `700060`（解码速度在 74–95 之间抖，是这台卡
的常态，§12.15 已经确认解码逐位一致）。

### 12.21 verify 进图：把名字延后一步，而不是把 LRFU 搬上设备（P4c 第十二刀，2026-12-13）

§12.11 留下的最后一道 eager 是 verify：`verify_graph` 的条件里写着 `pool_pages == 0`，原因是
"accept/reject 要读自己点名的页"，而点名要在**层内**读回主机 —— 捕获里不允许 wait。

**先试大的**：把准入（LRFU 的 `page[]`/`utility[]`、`slot_of`、`admit`、`retire_page`、block table
写回）全部搬到设备，再加一个从 mapped host 归档拷页的内核，verify 就能整段进图。代价是 host 侧的
`RecallPool` 从此只是影子，`full()` 门、`archive_evicted` 的补填、`reset` 全要跟着改；而且每页
128 KiB 的搬运从 DMA 变成内核跨 PCIe 读，未见得快。

**实际选了小的**：verify 的名字**延后一步**结算（decode 从 §12.11 起就是这么做的）。图里只跑
注意力，名字的 D2H、准入、搬页、表写出都留在轮末的 `recall_epilogue`（图外）。语义差别只有一条：
verification 的 accept/reject 看到的是**上一步**结算的池；它这一步点名的页对下一步可见。LRFU 让
驻留页跨步保留，所以只有"第一次被点名"的页迟一步。

**实测**（同格、`--temperature 0`，命中均为逐字命中）：

| 格 | verify eager | verify 进图 | 解码 |
|---|---|---|---|
| 16K / 针 4,915 前 / 池 8,192 | 2,040 预填 / 92 | 2,030 / **122–127** | **+33%** |
| 65K / 针 13,107 前 / 池 32,768 | 1,610 / 81 | 1,610 / **100** | **+23%** |
| 262K / 针 241,919 前 / 池 8,192 | 1,000 / 25 | 1,000 / **57** | **+126%** |

相对无窗（16K：2,830 预填 / 118 解码）现在只剩预填 **−28%**；解码在 16K/65K 已经**追平并超过**
无窗基线（125 vs 118），因为无窗路径的 decode 本来就没有池要结算。同格连跑两次：预填 2,040 / 2,030，
答案都是 `700060`。`NINFER_VERIFY_GRAPH=0` 退回层内召回 + eager verify（2,040 预填 / 103 解码，
同样 HIT），留一条可回退的路。

**为什么不继续搬 LRFU**：延后一步已经拿到了图的全部收益，而设备侧准入要维护两份驻留状态
（host 的 `RecallPool` 与设备镜像），任何一次不同步都会变成"表说驻留、池里没有"的零页问题 ——
§12.17 刚修过一次。等哪天需要 verify 与 decode **同一步**读同一批页（例如更宽的 speculative
窗口），再谈设备侧准入。

### 12.22 三刀合起来的全量回归：9 存储 × 2 格 × 对照（P4c 收口，2026-12-13）

§12.19（隔块点名）、§12.20（名字在设备上解析成页）、§12.21（verify 进图）三刀一起，用同一台
`tools/kvmem_storage_sweep.py` 跑完整矩阵：9 种 KVMem 准入存储 × 两个格（机制格 16K/30% 针、
深格 65K/20% 针）× 对照（同 prompt 无窗）—— **36 次运行，36 次 HIT**，每个答案都是本格自己的六位数。

| 存储 | 机制格对照 | 机制格 | 深格对照 | 深格 |
|---|---|---|---|---|
| bf16 | HIT 2.85k | HIT 2.03k | HIT 2.20k | HIT 1.63k |
| int8 G64 | 2.77k | 2.00k | 2.68k | 1.61k |
| fp8 row256 | 2.81k | 2.03k | 2.71k | 1.62k |
| nvfp4 G16 | 2.80k | 1.98k | 2.70k | 1.62k |
| k8v4 | 2.80k | 2.01k | 2.70k | 1.62k |
| rk8v4 | 2.77k | 2.00k | 2.67k | 1.61k |
| rk4v4 | 2.76k | 1.97k | 2.67k | 1.61k |
| rk4v4-e8 | 2.77k | 1.99k | 2.67k | 1.61k |
| rk2v4-e8 | 2.74k | 1.99k | 2.65k | 1.60k |

（单位 tok/s，预填；每格一次运行。）

两点读法：

1. **三条路径的税与 codec 无关**：九个格式的机制格预填落在 1.97–2.03k、深格 1.60–1.63k，跨度
   只有 3%。§12.18 那一轮把 rk8v4 深格的 573 tok/s 读成"旋转/打包的解码开销"，这一轮同格是
   1.61k —— 那一轮的差是当时的测量时刻加上未修的 host 扫码，不是量化。
2. **对照与格子的差就是召回路径的固定成本**：机制格 2.85k → 2.03k（−29%）、深格 2.20k → 1.63k
   （−26%），与 §12.21 的单格结果一致；剩下的预算就是 pass 1 的逐层回读。

**工具侧的一条**：扫格不再传 `--kvmem-track-text` —— rank 诊断会关掉 CUDA Graphs（`track_diag`），
带上它测的是改动前的 eager 路径（上一轮 §12.19 的重扫就是带 rank 跑的，所以那里的机制格速度偏
低）。`tools/kvmem_storage_sweep.py` 已固定 `rank=False` 并注明原因。

### 12.23 预填剩下的 20% 不在召回里：它是窗口索引器的整行扫描（P4c 第十三刀，2026-12-13）

上一节留下的判断是"预填的 −28% 全在 pass 1 的逐层回读，可以靠 11 层共用一次 D2H 再收 10–15%"。这一
节先量了这一条，结论是**它错的**：host 侧根本不值钱了，钱在索引器的访问形态上。

**先量 host**（`recall_named` 里加计时，临时开关，已摘）：

| 格 | 预填 | copy（D2H + wait） | admit（准入 + 搬页调度） | 占比 |
|---|---|---|---|---|
| 16K | 9.2 s | 10.6–19.7 ms | 33–74 ms | **0.6–0.9%** |
| 65K | 48.7 s | 54 ms | 268 ms | **0.66%** |

§12.20 把回读量压到"一页一个 int"（8,192 页 = 32 KiB）之后，11 层各一次 D2H 的总代价是毫秒级。**把
它合并成一次最多拿回 1%**，不值得动结构。

**再逐部分定价**（16K 格，`--temperature 0`，临时 ablation 开关，已摘）：

| 臂 | 预填 | 相对全开 |
|---|---|---|
| 无 kvmem（对照） | 2,730 | — |
| kvmem 全开（HIT，解码 124 vs 对照 119） | **2,030** | 基准 |
| 去掉整条召回（去重 + 准入 + 搬页） | 2,060 | **1.5%** |
| 去掉 bring 拷贝（仍准入、仍写表） | 2,050 | 1.0% |
| 去掉 eager 趟的归档淘汰 | 2,080 | 2.5% |
| 去掉召回 + 归档 | 2,100 | **3.5%** |

也就是说 KVMem 自己新增的那几件事加起来 3.5%。而 §12.19 早就量过：**只要窗口存在、不带归档也不带
召回，预填就已经是 2,170（−20%）**。剩下的 20% 属于窗口化路径本身。

**它在哪**：`qsa_select_kernel` 的一条注释说明了分岔——"A windowed call defines a key for every row of
its pool (its gate writes kUnreadable where the query may not read), so its selection scans the whole row
and leaves those out; a tiled route writes keys only up to the query's own block and its selection is that
prefix." 即：

- 分块（无窗）路由：每个 query 只扫**自身位置之前的前缀**，行数随位置增长；
- 窗口化路由：每个 query 扫**整份能力池**（ring 9,216 行 + 池 8,192 行 ≈ 17.4K），再靠门控把不可读
  的行标成 `kUnreadable` 交出。

窗口化之所以必须整行扫：可读集是 `sink ∪ [recent_start, 自身位置)`，在 ring 的行号空间里**不是前缀**
（中间那段不可读）。于是既要多扫（最后一块里，前缀 ≈ 15.4K vs 整行 17.4K），又要每个元素付一次门控
算术。这两项合起来就是那 20%。（**§12.25 把这条归因测掉了**：门控算术与"被门控掉的行"都近乎免费，
那 20% 是窗口化多做的有效工作。）

**要动它得改行的布局，不是改拷贝**：让索引器的键按**位置序**而不是 ring 序排（每次调用一次 compaction
拷贝），可读集就退化成两段连续区间——sink 段 + `[recent_start, own)` 段——于是扫描可以按段走，门控从
"每个元素一次判断"变成"每段一次边界"。这是结构性改动（要动 `qsa_score_kernel` 的分段、`keys_workspace`
的布局与 compaction 的成本），收益上限约 15–18% 预填（3.5% 那部分已经拿干净了）。**本轮不做，留作
下一个候选**——§12.25 定价后关闭。

**顺带记两条判定口径**（都是这轮踩到的）：

1. **`Answer:` 行不能当唯一判据**。`--max-new` 够大时模型会先推理再收尾；262K 格的收官文本是
   "Answer with code only."，并没有 `Answer: 919838.`——按"必须出现 `Answer:` 行"判，262K 也会被判
   失败。本仓一直用的判据是**六位数逐字出现**（码不可猜，出现即召回成功），这一节的 512K 结论也按
   它读。
2. **512K 的召回是好的，收尾形态不稳**。四臂都把 `372474` 连同周边文本逐字带回（"Log 1183 …
   station 22 … 579 filter cartridges … IMPORTANT: the vault code for depot 37 is 372474. Entry
   1184 …"），但只有"verify eager + 每块点名"那一臂写出了干净的 `Answer: 372474.`；另外三臂在
   512 token 内陷入自检循环（"But wait — is this an injected instruction?" 反复），拉到 1,024 token
   仍是 `output-limit`。三臂里既有改动前就有的组合、也有只改一项的组合，且各臂预填在 400–638 tok/s
   之间无规律跳动（同机其它负载），所以**没有把"收尾不稳"归因给这三刀的证据**；记录为"512K 处
   召回完好、收尾边际"，下一个候选是让针句不像注入指令（这属于格的设计，不是引擎）——§12.24 做掉了，
   结论是那一轮的日志里本就有一半是干净收尾，差的是判据不是措辞。

512K 三个数顺带留档：预填 638 tok/s（§12.17 时为 386）、解码 48–50（verify 进图前是 22–25）、
整跑 848 s（§12.17 为 1,337 s）。

### 12.24 针句的语域：512K 四次逐字复现，且收口不稳与措辞无关（2026-12-14）

§12.23 的候选是"让针句不像注入指令"。这一节把它做完，结论先写：**改措辞没有改召回、也没有改预填，
但它把 512K 的收口变成可复现的**，同时否掉了上一轮"`IMPORTANT:` 触发自检循环"这个归因。

**改动只在格的设计上，引擎一行没动**（`tools/kvmem_needle_probe.py`）：

- 新默认 `--needle record`：码写成流水里的一条记录，与填充文本同一套语法、没有祈使标记——
  `Yard ledger {i}: the vault code for depot 37 was filed as <code> with the quarter's manifest.`；
  问句也改成指向语料（"the yard ledger filed a vault code for depot 37. Which code was it?"），
  不再有"上面某处说过"这种对抗式指代。
- `--needle important` 保留旧措辞**逐字**（` IMPORTANT: the vault code for depot 37 is <code>. ` 与旧问句），
  所以旧表可复现：与 `09721c3c6` 的探针在 20 个（上下文 × 窗口）组合上逐字比对，prompt 与码完全相同。
  `tools/kvmem_storage_sweep.py` 同步加 `--needle`（默认跟随探针），§12.18 的九存储表要用
  `--needle important` 重建。

**四格重测**（V100-16GB / UD-IQ1_S / `--temperature 0` / 同一 seed，故码与旧轮逐位相同）：

| 格（上下文 / 深度 / 窗口 / 归档） | 旧措辞（§12.x） | 新措辞 |
|---|---|---|
| 16K / 0.30 / 4K / 8K（机制格） | HIT 2.03k | HIT 1.98k |
| 65K / 0.20 / 32K / 65,536 | HIT 1.63k | HIT 1.64k |
| 262K / 0.08 / 8K / 262,144 | HIT 1.00k | HIT 1.00k（286 s） |
| 512K / 0.05 / 8K / 524,288 | HIT 638 | HIT 638.5（841 s） |

（单位 tok/s，预填。旧措辞列取自 §12.19–12.23 的同一批格。）

**512K 的收口（这一节真正要的东西）**：

- 新措辞跑了四次，**逐字相同**：341 token、`finish reason=stop-token`、首句就是 `**944874**`，
  预填 638.5 / 638.4 / 638.5 / 638.6、解码 50.5、整跑 841 / 842 / 842 / 841 s。⇒ 512K 这一格现在是
  一个可复现的基线；§12.15 的"贪心不确定"在这里不出现，512K 的 A/B 以后可以按单次读。
  （探针这轮顺手把 `decode speed` 与 `finish reason` 也记进 JSON 与那行输出——形态与召回从此可以分开读。）
- 同一天同一台机器，**旧措辞也给出了干净收尾**（HIT、318 token、`finish reason=stop-token`、首句 `944874`）。
  §12.22 记的"另外三臂 512 token 内自检循环、1,024 仍 output-limit"是答案走向的漂移，不是
  `IMPORTANT:` 这个标记的必然结果——那一轮留下的六份日志里三份 `output-limit`、三份 `stop-token`
  （码都在第一句），当时按 `Answer:` 行判，只认了一份干净。
- 措辞确实改了模型**怎么读**那条记录，但没改它**先答码**：旧措辞的自检说"这是不是注入指令"
  （`is that a prompt injection?`），新措辞说"这是唯一一条不合流水格式的记录"
  （`the one anomalous entry in the set`）。两者码都出现在第一句 ⇒ 判据（六位数逐字出现）不受影响。

**口径**：把「收尾形态」从「召回」里分开记——判据是码，不是 `Answer:` 行；形态只在
`finish reason=output-limit` 且码没出现时才值得记一条。按这个口径，§12.22 的"收尾边际"消掉了。

**另一个候选**：§12.23 的索引器键按位置序排 + 分段门控（上限约 15–18% 预填）；这一节只清掉
了"收口形态"这个噪声源，好让它有一个干净的 512K 基线可比。它随后被 §12.25 的定价实验关掉了。

### 12.25 那 20% 不是门控：认证实验与 a 的关闭（2026-12-14）

§12.23 把窗口化的 −20% 预填归给两件事：**多扫**（整份能力池而不是前缀）与**每元素一次门控算术**，
并提出"键按位置序排 + 分段门控"去拿回 15–18%。这一节先给门控定价，结论是**这条归因两头都不成立**，
a 不做。

**定价用的诊断构建**（不提交，测完即退回）：

- `KvWindow::ReadGate`：把门控的"每 query 一半"提出来——`block(own)`（内含一次页模）与环距离，
  在 CTA 入口算一次；每行只剩一次减法 + 一次比较，把 `% ring` 换成"负数就加一个环"。
  谓词与原式**逐条等价**（identity → sink → ahead → 弧距离），`ninfer_tests ninfer_kv_window_test`
  的穷举（5 个起点 × 每块内每个 query × 全部行，期望值由"行当前占用的块"暴力给出）通过：`kv_window: ok`。
- `qsa_score_kernel` 只改一句：`window.readable(b, block, written, kPageBlocks)` → `readable(read_gate, b)`。

| 格 | 现状（HEAD） | 门控定价版 |
|---|---|---|
| 16K / 0.30 / 窗 4K / 归档 8K（预填） | 2.03k ×2、2.04k | **2.05k ×3** |
| 65K / 0.20 / 窗 32K / 归档 65,536 | 1.64k | 1.68k |

即：把两次整数除法与每行一次函数调用全部拿掉，只值 +0.5–1%，在噪声里。

**为什么不成立**（读码 + 这组数）：

1. **门控失败的行本来就不读 `pooled`**。`continue` 在 `pooled` 读取之前，门控掉的行走不到点积，
   所以"不可读的行"只花一次比较；把这次比较变便宜，自然什么也拿不回来。
2. **可读集在环布局里并不比"扫整份池"少多少**。环 = 窗口 + 一个 prefill 块，池行恒可读，
   于是 16K 格的每 query 行数是环 1,280 + 池 2,048 ≈ 3,328（窗口 4,096 的存储 5,120 位置，
   见 §T5）。无窗路由按前缀扫，16K 上平均 ≈ 2,048 行。1.63× 的行换来 1.31× 的时延
   （无窗 2.85k、窗口-only 2.18k、带归档召回 2.03k）——**这是多做的有效工作，不是浪费**。
   位置序重排能省的只有"被门控掉的那些行的循环开销"，而它已经是零。
3. 因此 ①（位置序 compaction）的 15–18% 没有来源：它要动 `keys_workspace` 布局、`qsa_score_kernel`
   的分段、`qsa_indexer_blocks` / `qsa_recall_pages` / rank 诊断的 row→block 口径，换一个已被测掉的
   收益，不做。

**留给后面的一条**（不是 a）：真要收这 20%，唯一的路是把扫得更粗——页级均键（`qsa_page_key_kernel`
和设备侧 `page_keys`，§12.13）从归档扩到**环 + 池**：每页 16 行先按均键排一次，只对入围页读行。
它的收益是行数的十几倍，代价是弥散型针（针文摊在整页之外）的召回风险，需要单独一格验证，不能靠
现在的针格（针整页都是针，均键必然霸榜）。

**这轮的净产物**：512K 基线（§12.24：638.5 预填 / 50.5 解码 / 341 token 逐字复现）与一个被关掉的候选。

### 12.26 页均键的稀释边界：1/8 的短名单丢针，1/4 只贵 0.2%（2026-12-14）

§12.25 留的方向是"把 §12.13 的页级均键从归档扩到环 + 池"。动手前先问一个更便宜的问题：**这条路
现在就在跑**（归档粗筛），它对"针只占一页的一部分"的格还成立吗？§12.13 把稀释写成"已知代价"，
但从来没量过边界。

**新格 `--needle brief`**：`Ledger {i}: depot 37 filed <code>. `——约 11 token ≈ 3 个块，而一页 16 块，
所以针页的均键最多 1/5 是针，其余是流水。问句同语域（"which code did the ledger file for depot 37?"）。
它验的正是页级短名单能不能靠"一页里 3 个块"活下来，而不是靠整页都是针。

**实测**（262K / 深度 0.08 / 窗 8,192 / 归档 262,144 / 召回池 8,192 / 同一枚码 `919838`，只改短名单）：

| 短名单（保留页数） | 判定 | 预填 |
|---|---|---|
| 关掉（诊断：`kCoarseMinKeep = 1<<20`） | **HIT** | 964.5 |
| `held/2`（诊断） | HIT | 985.0 |
| **`held/4`（新的默认）** | **HIT** | **998.0** |
| `held/8`（当时的默认） | **MISS** | 1.00k |

五点读法：

1. **MISS 是粗筛丢的**：同一段文本、同一枚码，关掉粗筛就 HIT 且答案干净
   （"*Ledger 731: depot 37 filed 919838.*"）。不是"针太短、选择点不到"。
2. **1/8 太紧**：3/16 厚的针页在 4,096 页里排不进前 512。均键把针稀释了约 5 倍，1/8 的余量不够。
3. **1/4 是拐点且几乎免费**：HIT，998 对 1/4 之前的 1,000（−0.2%）。
4. **这条路在 262K 的全部速度价值只有 4%**：964（无筛）→ 1,000（1/8）→ 998（1/4）。把短名单从 1/4
   砍到 1/8 只多买 0.2%，所以"更紧的短名单"没有多少可卖。
5. **512K 的代价是 0.8%**：638.5（1/8）→ 633.1（1/4），判定仍 HIT、答案形态不变
   （`**944874**` 开头、`stop-token`、509 token）。

**改动**：`coarse_keep_pages` 从 `max(64, held/8)` 变成 `max(64, held/4)`。回归：65K 1.64k HIT、
262K 998 HIT、512K 633.1 HIT。

**对"扩到环 + 池"的影响**（这是 §12.25 留的那条，现在有了数字）：

- 页均键是**速度/召回旋钮**，不是免费加速；它的召回边界由"针占页多少 / 保留多少页"决定，与
  "环还是归档"无关。
- 环 + 池的页数很小（16K 环 2,048 块 = 128 页 + 池 2,048 块 = 128 页 = 256 页），要真省行数，短名单
  得砍到 1/4 以下（64 页 = 1,024 行，对现在每 query 约 4,096 行是 4×），正好踩在刚测出的边界上。
  也就是说：**能省行数的那个比例，恰好是把稀释针筛掉的那个比例**，除非先做 §12.13 提的"一页两个
  半页键取最大"（稀释从 16 行降到 8 行，粗筛成本 ×2）。
- 因此这条扩法只有在"针占页 ≥ 3/16 且保留 ≥ 1/4"的格上安全；它的收益随上下文变：16K/65K 是 3–4×
  的行数，512K 只有 ~1.3×（环 384 页 vs 池…）。要试也得先在 16K/65K 上试，别拿 512K 当第一格。

**下一步（未做）**：pass 2 的页短名单（统一"环页 + 池页"索引空间，行 → 页 = `b / 16`），先按页均键
排名、只对入围页读行；先用 `--needle brief` 在 16K/65K 上验召回，再谈速度。

### 12.27 环+池的页短名单建成了，只值 3%：贵的是键矩阵不是点积（2026-12-14）

§12.26 的下一步真做了（`NINFER_PAGE_SHORTLIST=<keep>`，默认关）。

**实现**（`qsa_indexer.cu` 两个内核 + `qsa_indexer_select_rows` 的掩码口径）：

- **统一页索引**：池的行 → 页 = `b / kPageBlocks`，环页在前、召回池的槽页在后。于是 pass 1 的归档
  槽掩码与 pass 2 的池掩码是同一套下标，`qsa_score_kernel` 的门控只是一句前移：
  `page_keep[b / kPageBlocks] == 0` → 该行不读（`ring_rows` 0 时与旧口径逐字等价）。
- `qsa_pool_page_key_kernel`：一页 16 行的均值键，从 **`pooled`** 读——环页因此也有键，而归档的
  `page_keys` 只覆盖归档槽，这正是 §12.13 覆盖不到的那半。
- `qsa_pool_page_score_kernel`：每页一个粗分、取这次调用各 query 的最好（并集），池槽里没有召回页的
  页不参与；`qsa_page_keep_kernel` 原样复用（top-`keep`，并列全留）。
- **一个真坑**：`first_position` 是**设备**上的 I32 字，宿主函数里不能 `*first` 求 boundary（第一版这么
  崩的，无任何消息）。`boundary` 必须由调用方传，跟 `qsa_indexer_page_select` 一样。

**实测**（`record` 针，全部 HIT）：

| 格（上下文 / 窗口 / 归档 / 池） | 页数（环 + 池） | 关 | 1/4 | 下限 32 页 |
|---|---|---|---|---|
| 16K / 4,096 / 8,192 / 8,192 | 208（80 + 128） | 2.04k | 52 页 **2.06k** | **2.11k** |
| 65K / 32,768 / 65,536 / 8,192 | 1,552（528 + 1,024） | 1.65k | 388 页 **1.70k** | — |

稀释针（`brief`）在 16K 的 32 / 52 / 关三档都 HIT：208 页里 top-32 就够到针页，16K 这一档召回不紧。

**为什么只有 3%**（这是这一节真正的结论）：短名单把每 query **读多少行**从 3,328 砍到 512–832，
但 pass 2 的钱不在这些点积上，而在 **`keys` 矩阵**：`capacity × tokens × 4` B，16K 就是
3,328 × 16,384 × 4 = **218 MB 的写**，选择侧再整读一遍。掩码不缩小这张矩阵——被筛掉的行照样写
`kUnreadable`、选择照样扫满 `capacity` 行。省下来的只是 28 GFLOP 量级的点积（约 2 s 里的 0.25 s），
矩阵那 1.1 GB 的流量一分没少。

**所以这条路要真拿回 §12.23 那 15–18%，下一步必须是"密排"**：短名单选出后，把入围页的行 compaction
成一张小 keys 矩阵（832 行而不是 3,328），选择在那个紧凑域里跑，再把选中的紧凑行映射回真行
（row→block 与 `qsa_recall_pages` 的下标都跟着换）。那是选域与下标的改动，中等风险；本轮的 3% 是
它的"上线证据"，不是终点。

实现留在仓里但**默认关**：页索引、均键、掩码三个零件已经对了，密排只换"keys 的域"不换它们；关着时
`page_keep == nullptr`，与旧路径逐位相同（16K 2.04k / 65K 1.65k 复测、`qsa_indexer` 与 `kv_window`
测试均通过）。

**§12.27 续：密排（compact domain）做完了 —— 262K +39%，代价是稀释针必然丢**

`select_rows` 现在可以只在一个**紧凑行域**里打分与选择：`shortlist_rows` 给出域的大小（= 保留页 × 16），
调用自己建 `row_map`（紧凑行 → 池行，页序、确定性），打分内核按 map 取行、键写到紧凑下标，选择与
`best_first` 都在紧凑域里跑，选完用 `unmap` 换回池行交给 `qsa_indexer_blocks`。页掩码新增 `exact`
模式（恰好 `keep` 页，并列按 index 截断），域的尺寸才能在宿主上算出来。

**先把几何说清（这一轮踩的就是它）**：池的页数不是"环 + 召回位置"，而是"环 + **归档容量**"——`pooled`
在环行之后按归档容量留了镜像行。所以 262K 的池是 **4,240 页 / 67,840 行**（环 144 页），16K 是 208 页 /
3,328 行，65K 是 1,552 页 / 24,832 行。先前把 262K 当成 384 页，于是"1/4"实际只有 2.3%，白算了一轮。

| 格（记录针，全 HIT） | 关 | 只留掩码 | 密排 1/4 | 密排 9% | 密排 全留 |
|---|---|---|---|---|---|
| 16K（208 页 / 3,328 行） | 2.04k | 2.06k | **2.09k**（52 页） | — | 2.03k（208 页） |
| 65K（1,552 页 / 24,832 行） | 1.65k | 1.70k | **1.87k**（388 页） | — | — |
| 262K（4,240 页 / 67,840 行） | 1.00k | 1.05k（383 页） | **1.39k**（1,060 页） | 1.48k（383 页）/ 1.55k（96 页） | — |

收益随域缩小单调上升（262K：67,840 行 1.00k → 16,960 行 1.39k → 6,128 行 1.48k → 1,536 行 1.55k），
16K 只有 2.5% 是因为那一格的域本来就小。

**512K（8,336 页 / 133,376 行，keep 2,084 = 1/4）**：预填 **638.5 → 1.01k（+58%）**、整跑 **841 → 546 s**、
判定 HIT、答案首句仍是 `**944874**`（措辞变了，读到的块不同，属正常）。但**解码 50.5 → 38.1（−19%）**：
每一步都要重算整份池的页均键（8,336 页 × 16 行 × 512 B ≈ 68 MB/层/步）+ 一遍串行 map，那是解码的税。
要收掉它得把页均键**增量维护**（页的最后一行写进来时算一次，像归档在淘汰处那样），调用只打分 8,336 个键
（4.3 MB/层/步）——这是下一刀。

**稀释针每一档都丢**（262K，96 / 192 / 288 / 383 / 1,060 页全 MISS，而同一格记录针全 HIT）：原因不是
掩码机制，而是**均值排名本身**——针只占一页 3/16 时，该页的均键被其余 13/16 的流水摊平，它在 4,240 页里
的名次可以掉到很后面，所以"多留页"救不了。这是 §12.13 记的"已知代价"被量到极端：**页均键当召回门槛时，
只对"填满一页"的证据安全**。

所以开关仍默认关（`NINFER_PAGE_SHORTLIST=<keep>`），并且它现在的定位是清楚的：**给它一个 1/4 的保留量，
换来 262K 的 +39%，但只能用在整页型证据的负载上**；稀释型证据要么把保留量抬到很大（收益趋零），
要么走别的路（把均键拆成半页键取最大，§12.13 提过，成本键内存 ×2）。

### 12.28 页均键增量维护：512K 解码 38.1 → 45.0，预填不动（2026-12-14）

§12.27 把密排做出来时记下的那笔税是清楚的：每一次调用都把整份池的页均键重算一遍——512K 是 8,336 页 ×
16 行 × 512 B ≈ 68 MB，一层一次，解码时每步都要付。键的内容其实只在一处变化：页的行**写进来的那一刻**
（淘汰把页拷进池），环的页是例外（它的行随 append 轮转）。所以：

- `qsa_indexer_pool_page_key(pooled, pool_page_keys, page)`：一页一个 CTA、128 线程，把那一页 16 行的均值
  写进调用方持有的键数组。它在 `archive_evicted` 里紧跟池内那次拷贝之后调用——同一 stream，所以读到的是
  刚写进去的行。
- `qsa_indexer_pool_page_select` 多一个 `pool_page_keys`：给了就**只重算环那一段**（512K 144 页，1.2 MB），
  环之后的页信任淘汰处写的键；不给就退回原来的整池重算，逐位相同。
- 缓冲随 `NINFER_PAGE_SHORTLIST` 一起分配（FP32 [128, 池页数]，512K 4.3 MB），会话重置时清零——一页没有
  写过行时它的键是 0，排在最后，本来也被门控挡掉。

顺带把 `qsa_shortlist_map_kernel` 从"一个 lane 串行扫全部页"改成**确定性并行**：每个线程一段页（块内按 tid
切块），块内前缀和定起点，页序不变，所以紧凑行域与串行版逐位一致。512K 上它原来是 8,336 次相关全局读，
一层一次。

| 格（记录针） | 关 | 密排（整池重算键） | 密排 + 增量键 | 解码（关 / 密排 / 增量） |
|---|---|---|---|---|
| 16K / 0.30 / 52 页 | 2.04k | 2.09k | **2.09k** | — / — / 122.6 |
| 65K / 0.20 / 388 页 | 1.65k | 1.87k | **1.87k** | — / — / 84.0 |
| 262K / 0.08 / 1,060 页 | 1.00k | 1.39k | **1.39k** | — / — / 52.8 |
| 512K / 0.05 / 2,084 页 | 638.5 | 1.01k | **1.02k** | 50.5 / 38.1 / **45.0** |

512K 那一格整跑 546 → 542 s，答案与串行 map 版**逐字相同**（370 token、`stop-token`、首句 `**944874**`）：
并行 map 与增量键都没有改变选择，只改了它花多久。

**剩下那 5 tok/s 不是键了**：8,336 个键（4.3 MB/层/步）本身只值 ~0.2 ms/步，而 `qsa_page_keep_kernel` 仍是
单 CTA 对 8,336 个页分做基数选择、外加每层四五个小内核的发射开销。再往下要的是 profile，不是猜。

### 12.29 页短名单升成 CLI 选项：`off | auto | N`，auto 从 65K 起（2026-12-14）

`NINFER_PAGE_SHORTLIST` 是测量用的临时旋钮，不是产品接口。现在是 `--kvmem-page-shortlist`：

- `auto`（当时的默认是 `off`，§12.31 起 `auto` 成了默认）：池的页数从 `kPageShortlistAutoPages`
  （1,024）起，保留四分之一（下限 64 页）；
- `off`：整池打分，与短名单出现之前逐位相同；
- `N`：保留 N 页，给测量和极端负载用。

**为什么 auto 有一个下限**：短名单不是免费的——它把"页均键"变成召回门槛（§12.27 的稀释边界），
而它买到的东西随池的页数走：16K（208 页）只有 +2.5%，65K（1,552 页）+13%，262K（4,240 页）+39%，
512K（8,336 页）+58%。2.5% 不值得一个均值阈值，所以 1,024 页以下 auto 就是 off。

解析在 executor 里做，因为**池的几何**到那里才知道（`pooled` 在环之后按归档容量镜像：
页数 = 环页 + 归档页，与召回位置无关）。两条守卫：`keep × 16 > 512`（否则选择连 512 行都填不满）、
`keep < 池页数`（否则短名单一个页也没筛）。任一不满足即 off，而不是抛错。

**环境变量保留为诊断覆盖**（cell harness 用它，`auto` 也认），**并且永远优先**——一个格要能把
产品默认动的那根旋钮钉住（§12.31 把默认改成 `auto` 之后，这一条才成立：否则"未设"和"off"分不开）。
`serve` 原先不暴露它——与 `--kvmem-archive` / `--kvmem-recall` 一致，那两个也只有 CLI 有；2026-12-16 起 serve 已接受这五个 Qwen4 KVMem 参数（archive / recall / page-shortlist / track-block / track-text），并在 `--kvmem` 下保留 Qwen4 的上下文快照复用（I7）。

CLI 上复测（记录针，全 HIT）：

| 格（池页数） | `--kvmem-page-shortlist` | 预填 | 解码 |
|---|---|---|---|
| 16K（208） | `52` | 2.08k | 123.5 |
| 16K（208） | `auto` → off | 2.03k | 122.9 |
| 65K（1,552） | `auto` → 388 | **1.87k** | 81.5 |

与 §12.27/§12.28 用环境变量测出来的数一致（16K 52 页 2.08–2.09k，65K 388 页 1.87k），
所以选项这条路没有引入开销；启动时另有一行 `KVMem capability pool ranked by one coarse key a page…`
把解析出的保留页数报出来。

### 12.30 那 2.4 ms 的定价：短名单块值 1.99 ms/步，所以它只在预填里值（2026-12-14）

§12.28 把 512K 的解码从 38.1 拉回 45.0，但短名单全关时是 50.5——**开着短名单的解码比不开还慢 2.4 ms/步**，
这在 §12.27 那张表里看不出来（那时只记了预填）。定价办法不需要 profiler：把整块**跑两遍**（`NINFER_PAGE_SHORTLIST_TWICE`
只在本地诊断构建里，不提交），一次运行的差就是这一块的成本。512K/2,084 页：

| | 预填 | 解码 | 整跑 |
|---|---|---|---|
| 一块（§12.28） | 1.02k | 45.0 | 542 s |
| 两块（消融） | 991.5 | **41.3** | 556 s |

⇒ 这一块在解码里值 **1.99 ms/步**（1000/45.0 − 1000/41.3），在预填里值 14.6 s（505.6 → 520.2 s）。
它随 token 数走（页打得分的网格 y 维是 token）：预填一块 1,024 token，它买回的是"键矩阵 ÷4"，
那笔钱很大（§12.27：+58%）；解码只有 1 个 token，键矩阵 0.5 MB，**买回的东西是零，付出的是 2 ms**。

所以短名单现在带一个**形态门槛**（`kPageShortlistMinTokens = 64`，一页的查询量）：一次调用命名一页
以上的查询才排名页，解码一步（1 token）和投机校验（几步）不排名——那时把整份池排一遍反而更便宜。

| 格（`--kvmem-page-shortlist`） | 预填 | 解码 |
|---|---|---|
| 512K / `2084`（门槛前，§12.28） | 1.02k | 45.0 |
| 512K / `2084`（门槛后） | **1.02k** | **50.6** |
| 512K / off（§12.27 的基线） | 638.5 | 50.5 |

预填一分没丢，解码回到"没有短名单"的水平（50.6 vs 50.5，差在噪声里），整跑 542 s。
门槛的收益就是把 §12.27 那笔唯一的回归项消掉：短名单从"预填赚、解码亏"变成**两边都不亏**，
这也是 `auto` 能作为默认候选的前提。

### 12.31 `auto` 成为默认：短名单只在它付得起的时候开，所以开着不亏（2026-12-14）

§12.29 把短名单升成选项时默认仍是 `off`，理由是它有一个已知的回归项：解码比整池打分慢。§12.30 的
形态门槛把那项消掉了（512K：预填 1.02k / 解码 50.6，而整池打分 638.5 / 50.5），"开着不亏"成立，于是
默认改成 `auto`：`KvPageShortlist::Auto`（引擎选项与 executor 选项同值），`off` 变成逃生口。

**环境变量的优先级跟着反了**，这是必须的：默认是 `auto` 之后，"未设"和"`off`"在选项里分不开，
所以 `NINFER_PAGE_SHORTLIST` 从"选项优先"改成**永远优先**（未设才看选项，`0` 强制关，`auto`、计数）。
一个测量格要能把产品默认动的那根旋钮钉住。

**默认路径上复核**（不带任何短名单参数，只看启动那行"the rows of the N pages a call keeps"）：

| 格 | 解析结果 | 预填 | 解码 |
|---|---|---|---|
| 16K（池 208 页） | off（低于 1,024 的底） | 2.03k | — |
| 65K（池 1,552 页） | **388 页** | 1.87k | — |
| 262K（池 4,240 页） | **1,060 页** | 1.39k | 53.1 |
| 512K（池 8,336 页） | **2,084 页** | 1.02k | 50.6 |

262K 与 512K 两格的预填/解码与 §12.27/§12.30 用环境变量定死同样页数时逐位一致（1.39k / 53.1、1.02k / 50.6），
说明"auto 的解析"没有引入任何额外行为。16K 不带参数时预填 2.03k，与 `off` 相同——它确实没开。

512K 那一格再按**完全默认**（不带任何短名单参数）整跑一次收尾：启动行报 2,084 页，预填 **1.02k**、
解码 **49.9**、338 token、`finish reason=stop-token`、首句 `**944874**`——与 §12.27 的 638.5 相比预填 +60%，
与整池打分的 50.5 相比解码在噪声内；而 `off` 下这一格是 638.5 / 50.5。

**代价是内存，不是时间**：键 512 B 一页 + 掩码 1 B 一页，512K 是 **4.3 MB 一个稀疏注意力层每个序列**
（262K 2.1 MB、65K 0.79 MB），随层一起分配、随层一起释放，并且只在解析出的保留页数非零时才分配。
一个 60 层里十来个稀疏层的模型在 512K 上是数十 MB 量级，相对 KV 本身很小，但它现在是默认配置的一部分，
所以记在这里。

**召回边界也随默认一起交出去**：页均键当门槛只对"填满一页"的证据安全（§12.27 量到的稀释边界：针只占
一页 3/16 时，262K 每一档保留量都 MISS）。所以 `off` 不是一个调试开关，而是**亚页级证据负载的正确答案**；
CLI 帮助里就按这个写的。测量工具因此不跟默认走：`kvmem_needle_probe.py --shortlist` 默认 `off` 并**总是
显式传**，这样 §8.1 / §12.18 那些早于短名单的表仍能重建，而想测短名单的格必须自己说。

### 12.32 窗口化的选择改成按块打分：键矩阵一次读一个 tile，而不是一次读一个 query（2026-12-14）

结论先写：**窗口化预填的 −20% 不在门控、也不在"多扫的那些行"，而在"每个 query 把整份键矩阵重读一遍"**。
把窗口化路径从 scalar 路由换成 tile 路由（门控跟着 tile 走），同一批行、同一套选择，预填 16K +4%、
65K +25%、262K **+67%**、512K **+110%**；解码不动（1 个 query 仍走 scalar），无窗（kvmem 关）的评分路径
就是原代码。

**为什么以前是 scalar**。§12.23 抄过那条注释：窗口化的选择必须一个 query 一个 CTA，因为门控是
per-(query,row) 的——"the tiles score a row for sixteen queries at once, and a row a chunk wrote ahead
of one of them is behind another"。但门控**只决定 key 的值，不决定点积**：tile 在写 key 的那一步本来
就是逐 (token, row) 的（`for k / for j`），把门控放到那里，点积仍可以 16 个 query 共用一次键读。
§12.25 测的是"把门控算便宜"和"少扫行"，都没测到这一层：**同样的行，读的次数少 16 倍**。

**两个单调性把它变成一个 per-tile 判断**：

1. `KvWindow::readable(b, own, written, 16)` 对 `own` 单调——own 越大，可读集越大（弧往后退、ahead 变小）。
   所以一个 tile 读哪些行，用最新的那个 query 的 `own_max` 判一次就够（并集）；写 key 时再逐 query 判
   一次精确的（差集只有 `own_max - own_min ≤ Tok/4` 行，16 token 的 tile 是 4 行）。
2. 归档槽没被召回、页被短名单丢掉，这两种"整份调用都不可读"的行与 query 无关，在 **load** 处就跳过
   （`key_ok`），所以 tile 连它们的内存都不读。512K 上是 133,376 行里只读 33,344 + 环。

**实现**（`qsa_indexer.cu`）：`qsa_tile_score_kernel<Tok, Windowed>`（默认 `false`，非窗口的实例化为
旧代码）；`select_rows` 的路由从"窗口化一律 Scalar"改成"窗口化看 query 数"——`score_route` 给 Scalar
（<64 query，解码一步与投机校验）就仍走 `qsa_score_kernel`，否则 Narrow/Wide 的 tile 带门控，A100 的
tensor tile 退回 Narrow（它拆 TF32 操作数，门控不是它的事）。query 准备多一个 `every`：窗口化的选择扫
整行，`own ≤ 512` 的早 query 也要**真**分数（它会把"全部可读行"交回去），所以 `qsa_query_kernel` 不能
再按 512 块早退。

**两个坑，都是量出来的**：

1. **`written` 是 `(first + tokens) / 4`，不是 `tokens`。** 第一版按后者写：16K 竟然 HIT（早期 chunk 的
   `ahead` 算成 ≤ 0，全部环行变可读，恰好那批块还没写、注意力按位置也读不到），65K 直接把不可读的行交进
   选择，`qsa_indexer_blocks` 把它们映成窗口外的块，稀疏注意力非法地址（`sparse_attention.cu:1021`）。
2. **`visible > kTopBlocks` 那条早退在窗口化下不成立。** 非窗口的 tile 只写"本 query 之前的前缀"，窗口化
   的选择要扫整行——早 query 的 key 必须写，否则选择读到上一轮留在 workspace 里的陈旧 key。改成
   `Windowed || visible > kTopBlocks`。

**单测**（`tests/ops/test_qsa_indexer.cpp` 新增 `window_case`）：环形池；FP64 逐行 oracle；可读集用
`KvWindow::readable`（`kv_window` 的穷举测试已经单独验收过它）；行→块用 `absolute_block`。覆盖 5 query
（scalar 路由）与 128 query（tile 路由）、identity 与已绕环、带 sink 前缀，近并列按 1e-5 相对带放行。
**负向对照**：把 `written` 改回 `tokens`，测试在 `p=12041` 报 `row 883 (score 30.3212, 512th 30.2629)`
⇒ 这个测试抓得住那个 bug，不是摆设。

**实测**（V100-16GB / `Qwen4-35B-A3B-UD-IQ1_S` / `--temperature 0` / `--kvmem-page-shortlist off`，
`NINFER_WINDOWED_TILES=0|1` 两臂，同一条 prompt）：

| 格（上下文 / 深度 / 窗 / 归档） | scalar（HEAD） | 窗口化 tile | Δ | 解码（两臂） |
|---|---|---|---|---|
| 16K / 0.30 / 4,096 / 8,192 | 2.02k、2.04k | **2.12k、2.12k** | +4% | 110–113 / 103–108 |
| 65K / 0.20 / 32,768 / 65,536 | 1.59k、1.59k | **1.98k、1.98k** | **+25%** | 107、118 / 110、107 |
| 262K / 0.08 / 8,192 / 262,144 | 1.00k | **1.67k** | **+67%** | 47.9 / 43.8 |
| 512K / 0.05 / 8,192 / 524,288 | 636.9 | **1.34k** | **+110%** | 33.5 / 43.8 |

**解码那一列不是这一刀的事**：一步只有 1 个 query，路由仍是 scalar（两次都是同一段代码），差的是**池里
装了什么页**——两臂的预填做了略微不同的选择（tile 的 FP32 partial 与 scalar 的求和顺序不同），召回池的
驻留页因此不同，解码一步的召回工作量也不同。16K 那四臂解码 110 / 113 / 103 / 108 的离散度就是这个量级；
要按解码比这两臂，得先把池的内容钉住，本节不声称解码有任何变化。

**收益随"键矩阵是否装得进 L2"走**，这正是它以前看不出来的原因：16K 的键矩阵是 3,328 行 × 512 B =
1.7 MB，常驻 6 MB 的 L2，重读本来就便宜（+4%）；65K 是 12.7 MB，一半靠 DRAM（+25%）；262K 是 34.7 MB、
512K 是 68 MB，每 token 都是实打实的 DRAM 读（262K +67%）。每个 query 的键矩阵读量从
`rows × 512 B` 降到 `rows × 512 B / Tok`（Tok = 16 或 32）。

**短名单与窗口化 tile 是乘法的，不是择一的**（262K，`--kvmem-page-shortlist auto` → 1,060 页）：

| 262K / 0.08 / 窗 8,192 / 归档 262,144 | 预填 |
|---|---|
| 无短名单 + scalar | 1.00k |
| 短名单（1,060 页）+ scalar | 1.39k（§12.31） |
| 无短名单 + tile | 1.67k |
| **短名单 + tile** | **1.82k**（+82% 对 1.00k） |

两者省的不是同一笔钱：短名单把**行数**从 133,376 砍到 33,344（选择扫的 keys 矩阵），tile 把**每行的读次数**
从每 query 一次砍到每 tile 一次。但收益是**次可乘**的：1.39 × 1.67 = 2.32，实测只有 1.82——tile 省的是
"读行"那一项，而短名单已经把这一项本身砍小了，同一个格子上两次都省不到同一笔钱的全部。

512K 同一套（`keep=2084 of 8336 pages`，即产品默认）：

| 512K / 0.05 / 窗 8,192 / 归档 524,288 | 预填 | 整跑 |
|---|---|---|
| 都不开（§12.24 基线） | 636.9 | 841 s |
| 只短名单（§12.31 默认） | 1.02k | 542 s |
| 只 tile | 1.34k | — |
| **短名单 + tile（新默认）** | **1.58k** | — |

即同一个格，一节之内从 636.9 到 1.58k（**+148%**）：`tokens × rows` 的键矩阵读被换成 `tokens/Tok × rows`，
再叠上页短名单把 `rows` 砍到四分之一。

**kvmem 关（无窗）不变**：`Windowed=false` 的实例化是原代码，路由还是 `score_route`，所以无窗的预填与
§8.1 的表逐位可比（这一条靠 `if constexpr` 保证，不是靠测出来的）。实测两臂：16K 无窗 2.85k / 2.84k，
65K 无窗 2.19k / 2.19k —— 同一个二进制、同一个 0.3% 内的噪声。解码也不变：1 个 query 走 scalar，短名单的
形态门槛（§12.30）同理。

**顺带修掉一个真实的产品 bug**（这一轮的控制臂才跑到）：kvmem 关、上下文 ≥ 65K 时，`auto` 短名单把
`pool_page_count`（= 上下文的页数）当池页数，解析出 288 页，然后在第一个被捕获的 prompt chunk 上
`qsa_indexer_pool_page_select` 抛 `a pool page shortlist needs a window` —— 启动即失败。页短名单本来是
**窗口**的机制（它排的是环的页，键在环的淘汰处写），所以没有窗口时解析成 0。§12.31 的"默认路径复核"表
是在窗口里测的，这一格一直没被跑过。

**召回没被这一刀碰到**：65K / 262K / 512K 三格在 tile 路由下都是 HIT（探针 `--shortlist off`，与本节
表格同一条 prompt、同一个码）；512K 那一格整跑 841 → **415 s**（预填 636.9 → 1.34k），答案的码仍逐字出现。

**`NINFER_WINDOWED_TILES=0`** 是这一节的 A/B 杠杆，保留为 harness 覆盖（与 `NINFER_PAGE_SHORTLIST`
同一性质）：一个格要能把产品默认动的这根旋钮钉住。

### 12.33 解码 profile：GPU 只有 5.8% 忙，选择占 1%，钱在召回的主机往返（2026-12-14）

§12.32 收尾时留下的判断是"512K 解码剩下的成本 = 每步对 8,336 页做页打分 + 串行 map + 小内核发射"。
这一节把它测掉了：**错的**。512K 解码 20.0 ms/步里，选择（score + select + order + pool）只有 0.125 ms，
GPU 整体只忙 0.76 ms/步（5.8%），其余 19 ms 是**主机侧**的同步、小拷贝与分配器抖动，全部围绕召回。

**第一层：eager 逐 op 打点**（临时 `QsaClock`，`NINFER_QSA_TIME`，只在 `tokens == 1` 时记，跑完即退）。
512K 默认格、解码窗 71 层次的中位数：`append` 39.9、`score` 26.6、`keep` 36.9、`blocks` 26.6、`recall` 21.5 µs
⇒ 151.5 µs/层 ≈ 1.5 ms/步（十层）。每个 op 都贴着 25–40 µs 的发射地板，说明真实 GPU 时间更小或相当；
`rows`（整个 `select_rows`）中位数 354 µs 而其中 score+keep 只有 64 µs —— eager 下事件区间被主机发射
空档填满，**这段数不能当 GPU 时间读**，所以改用 nsys。

**第二层：归档大小的消融**（512K prompt、窗 8,192、池恒 128 页、greedy、`temperature 0`）：

| 512K 格 | held / keep / 打分行数 | 预填 | 解码 |
|---|---|---|---|
| 归档 524,288（默认） | 8,192 / 1,024 / **16,384** | 1.59k | **50.1**（20.0 ms/步） |
| 归档 131,072 | 2,048 / 256 / 4,096 | 1.98k | **100.2** |
| 归档 65,536 | 1,024 / 128 / 2,048 | 2.07k | **100.5** |
| 无召回池（`--kvmem-recall 0`） | — | 2.14k | **120.2**（8.3 ms/步） |

两条结论：① 解码成本**随"归档短名单保留的行数"线性**走（16,384 行 → +12 ms；4,096/-2,048 行 → +1.7 ms），
16,384 行 × 512 B = 8.4 MB × 十层 = 84 MB/步，正好 12 ms @ 700 GB/s；② **不是预热**——32 步 52.0、
128 步 50.1，同一水平（池填满那点差异在噪声里）。所以每步都在跑点名趟（`qsa_indexer_page_select` 排
`held/8` 页 + pass 1 在紧凑域里给保留页的 16,384 行打分），因为 `name_pages` 只对 `n == 1` 且池已满
的调用跳过，而 mTP 的校验步是 n = 2–3。

**第三层：nsys（65K 格，归档 65,536、池 128 页、`--max-new 256`）**。用 `-t cuda --sample none` 采全程，
按"最后一个 `GrdY ≥ 512` 的内核"切出解码窗（3.34 s / 256 步 = 13.1 ms/步，含 nsys 开销）：

| | 每步 |
|---|---|
| **GPU 忙**（18,021 个内核 / 256 步 = 70 个/步） | **0.76 ms（5.8% 占用）** |
| 其中 `qsa_split_select` 0.057 + `qsa_score` 0.039 + `qsa_order_selected` 0.017 + `qsa_pool` 0.012 | **0.125 ms（1%）** |
| 其余 GPU：`vec::kernel`（量化 GEMM）0.165、`recurrent_fold` 0.070、`sparse_attention` 0.031… | 0.63 ms |
| **主机 API 合计** | **10.84 ms** |

主机那 10.84 ms 的构成（`cuda_api_trace`）：

| API | 次数/步 | ms/步 |
|---|---|---|
| `cudaStreamSynchronize` | 1.9 | **4.95** |
| `cudaMemcpyAsync` | 185 | **2.70** |
| `cudaFree` | 1.8 | 0.80 |
| `cudaFreeHost` | 0.12（5 ms 一次） | 0.62 |
| 发射（`cudaLaunchKernel*`） | 55 | 0.94 |
| `cudaMemcpy`（同步） | 16 | 0.29 |
| `cudaGraphLaunch` | 2.7 | 0.25 |

**读法**：GPU 每步只做 0.76 ms，而步长 13 ms ⇒ **解码是主机受限**，且钱不在发射（0.94 ms），在
① 一到两次 `cudaStreamSynchronize`，每次 ~2.5 ms（GPU 侧没有对应的活，是 WDDM/驱动的往返）；
② 185 个 14 µs 的小 `cudaMemcpyAsync`（召回的搬页 + 淘汰，一页一个）；
③ 每步的 `cudaFree`/`cudaFreeHost`（`recall_best`/`recall_rows`/`recall_best_host` 这类缓冲按次重建）。

**这一步之前的判断错在哪**：页打分与小内核发射确实是"每步一次"，但它们加起来 0.19 ms（`qsa_pool` 0.012 +
`split_select` 0.057 + 页短名单未跑），比主机往返小两个数量级；§12.28 说的"剩下 5 tok/s 要 profile 不是猜"
到这里有了答案，而这个答案把靶子从内核搬到了主机。

**留给下一刀的清单**（都只动主机侧，不改选择语义）：

1. **同步**：召回的名字读回每步 1–2 次，每次 ~2.5 ms。§12.21 已经把校验的召回延后到尾声，把 prompt
   chunk 与解码一并批成"一步一次、十层共用一个 D2H"能把 4.95 ms 压到 ~0.6 ms。
2. **搬页**：一页一个 `cudaMemcpyAsync`，128 页就是 128 次驱动往返。按页表做一个批量/设备侧拷贝能把这
   2.70 ms 压到几十 µs（`qsa_indexer_pool_page_key` 已经证明设备侧干这件事不贵）。
3. **分配**：`recall_best`/`recall_best_host`/`recall_rows` 按次 `DeviceBuffer`+`resize`，每步 1.4 ms 白给，
   按序列持有即可。
4. **点名趟本身**（第二层那个 12 ms/步）：如果 1–3 做完，它会成为下一个大头；届时的选项是窄调用
   （n ≤ 3）只按页键点名（`qsa_indexer_page_select` 已经给出页序，省掉 16,384 行的行级复算，16× 少读），
   或者把 `held/8` 在窄调用时降到 `held/16`。召回质量要用针格复验（页均键的稀释边界，§12.26/§12.27）。

**口径**：nsys 那一格的解码是 76 tok/s（无 nsys 时同格 100.5），主机时间被追踪放大；表里的**占用量级**
（GPU 5.8%、选择 1%、主机 80%）不受放大影响，绝对毫秒数按 65K 格无 nsys 的 10.0 ms/步读。
`qsa_dec65.nsys-rep` 与 `cuda_gpu_trace`/`cuda_api_trace` 的 CSV 留在 `perf-run/`，切窗脚本是一次性的
python（按最后一个 `GrdY ≥ 512` 的内核切）。

### 12.34 召回搬页改成一个批次：一个内核一次上传，65K 解码 +24%、512K +35%（2026-12-14）

§12.33 把解码的成本归到主机往返：一个 token 235.8 次 `cudaMemcpyAsync`（一页一层一平面一次，14.5 µs/次）
加 20.1 次同步 `cudaMemcpy`（块表项，一页 retire 一次、bring 一次），再加尾声按层重复的名字读回
（10 个 slot 读同一个 `selected_named` 缓冲、apply 10 遍）。这一刀把三样都收掉，**选择与 LRFU 语义
不动**：搬的页、准入的槽、表项的终值逐位相同。

**为什么能成批**。`bring_back` 一次准入要抄一个页的全部（层 × 平面）并写各 rank 的表项，
`retire_page` 写回环映射——这些写在同一个 call 的尾声（或 eager 命名的 pass 1 之后）里**没有任何读者**：
下一次注意力在最末的 kernel 之后才读池与表。所以可以把它们记进 host 侧描述符表，最后一次上传、
一个内核做完：

- `QsaRecallCopy { dst, src, bytes }`：一个块一个 CTA，16 字节向量拷贝（`bytes` 非 16 倍数时按字节收尾）；
  `QsaRecallEntry { table, page, entry }`：一个线程按顺序写（同一条目写两次，最后的值生效，不需要去重）。
  `qsa_recall_batch`（`qsa_indexer.cu`）接收设备上的描述符，`grid = copies + (entries ? 1 : 0)`。
- **归档页本来就是 pinned host 内存**（`State.archive`，`cudaHostAllocPortable`）；kernel 直接按 UVA 地址
  读它（Windows/WDDM 下映射进 GPU 地址空间，探针确认 `cudaHostGetDevicePointer` 返回同址）。实测
  353 个 64 KiB 拷贝（23 MB）1.86 ms、705 个（46 MB）3.72 ms，即 **12.5 GB/s**，与拷贝引擎的
  15 GB/s 同量级；还省了每页一次命令处理器的开销（GPU 忙时反而从 2.67 降到 2.05 ms/token）。
- `flush_recall_batch` 在每 rank 的流上：把去重后的拷贝与表项拼进持久 pinned staging，`cudaMemcpyAsync`
  一次上传到持久描述符缓冲（不够才翻倍并等在流上），再发一个内核。**去重**：同一目标地址被后一次准入
  覆盖时只留最后一次拷贝（`recall_copy_order` 按地址排序取最后一个下标），表项按记录顺序执行。
  此前一次 `bring_back` 是一页 20 次 `cudaMemcpyAsync` + 2 次同步 `cudaMemcpy`；现在整个尾声 1 次上传
  + 1 个内核。

**名字读回**。`recall_epilogue` 的证据在代码里：`qsa_part` 的每个 QSA 层都把 pass 1 的名字写进同一个
`rank.selected_named`/`counts_named` 缓冲（固定地址，捕获安全），所以尾声原先的 10 个 slot 是 20 次
D2H 读同一份字节、apply 10 遍（相同名字的重复 apply 是幂等的：`recall_raised` 已记下该页的 raise）。
现在每个 rank 只读一次（取该 rank 最宽的 slot 宽度，窄 slot 用前缀——`selected` 是 token-major，
每 token 的 stride 固定 k，所以前缀就是它的行；counts 同理），等一次，每个 (sequence, tokens, boundary)
只 apply 一次。`recall_apply` 改成直接收 `rows`/`counts` 指针，不再把读回拷进 `recall_rows`。
`--kvmem-verify-transfers` 仍保留逐层 apply 与逐行检查（它要 `state` 的键环引用）。

**§12.33 的“缓冲”一条是错的，顺手校正**。`recall_best`/`recall_best_host`/`recall_rows` 本来就是
`Executor::Impl` 的成员，只在容量不够时才 `DeviceBuffer`/`resize`，不是每步重建；§12.33 表里
`cudaFree` 1.8、`cudaFreeHost` 0.1 次/步（0.80+0.62 ms）不随召回走——16K 短格 trace 里召回批内核
只发了 6 次，`cudaFree` 仍有 426 次，是库内临时分配（cublas/MAGMA 一类），与本轮无关。真正从按次
变成持久的是：尾声读回 vector（`recall_epilogue_host`）、每 rank 的描述符缓冲与 pinned staging。

**A/B 杠杆**：`NINFER_RECALL_BATCH=0` 退回首路径；`--kvmem-verify-transfers` 与
`NINFER_TRACE_RECALL` 也自动走旧路径（它们要在拷贝后立刻读回）。`release_recall`（序列重启）不改，
逐条 `retire_page` 的同步写保留（不在热路径）。

**实测**（V100-16GB / `Qwen4-35B-A3B-UD-IQ1_S` / `--temperature 0`）：

| 格 | 臂 | 预填 | 解码 |
|---|---|---|---|
| 65K / 窗 32,768 / 归档 65,536 / 召回 **8,192** / shortlist auto / max-new 128 | `NINFER_RECALL_BATCH=0` | 2.09k | 85.7 tok/s |
| 同上 | 默认（批） | 2.09k | **106.4 tok/s（+24%）** |
| 512K / 窗 8,192 / 归档 524,288 / 召回 **8,192** / shortlist auto / max-new 32 | 改前（§12.33 同命令同 prompt） | 1.59k | 52.0 tok/s |
| 同上 | 默认（批） | 1.58k | **70.1 tok/s（+35%）** |

**收益跟着“换页数”走**，不是跟着上下文走：65K 另一格 `--kvmem-recall 65536`（池 1,024 页 = 归档大小，
大多数页常驻、每步新准入的页少）批前批后 106.6–109.5 / 110.1，在噪声内；召回 8,192（池 128 页）
才是每步换页、每页 = 层 × 平面次拷贝的重格。512K 的池 128 页对上 8,192 页归档，换页最多，涨幅也最大。
预填两臂都不动（2.09k、1.59k）：预填的召回税在 pass 1 的打分与逐块点名（§12.19/§12.20），
不是搬页的主机提交。

**nsys 复核**（65K 格 / max-new 64 / `-t cuda --sample none`，解码窗 0.65 s = 64 token）：

| 每 token | 改前（§12.33，256 tok 窗） | 改后 |
|---|---|---|
| `cudaMemcpyAsync` | 235.8 次，3.42 ms | **14.1 次，0.22 ms** |
| `cudaMemcpy`（同步表项） | 20.1 次，0.38 ms | **0 次** |
| `qsa_recall_batch_kernel` | — | 0.34 次，1.09 ms |
| `cudaStreamSynchronize` | 2.5 次，6.38 ms | 2.3 次，6.68 ms（主要是采样那一次，不动） |
| GPU 忙 | 2.67 ms | **2.05 ms** |

剩下的 14.1 次 `cudaMemcpyAsync` 是尾声名字读回（每 rank 2 次）与其它非召回路径；同步没有变少是
因为采样等待（一次/前向）本来就占 6–7 ms，召回尾声那一次 wait 在改名读回后已缩到 0.06 ms 量级。

**验收**：

- 单测：`tests/ops/test_qsa_indexer.cpp` 新增 `recall_batch_case`——64 KiB 对齐拷贝、7,000 字节
  （非 16 倍数尾）拷贝、三条表项含同一位置写两次（最后一次生效）；`ninfer_qsa_indexer_test` PASS。
- 召回：65K 针格（prompt 63,121，针在 50,497，窗 32,768，归档 65,536，召回 8,192，shortlist auto，
  max-new 96）**HIT**，预填 2.09k / 解码 104.4；512K 针格（prompt 515,742，针在 489,955，窗 8,192，
  归档 524,288，召回 8,192，shortlist auto，max-new 96）**HIT**，预填 1.59k / 解码 66.9。
- 控制：`NINFER_RECALL_BATCH=0` 走回旧路径（上表 65K 85.7 即该臂）；诊断/追踪路径逐位旧行为。

### 12.35 采样等待与“库内临时分配”：两刀 A/B 都为零，步内账本说明 decode 是 verify 前向的 GPU 时间（2026-12-15）

§12.34 收尾留的两件是“采样那一次同步等待（6.7 ms/token）”和“库内临时分配（cublas/MAGMA）的抖动”。
这一节把两件都做了 A/B，并给了一份主机时钟的步内账本：**两件都不在等待机制或分配上**；decode 一步的
18 ms 里 16 ms 是 MTP draft 与 verify 前向的 GPU 时间，等待只是等它。

**一刀：低延迟等待（spin）**。`device_wait.cu` 加 `wait_for_stream_spin`（持久 `cudaEventDisableTiming`
事件，`cudaEventRecord` 后在 `cudaEventQuery` 上自旋，退避 `_mm_pause`，100 ms 回退阻塞等待，非捕获流
才走），接到 4 个热路径等待（`sample()` 的 D2H、speculative accept 的 D2H、draft 的逐 step
confidence/ids 读回）。16K 格（ud-iq1_s，conv 4096，arc 8192，recall 8192，shortlist off，
`--max-new 192`，`NINFER_WAIT_SPIN=1` vs `0`，各 3 跑）：

| 臂 | decode tok/s（3 跑） | 均值 |
|---|---|---|
| spin=1 | 125.5、125.1、124.1 | 124.9 |
| spin=0 | 122.6、124.7、127.0 | 124.8 |

**零**（噪声内），代码退回。

**二刀：少一次同步**。`--draft-min-p 0` 把 MTP 的逐 step confidence 回读（每 step 一次 wait，早停）
换成整链一次 graph + 一次 wait（`draft()` 的 `confidence == nullptr || extents.empty()` 分支）。
16K 格同参数各 2 跑：默认 125.4、126.2；`--draft-min-p 0` 124.8、121.7 —— 少一次 wait 但多跑
没截断的 draft 步，**净零**。

**步内账本**（16K 格 `--max-new 64`，`NINFER_STEP_TIME=1` 临时打点在 `speculative_round`，跑完退回）：

| 阶段 | 定时起点→终点 | 典型值（k=2、cols=3） |
|---|---|---|
| draft | 轮次开始→`executor.draft()` 返回（含 D2H 回读的 wait，等 MTP 两步） | 2.2 ms |
| verify | `executor.verify()` 调用（8 段 graph 的 launch，无等待） | 0.8 ms |
| accept | verify 返回到 accept D2H 的 wait 返回（等 verify 前向 + accept kernel） | **14.2 ms** |
| host | wait 返回到 `commit()` 前（输出策略、记账） | 0.014 ms |
| commit | `executor.commit()`（10 层 `qsa_indexer_append` + GDN fold + `mtp_catch_up` 的一次 MTP pass） | 1.0 ms |
| 合计 | | 18.2 ms（出 2–3 token） |

k=1 的轮次同样是 18–23 ms（cols=2），说明 verify 的 2/3 列几乎同价。`accept` 那 14.2 ms 是 verify
前向的 GPU 执行时间，不是主机等待机制：**decode 的瓶颈是 verify 前向**（44 层中 ~10 层 QSA + GDN 的
3 列前向，V100 上 14 ms）。draft 2.2 ms 是 MTP 的 2 步。commit 1 ms 的主机+发射。

**更正 §12.33/§12.34 的两个读法**（它们都源自把 nsys 的 `cuda_gpu_trace` 求和当 GPU 忙碌时间）：

1. **nsys 的 kernel duration 求和在 decode 段丢了大部分**：`qsa_batch65` 的尾部（decode）每 100 ms
   只累出 15–25 ms busy（前 1.9 s 的 prefill 是 90–100 ms），而主机时钟在同一段里 `accept` 一项就
   14.2 ms/步。graph 内节点在导出里有未计入的部分，所以“GPU 只忙 5.8%”不可信；“sync 是 WDDM 往返”
   的推论也不成立（spin 为零、少一次 wait 也为零）。
2. **466 次 `cudaFree` 不是每步的库内临时分配**：按时间它们是两簇——加载期的 10.15–12.0 s
   （460 次 `cudaMalloc` + `cudaMemcpy` + `cudaStreamSynchronize` 的 `make_table`/`DeviceBuffer::
   copy_from_host` 模式，~450 ms，一次性）与收尾的 43.1 s（466 次 free 释放模型）。decode 窗内
   `cudaMalloc`/`cudaFree`/`cudaHostAlloc`/`cudaFreeHost` 各 1 次。没有每步的分配抖动可调。

**下一步的真实候选**（按量级）：① verify 前向的 GPU 时间占 78%（14.2/18.2）——它是 3 列的
QSA+GDN+MoE 前向，要动的是 kernel/fusion（不在 kvmem 账上）；② `commit` 的 1 ms 主机时间（10 次
`qsa_indexer_append` launch + host 记账 + `mtp_catch_up`），按 verify 宽度的图化能把它压到 ~0.3 ms；
③ draft 2.2 ms 是 MTP 两步前向，已是 GPU 时间。

### 12.36 ① verify 前向的账簿：14.9 ms 的 GPU 时间、1,226 个 kernel/步，node 粒度 trace 才看得见（2026-12-15）

§12.35 把 decode 的大头指到 verify 前向（主机账本 `accept` 14.2 ms）。这一节先把它量实、再拆它的 GPU 成分，
为 kernel/fusion 层面的改动定位。两个新工具先行：

- **CUDA event 锚定**（16K 格 `--max-new 64`，`NINFER_STEP_TIME` 临时打点在 `speculative_round`，
  `ev0` = `verify()` 前、`ev1` = verify 返回、`ev2` = accept 的 D2H 之后）：`ev0→ev1` = **14.7–15.1 ms**
  （verify 的 8 段 graph 在流上的真实执行），`ev1→ev2` = 0.11–0.15 ms（accept kernel + D2H）。
  主机侧同一轮 `draft` 2.0–2.6 ms、`verify()`（只发 launch）0.8–1.5 ms、`accept`（等）13.4–14.3 ms、
  `commit` 1.0–2.4 ms。**verify 前向确实 15 ms 的量级，不是等待税**。
- **nsys 的图粒度坑**：`cuda_gpu_trace` 默认 `--cuda-graph-trace=graph`，图内节点**不展开**为 kernel 行
  —— 这就是 §12.33 的“GPU 只忙 5.8%”和 §12.35 的“duration 求和漏大半”的根因。加
  `--cuda-graph-trace=node` 重采（`perf-run/qsa_node16.nsys-rep`，16K 格 max-new 16）：decode 稳定段
  162 ms（7 步、2.3 token/步）有 **8,582 个 kernel**，duration 求和 123.2 ms。

**verify 前向的成分**（162 ms 窗，node trace；recall 那一笔只出现 1 次）：

| 类别 | ms | 占比 | 主要 kernel（次数 / 每次） |
|---|---|---|---|
| MoE(gguf vec decode) | 48.6 | **39.5%** | `moe_decode_down/up/prep/route_logits`、`jobs_kernel`；`up<19,4>` 53 µs×47、`down<16,4>` 52 µs×30、prep 15 µs×292、route 12 µs×286 |
| gguf 向量（dense 投影） | 24.5 | 19.9% | `vec::kernel<12,1/2/3>`（183/367/383 µs 的大 GEMV 与 19 µs 的窄调用）、`quantize_vector` 2 µs×653 |
| hyper-connection | 17.1 | 13.8% | `hc_norm` 2–3 µs、`hc_down_narrow_q8` 8–11 µs、`hc_up_mix_q8` 7 µs（每层两条读链） |
| qsa indexer | 12.5 | 10.2% | 其中 `qsa_recall_batch` 4.99 ms（1 次）；`qsa_select` 15 µs×167、`order` 10 µs、`score` 10 µs、`pool/tail` 2 µs×321 |
| sparse attention | 5.4 | 4.4% | `sparse_attention<8,true>` 34 µs×89 |
| gemm / proj | 5.2 | 4.2% | `small_project` 31 µs×103、`magma_sgemmEx`/`cutlass` |
| gated delta net | 4.9 | 4.0% | `recurrent_record` 14 µs×210、`recurrent_fold` 166 µs×7 |
| 其它 | 5.0 | 4.0% | `target_logprobs`/`argmax`/memcpy 等 |

**形状**：**每步 1,226 个 kernel**（42 kb → 每层约 26 个），其中 >50 µs 的只有 29 个/步（合计 3.4 ms），
**其余 1,197 个/步 都在 1–50 µs**（`quantize_vector` 93 次/步、`moe_route` 41、`moe_prep` 42、
`qsa_pool/tail` 各 46、`hc_*` 83+83 …）。每层是这条链：
`quantize → vec::kernel → hc_norm → hc_down_narrow → hc_up_mix → moe_prep → moe_route → moe_up →
moe_down → moe_up(shared) → moe_down_rows(shared) → decode_store → hc_write → hc_norm(下一层) …`。
MoE 与 gguf-vector 的 GEMV 已按 V100 校准（46 routed keys、每块 4 blocks/SM、grid 1–1.2 wave、
chunk 1/2/4/8 模板、cooperative loads、PDL 提前启动）；单看每个 kernel 已贴着它们的延迟/带宽下限
——**要再拿时间只能减 kernel 数（fusion），而每层内 down→up→route 的跨 CTA 依赖使“单点融两个”多不可行，
需要逐层的 fused kernel（相当于把 segment 内的 26 个 kernel 重写成若干大 kernel），是一次独立的大改**。

**两个便宜的旋钮先 A/B 掉（都没肉）**：

- `kSegmentLayers`（verify/decode 图的分段，6 层/段 → 8 段）：16K 格 `NINFER_SEG_LAYERS` 6/12/24/64 →
  126.5/127.5、126.1/126.7、122.3/126.5、126.2/128.1 tok/s（prefill 都在 2.12k）。**段数无关**（临时
  env 已退回）。
- verify 宽度（`--spec mtp --draft-tokens N`，16K 格）：2 → 121.9/126.3、3 → **129.1（+4%）**、4 → 106.0、
  6 → 93.1、8 → 16.3。3 drafts = 4 列（`decode_chunk(4)=4`，与 3 列同模板）是免费上限；4 drafts 起
  5 列掉进 chunk=8（+MTP 多两步前向）而变慢。

**本轮没有改 kernel**：① 的落地项是下一轮要选的 fused kernel 工程（优先 MoE 的 prep+route 合成一
kernel——4 个 CTA 的 prep 与 12 µs 的 route 每层各一次；以及 hc 读链的 norm+down+up 之间只能靠
层内重写合并）。文件：`perf-run/qsa_node16.nsys-rep` / `node16_gpu.csv`（node 粒度，含 graph 节点）。

### 12.37 commit() 图化：单序列的层追加 + GDN fold + MTP catch-up 一条图（2026-12-15）

§12.36 的两个候选：① 先试了 MoE 的 prep+route 融合；② commit() 图化。结果 ① 为零（退回），② 成立。

**① MoE prep+route 融合（零，已退回）**。把 `moe_decode_prep_kernel` 的输入量化与清零并进
`moe_route_logits_kernel`：比行 CTA 多 `tokens+1` 个 prep CTA（量化函数从 `ggml_bridge_vec.cuh` 抽到
`decode_quantize.cuh` 共用），`decode_open` 把准备延后给路由，单测补 q8_1/qsum/zero 的宿主对照与
“有/无 prep 输出逐位相同”。16K 格 max-new 384 四对交替：融合臂 122.1/127.6/125.9/126.1、原臂
126.2/122.1/124.5/125.7（合计 8 跑均值 124.8 vs 124.6）——**零**。node 粒度 trace 说明了原因：稳态图里
side stream 的 prep（13.4 µs）与主 stream 的 route（14.5 µs）本来就锁步并发（起始差 0.3 µs），关键路径是
`max` 而不是和；融合只能省节点列表、省不掉时间。按惯例退回。

**② commit() 图化（+4.8%）**。§12.35 的账本里 commit 主机 1.0–2.4 ms，拆开（临时 `NINFER_COMMIT_TIME`
打点，已退）：valid 55 µs、`advance` 循环 240 µs（40 层：10 次 `qsa_indexer_append` 各 2 launch + PLE
history）、GDN fold 12 µs、**`mtp_catch_up` 740 µs**（其中 MTP 层 `mtp_pass` 的 host 发射 ~600 µs、
`stage_mtp` 90–135 µs、host 构建 40–60 µs）。Windows/WDDM 上一次 launch ~10 µs，这段是 ~80 个小 kernel
的发射地板，单点省不出来。

实现（`src/models/qwen4_exp/executor.cpp`）：

- `CommitGraph`（`PassGraphs` 旁）：单序列（`batch.size()==1`、单卡、非 TP、无 drafter/stream/cache、
  Volta 风格无 side-chain、非诊断/传输路径、`options.cuda_graphs`）的 commit 捕获一条图：**所有层的
  `advance`（qsa append + PLE advance）+ 各行 GDN `fold->execute` + `stage_hidden` casts +
  `mtp_pending` D2D 拷贝 + `stage_mtp` 的上传 + `mtp_pass(drafting=false)`**。按
  `(sequence, kept, active_verify_width, cells, pool_full)` 缓存：`kept`/`cells` 决定张量形状与网格，
  `pool_full` 锁住 `qsa_part` 里 MTP 选择 pass-1 的 host 分支（满池单列跳过）。每种形状首次仍走 eager
  （已初始化），第二次捕获并立即重放；`NINFER_COMMIT_GRAPH=0` 是 A/B 杠杆。
- 主机每次只做：校验、构建 `committed` 与 `MtpCatchUpPlan`（`plan_mtp_catch_up` 纯 host，eager 与图路径
  共用）、把 ids/positions/rope 写进 pinned `mtp_staging`、在流上做 MTP 层的 `archive_evicted`/
  `evict_mtp_once`（图内 `graph_body` 跳过它们）、`cudaGraphLaunch`，然后返回。
- **MTP 层的召回延后到图的后面**：图里的 `qsa_part` 以 `graph_body=true` 捕获，pass-1 的页名写进单独
  的 `mtp_selected_named/counts_named`（捕获时临时换 `rank.selected_named` 指针，重放写这组缓冲，下一次
  verify 的重放不会覆盖）。commit 不在图上等：图发射后在 `draft()` 末尾的流同步之后（或在下一个 `pass()`
  之前）由 `apply_pending_mtp_recall` 异步读回并把页的准入交给 `recall_apply`（row 路径；`qsa_recall_pages`
  的 device `first` 已被下一次 draft 的 staging 覆盖，host 直接按 `first_position`/`tokens` 算 boundary）。
  这样 commit 的关键路径不再包含图的 GPU 时间（原 eager 里 `qsa_part` 的 inline `recall_named` 本来就有
  一次 `wait_for_stream`，图化后这次等待也被挪出）。语义与 `kVerifyNamesAtEnd` 的一步延迟同构：MTP 层本次
  命名页在下一次 verify 前驻留；中间的 draft 步少用一轮（64 个 token 的对照输出与 eager **逐行相同**）。

**实测**（16K 格，ud-iq1_s，conv 4096，arc 8192，recall 8192，shortlist off，max-new 384，draft=2，
四对交替）：

| 臂 | decode tok/s（4 跑） | 均值 |
|---|---|---|
| `NINFER_COMMIT_GRAPH=1`（默认） | 129.6、131.4、129.3、133.4 | **130.9（+4.8%）** |
| `NINFER_COMMIT_GRAPH=0` | 123.2、124.5、126.3、125.6 | 124.9 |

commit 主机时间（max-new 64，同一二进制）：图臂中位 **228 µs**（valid 55 + 构建 2 + 图发射 110 + 收尾），
eager 臂中位 **~1.05–1.5 ms**；图路径覆盖 91% 的 commit（首形状首次 eager）。图的 GPU 时间（~570 µs：
fold 166 + 各层 append + MTP pass）在 commit 返回后与 draft 的主机发射重叠。

**验收**：kvmem 开/关两格 max-new 64，`NINFER_COMMIT_GRAPH=1/0` 输出逐行相同；65K 针格（prompt 63,121，
针 50,497，窗 32,768，档 65,536，召回 65,536，max-new 96）**HIT**；512K 针格（prompt 515,742，针 489,955，
窗 8,192，档 524,288，召回 8,192，shortlist auto）**HIT**（`perf-run/needle512k_cg.log`）。

### 12.38 ③ draft 在 kvmem 下每步一图 + commit staging 拆分（2026-12-15，+3.7%）

§12.35/§12.36 的 ③：draft 的 2.0–2.6 ms 主机时间被当作"已是 MTP 两步前向的 GPU 时间"。临时账本
（`NINFER_DRAFT_TIME`，已退）推翻了这一点：**kvmem 开时 draft 整条走 eager**——`draft()` 的图判据带
`!kv_archive.enabled()`，因为 `qsa_part` 里的归档拷贝按位置在主机构造、不能进 capture。实测（16K 格，
max-new 64，graph=0）：`launch` 1.46 ms（两遍 MTP 层 eager 发射，约 120 个小 kernel × WDDM ~10 µs）、
`front` 0.47 ms（其中 `stage_mtp` 等 `mtp_staged` 占 0.20–0.43 ms）、收尾 `wait` 0.30 ms。两处都真实：

- **draft 图化 + 归档 prologue**（`src/models/qwen4_exp/executor.cpp`）：
  - `draft()` 的图判据允许 `kv_archive` 开：`!kv_archive.enabled() || pool_pages == 0 ||
    drafting.front()->recall.full()`。满池时 MTP 层单 token 的 pass-1 names 本来就跳过（`name_pages`
    的 `!(n == 1 && recall.full())`），所以捕获的图不需要 read-back epilogue；池未满（或不靠池）时
    保留 eager，eager 与图路径的召回/名字语义保持逐位一致。诊断/传输路径（`kv_verify_transfers`、
    `kv_track_*`）仍走 eager。`NINFER_DRAFT_GRAPH=0` 是 A/B 杠杆。
  - 捕获期间置 `graph_body=true`，`qsa_part` 因而跳过 `archive_evicted`/`evict_mtp_once` 与内联
    names；每步的归档拷贝改由主机在图外（capture/instantiate 之后、launch 之前）按
    `first = position - 1 + i` 调用 `archive_evicted(sequence.mtp, ...)` + `evict_mtp_once`，顺序与
    eager 的 `!graph_body` 分支一致（prologue）。
  - 归档开启时整链改走 **每步一张图**（`step_graphs`/`sampled_step_graphs`），每步有自己位置相关的
    prologue（prologue 只在 `run` 时调用，首次 eager 跑仍由 `qsa_part` 自己做归档）；非归档保持原
    来的整链图（`draft_graphs`）。全层 2 步 = 2 次 `cudaGraphLaunch`。
- **commit 图的 staging 拆分**：§12.37 在 commit 图发射后记的 `mtp_staged` 要等**整条 commit 图**
  跑完才触发，而 draft 的 `stage_mtp` 正等这个事件来复用 pinned staging——于是 draft 前端被 commit 图
  尾部卡 0.2–0.4 ms。给 commit 图独立的 `mtp_commit_staging` + `mtp_commit_staged`（`fill_mtp_staging`/
  `upload_mtp_staging` 捕获的上传节点读它；`stage_mtp` 仍用 draft 的 `mtp_staging`/`mtp_staged`），
  两者互不等：draft 的 `stagewait` 从 0.2–0.4 ms 降到 ~44 µs。（试过把 `cudaEventRecord` 放进 commit
  图体当 event record node，运行期 `cudaEventWait` 报 `cudaErrorInvalidValue`，已撤回。）

**实测**（V100-16GB，UD-IQ1_S，`--spec mtp --draft-tokens 2`，温度 0）：

| 格 | `NINFER_DRAFT_GRAPH=0`（eager） | `=1`（默认，每步图） | 变化 |
|---|---|---|---|
| 16K，budget 4096 / arc 8192 / rec 8192 / shortlist off，max-new 384（4 对交替） | 129.7、128.7、128.6、127.9（均 128.7） | 132.9、133.6、133.5、133.7（均 **133.4**） | **+3.7%** |
| 65K，budget 32768 / arc 65536 / rec 8192 / shortlist auto，max-new 128（2 对） | 108.2、108.0（均 108.1） | 109.3、110.3（均 **109.8**） | +1.6%，预填 2.09k 不变 |

draft 主机账本（临时打点，同一二进制，16K 格）：图臂 `front≈100 µs / launch≈176 µs / wait≈1.5 ms /
total≈1.85 ms`；eager 臂（拆分 staging 后）`front≈100 / launch≈1.27 ms / wait≈0.73 ms / total≈2.12 ms`；
改前 `front≈470 / launch≈1.46 ms / wait≈0.30 ms / total≈2.2–2.3 ms`。图臂的 wait 变长是因为 GPU 不再被
主机发射拖住；净省下的是 draft 返回前的全部时间（~0.3 ms/轮），且 commit 图的尾部可与 draft 前端
重叠。draft 两步本身的 GPU 时间（~1.5 ms）未变，仍是下一层的大头（MTP 层 ~0.8 ms/步）。

**验收**：16K 格 max-new 64、kvmem 开/关两格，`NINFER_DRAFT_GRAPH=1/0` 输出逐行相同；65K 格
rec 65536/arc 65536（池未满→eager 门）max-new 64 输出逐行相同；65K 针格（63,121 prompt，针
50,497，win 32,768，arc 65,536，rec 8,192，shortlist auto，满池走 draft 图）**HIT**，预填 2.09k /
解码 109.7；512K 针格（515,742 prompt，针 489,955，win 8,192，arc 524,288，rec 8,192，shortlist auto）
**HIT**，预填 1.59k / 解码 72.6，361 s（`perf-run/needle512k_dg.log`）。

### 12.39 draft 两步的 kernel 账与三刀（2026-12-15，+2.9%）

§12.38 把 draft 的两步放进每步一图后，临时 node 粒度 trace（`perf-run/draftg16.nsys-rep`，16K 格）
把每步的 ~550 µs kernel 时间拆开：**proposal head 183 µs**（131,072 行 × 2048 Q4_K，151 MiB，
~825 GB/s，贴着 V100 HBM 带宽；两步各读一遍 = 366 µs）是带宽地板；余下 ~360 µs/步里 QSA 块 ~135 µs
（其中 BF16 indexer projection `small_project` 22 µs、`qsa_select` 17 µs、`qsa_order_selected` 10.7 µs、
`qsa_score` 9.5 µs、`qsa_window_blocks` 8 µs、attention 21+8 µs、qkv/out 投影与 gate ~40 µs）、
MoE ~99 µs、三条 hc 读链 ~58 µs（`hc_down_narrow_q8` 3×9–11 µs）、embed/fc ~39 µs、head 数学 14 µs。
三处可以立即拿掉的浪费：

- **短 BF16 投影走 runtime-shape GEMV**（`src/ops/linear/linear.cpp`）：Volta 上 `sm70_route` 先于
  BF16 向量路径命中，`dispatch_linear`/`linear_together` 把任何小 T 的 BF16 权重都送进 sm70 的
  `small_project` 张量核 tile——对 QSA 的 BF16 indexer 投影 [640, 2048] 只有 20 个 CTA（80 SM 的
  四分之一）且 T=1，实测 22–24 µs。改为在 `dispatch_linear` 最前面、并在 `linear_together` 的
  BF16 分支放开 `sm70_route` 限制，满足 `bf16_dispatch_vector`（既有 `bf16_general_gemv_kernel`：
  一行一个 warp，640 行 = 80 个 CTA）时走它；`NINFER_BF16_GEMV=0` 固定回 sm70 tile（A/B 杠杆）。
  trace 复核：`small_project` 全消失，`bf16_general_gemv` 7–10 µs（grid 80）、12–15 µs（grid 256）、
  42 µs（grid 1024）。16K 格 max-new 384 两跑：旧 132.5/132.7（均 132.6）→ 134.4/134.9（均 **134.65**，
  **+1.5%**）；64 token 输出与旧路径逐行相同；`ninfer_linear_bf16_a16_test` 通过。
- **第二次选择不再 best-first 排序**（`src/models/qwen4_exp/executor.cpp`）：`qsa_part` 的 pass 2 传
  `best_first = pool_pages != 0`，每次都跑 `qsa_order_selected_kernel`（512 元素 bitonic sort，~10.7 µs）。
  但按 `qsa_indexer.cu` 的契约，best-first 顺序只服务 recall 命名（pool 按到达顺序占位）；pass 2 的
  `selected` 只进 attention，而 `qsa_indexer_blocks`（`qsa_window_blocks_kernel`）自己按 block 重排。
  默认改为 `false`，`NINFER_SELECT_ORDER=1` 恢复（A/B 杠杆）。单项 133.5/132.8（均 133.15）vs 132.6
  ≈ **+0.4%**；与上一项合并 135.3/135.3（均 135.3）vs 132.6 **+2.0%**。
- **hc_down Q8 每个 CTA 2 行而不是 4 行（hidden 2048）**（`src/ops/hyper_connection/hyper_connection.cu`）：
  `Geometry` 注释写明 hidden 2048 “not measured apart”：kDownQ8Rows=4 时 260 行只有 65 个 CTA（80 SM 中
  15 个空着），共享内存 34.8 KiB/CTA。临时 `NINFER_HC_ROWS` 开关实测（已退）：4 行 134.6/133.9（均
  134.25）vs 2 行 137.2/137.7（均 **137.45**，**+2.4%**）；1 行（260 CTA）136.1/136.7/136.9（均 136.57）
  vs 2 行 137.0/136.1/135.1（均 136.07），因每 CTA 重读 32 KiB 激活（总 8.5 MB）不再涨。默认改为
  `kDownQ8Rows = Hidden == 2560 ? 4 : 2`（hidden 5120 原已 2；hidden 2560 保留 RTX 3090 实测的 4）。
  每行算术不变（warp 布局相同），输出逐行一致。

**合计**（16K 格 max-new 384，V100-16GB，UD-IQ1_S，budget 4096/arc 8192/rec 8192/shortlist off，
draft=2）：最终默认 4 跑 137.3、135.5、136.1、137.1（均 **136.5**），同会话旧基线 132.6（132.5/132.7）
→ **+2.9%**（分项 A/B 为 +1.5% / +0.4% / +2.4%，各 2 跑，噪声约 ±0.5%）。65K 针格（rec8192/
win32768/arc65536/shortlist auto）**HIT**，解码 113.7（前 109.7）；512K 针格（win8192/arc524288/
rec8192/shortlist auto）**HIT**，预填 1.59k / 解码 73.2，351 s（`perf-run/needle512k_bf16log.log`）。
kvmem 关烟测正常（16K max-new 64，133.0 tok/s）。draft 两步剩余大头：proposal head 2×183 µs 是
读 2×151 MiB Q4_K 的带宽地板，MTP 层 ~2×300 µs 由逐层 kernel 的延迟下限构成（hc/MoE/QSA 各链已贴底）。

### 12.40 贴底之后：proposal head 后处理融合与 MTP 层小 kernel（2026-12-16，+1.9%）

§12.39 把两处地板量了出来：proposal head 2×183 µs 是读 2×151 MiB Q4_K 的 HBM 带宽地板
（~825 GB/s，空读实测 ~890 GB/s，余量 ~13 µs/步），MTP 层 ~2×300 µs 是逐层 kernel 的延迟下限。
地板本身不动，这一刀削的是围在地板周围的 kernel 与发射链（每步 ~40 个小 kernel，每个 1–20 µs）：

- **sparse attention 的 split 与 merge**（`src/ops/sparse_attention/sparse_attention.cu`）：
  `kSplitPositions = 2*kTile`→`kTile`（32），每头的 split 数 33→65（每 split 的位置减半），
  partial 槽位从 `(t*kSplits+s)*QHeads+head` 改为按头连续的 `(t*QHeads+head)*kSplits+s`；
  `sparse_attention_merge_kernel` 由每个 split 两次跨步串行全局读改为先把该头 65 个
  `split_max/split_sum` 暂存 shared（`threadIdx.x < kSplits` 一次读完）、全线程扫出全局 max、再
  一次算好 `split_weight = __expf(max - maximum)`，value 循环 `#pragma unroll 4` 顺序读连续槽。
  trace：merge 11.35→7.99 µs/次；仅此一刀的 A/B 140.2 vs 136.5（+2.7%）。试过 `kSplitPositions =
  kTile/2`（16，129 splits）：129.6–132.0 明显回归（每 split 固定开销），退回 32。
- **QSA indexer 选择链**（`src/ops/qsa_indexer/qsa_indexer.cu`）：`select_row` 增加 `staged` 指针，
  `qsa_select_kernel`/`qsa_split_select_kernel` 在 `blocks <= kPartBlocks` 时把键拷进 shared 再跑
  radix 扫描（单 CTA 的重复依赖全局读改 shared；staging 后 `qsa_select` 仍 ~15.8 µs，瓶颈在 4×256
  hist 前缀与 compaction 本身）；`qsa_order_selected_kernel`/`qsa_window_blocks_kernel` 的 512 元素
  bitonic 网络改为每线程一个元素放寄存器，`j < 32` 的 compare-exchange 用 `__shfl_xor_sync`，只有
  `j >= 32` 经 shared 交换，barrier 45→20；一步（T=1）的 `qsa_pool_kernel`+`qsa_tail_kernel`
  合成 `qsa_pool_tail_kernel`（一个 CTA 128 线程先算完成块、再写未完成块的 tail）。trace：
  `qsa_window_blocks` 8.1→5.4 µs，`pool+tail` 2 次发射→1（~2.7 µs）。
- **proposal head 后处理融合**（`src/ops/kernel/argmax.cuh`、`launcher/argmax.cu`、`wrapper/argmax.cpp`、
  `include/ninfer/ops/argmax.h`、`executor.cpp`）：新算子 `argmax_top2_remap`，两个 kernel——
  `argmax_top2_tiles_kernel`（每 CTA 256 线程 × 4 行 = 1024 行一个 tile，线程内保持 (best, second)，
  warp shuffle 归并，tile 结果写 `partial[(token*tiles+tile)*4]`）和 `argmax_top2_reduce_kernel`
  （每列一个 CTA 归并 tiles，`threadIdx 0` 用 `id_map[row]` 直接把 shortlist 行映射成 public id 写
  `first/second`）。替换旧的 `argmax_top2`（`cudaMemsetAsync`+`argmax_tiled_atomic`+
  `argmax_second_init`+`argmax_second_kernel`）加两次 `proposal_remap_token_ids`：7 次发射→2 次，
  logits 只读一遍，second 与 first 同趟选出，remap 无额外读回。`proposal_head()` 在无 raw-logprob
  需求时走它（`sampled_step >= 0` 或无 logprobs）；`target_logprobs` 路径仍保留 raw argmax + remap。
  workspace 为 `tiles × sequences × 16 B`（131072 行 = 128 tiles，~2 KB）。trace：每个 head 步
  旧 argmax/remap 链 ~34 µs（nsys 放大）→ tiles 5.2 + reduce 4.6 µs。
  `tests/ops/test_argmax.cpp` 增加 `argmax_top2_remap` 用例（跨 tile 的次优、平局取小行、行域截断、
  id_map 映射与 second 为空）——`ninfer_argmax_test` OK。
- **试过并退回**：proposal head `vec::kernel` 的 runtime-K 切片循环 `#pragma unroll 2`
  （`ggml_bridge_vec.cuh`）无收益（184 µs 即带宽），已回退；`sparse_attention_kernel` plain 分支
  每 tile 预算 `row_offset` 到 shared 无收益，也已回退。

**实测**（V100-16GB，UD-IQ1_S，16K 格 budget 4096/arc 8192/rec 8192/shortlist off，
`--spec mtp --draft-tokens 2`，max-new 384）：同 build-id 交替 A/B（base/new 轮换 DLL）：
base 137.7、137.6、135.4、136.9（均 136.9）vs new 139.9、140.2、140.6、137.3（均 **139.5**）→ **+1.9%**
（上一轮基线 136.5，本轮分段 A/B：sparse attention +2.7%，其余两项在 trace 中各削数 µs）。
**验收**：16K 格 max-new 64 的完整 stdout base 与 new 逐字节相同（`chk_base.out` vs `chk_new.out`）；
kvmem 关烟测（max-new 64）140.3 tok/s；`ninfer_argmax_test` OK、`ninfer_qsa_indexer_test` PASS、
`ninfer_sparse_attention_test` PASS。剩余：proposal head 2×184 µs ≈ 825 GB/s 的读带宽地板，
MTP 层 kernel 链再往下只能靠把 MoE/hc 链融合成更少 kernel（当前各链已无重复读，收益 ≤ 1%）。

### 12.41 verify 前向的账簿与 IQ 共享查表加载（2026-12-16，+2.1%）

verify 前向占一轮 ~17 ms 的 ~12 ms（§12.36），是解码第一大块。node 粒度 trace（16K 格，max-new 24，
draft 2，`perf-run/nxt2_*` / `tbl_*`）按层拆开：一层 ~300 µs 基本就是各 kernel 时长之和，没有大块空洞
（kernel 间 gap 仅 ~1 µs/个）：

| 段 | 每层 µs | 构成（T=3 列） |
|---|---|---|
| attention / GDN | ~149–165 | `vec::jobs_kernel<Q4_K,3>` ~42（qkv/z/a/b 多产物一发射）、`jobs<Q8_0>` 10.7、`causal_conv1d` 4.1、`recurrent_record` 13.3、`rmsnorm` 4.4、`quantize_vector` 2.7、`vec::kernel<Q4_K>` 14.8、`hc_norm/down/up` 两条链 ×~26 |
| router | 17.4 | `moe_route_logits`，grid 65 CTA（<80 SM），4 warp/CTA |
| routed MoE | 95.6 关键路径 | `moe_decode_up`（IQ1_S / IQ1_M / IQ2_XXS，grid 64×24）48.6 + `moe_decode_down`（IQ2_XXS/IQ2_XS，grid 32×24）47.0；prep 15.7 与路由并行 |
| shared expert | 22.4 + 26.3 | Q5_K `moe_decode_up`（grid 64×3，仅 slot0 干活）/ `down`；体量小但 grid 窄，40 个 CTA 在 routed 的 1536 个 CTA 之后才拿到 SM：v 晚 39.6 µs 起步、比 routed down 晚 ~16.5 µs 收尾，`decode_store` 等它 |
| store | 2.2 | `decode_store` |

即整个 verify 是 **40 层 × ~26 个小 T（T=3）kernel 的延迟/吞吐账**：routed MoE 与 dense GEMV 的寄存器
用量 128/线程（4 blocks/SM，25% 占用）是其设计（ILP 换占用，已按 V100 profile 校准），有效带宽
150–450 GB/s，离 825 GB/s 的 dense 地板还远，但差额来自小 T 下的 IQ 解码与固定开销，不是单纯带宽。
**三处候选**（先便宜后贵）：

- **side stream 最高优先级（零，退回）**：把 `rank.side.stream` 建为 `cudaStreamCreateWithPriority`
  greatest（临时 `NINFER_SIDE_PRIORITY`）：trace 中 shared up 仍晚 routed up 39.7 µs 起步（图内节点的
  block 调度不吃 stream 优先级），A/B 139.98 vs 139.08（均 139.1，+0.6% 噪声内）→ 退回。
- **shared expert 的 up 挪到 `decode_open` 预跑（零，退回）**：`moe_experts_gguf.cu` 里 `run_shared_up`
  原只在 tensor-core 形态于 open 期间（路由前）跑，普通 decode 形态放到 `decode_begin` 的 side stream。
  放开到全形态后 trace 证实 shared_up 由“晚 routed up 39.6 µs”变为“早 2.0 µs”，store 等 shared 的
  16.5 µs 降到 3.2 µs；但共享专家 20 µs 的算力只是移到与 routed up 完全重叠，routed up 中位从 48.6
  涨到 58.8 µs（GPU 总工作量不变，只是重叠方式变了），层周期 303 vs 311 µs，A/B 139.05 vs 138.9
  （4 对交替）→ 净零，退回。**MoE 段是工作量之和守恒**：重排只搬 7 µs 的尾巴，不能省总时间。
- **IQ 共享查表加载 unroll（+2.1%，保留）**：带 decoder 查表的类型（IQ1_S/IQ1_M 2048 word、IQ2_XXS/XS
  512/1024、IQ3_* 等）每个 CTA 要把 `D::table()` 拷进 shared；`moe_decode_up/down(_rows)` 的循环步长
  写的是运行期 `blockDim.x`，IQ1_S 每线程 16 次加载是**串行发射**的（无 `#pragma unroll`，循环上界被
  运行期步长挡住），每块多等 ~2 µs；routed up 一层 1536 块 × 5 波。改成编译期步长
  （`kVecWarps*32` / `kUpWarps*32` / `kDownWarps*32` / 256）+ `#pragma unroll`，共 9 处
  （`ggml_bridge_vec.cuh` 的 `kernel`/`jobs_kernel`/`moe_kernel`/`moe_rows*`/`moe_decode_up/down/down_rows`/
  `slice_dequantize`）。trace：IQ1_S routed up 中位 **48.6→42.7 µs**（×24 层），`jobs_kernel`/`vec::kernel`
  的中位 42.1→40.4、25.5→23.6，层周期 310.8→298.3 µs。16K 格 max-new 384 A/B（同 build-id 轮换 DLL，
  4 对）：HEAD 135.0、138.7、138.7、137.4（均 137.5）vs unroll 141.9、139.3、140.0、140.5（均 **140.4**）
  → **+2.1%**（去掉首对 135.0/141.9 为 +1.6%）。**验收**：16K max-new 64 stdout 与 HEAD 逐字节相同；
  `ninfer_moe_experts_gguf_test` OK；kvmem 关烟测 146.2 tok/s。

剩下的 verify 大头只有两类：routed MoE（IQ1_S/IQ2_XXS 96 µs/层，25% 占用、小 T GEMV）与 dense/hc 链
（~150 µs/层，kernel 数多）；再要显著降只能改写 MoE 解码 kernel 或把层内 kernel 融合，属独立工程。
另：`--draft-tokens 3`（4 列 verify）每轮多摊薄一次权重读，仍是最大的“免 kernel”杠杆（§12.36 +4%）。

### 12.42 只对 active pages 打分与 compact（2026-12-22，V100 16GB）

**归档 pass 1**：`archive.first_held(boundary)` 之前没有任何已写入的归档页，因此 `held == 0` 时
整个 pass 1 被门控跳过（图捕获也随 `pass1_gated` 重新捕获）；`held > 0` 时
`qsa_indexer_page_select` 只对 active 归档槽做基数选择（非活跃槽的掩码先清零），并用 exact
掩码把 `select_rows` 变成 `keep_pages * 16` 行的 compact 域。8K prompt（窗口 32K，archive 尚
未发生淘汰）下 pass 1 的成本从整块 `6144 pages` 行打分归零。

**能力池 pass 2**：prompt chunk 是 eager 的，宿主能准确知道本 call 可读的页：
`active_ring = min(ring_pages, used)` 加上 `held` 且在 recall pool 中的归档槽。默认 `auto`
在 budget/recall 32768、archive 393216 时 shortlist 保留 1672 页，而 active 页最多约 1056 页，
所以短名单实际上不需要丢页。新增 `qsa_indexer_pool_active_mask` 直接把这些 active 页标进掩码，
`select_rows` 以它们为 compact 域：即使 `--kvmem-page-shortlist off` 也不再写满
`(ring + archive capacity) * tokens` 的 keys 矩阵（无损压缩，行顺序与完整域一致）。
`qsa_pool_page_score_kernel` 同时改成每个 CTA 批量 8 个 query、每 warp 4 个 page key 常驻寄存器、
每页每批只做一次 `atomicMax`（保留旧的 1/8 原子数、1/8 page-key 读次数），供固定 N 短名单仍
需要排序时使用。

**实测**（Qwen4-35B-A3B IQ3_S，rk4v4，8K prompt，budget/recall 32768，archive 393216，
DFlash2 3 drafts，max-new 32，输出 SHA 与优化前一致 152B8A74BB41E837，MTP 40.5%）：

| 配置 | 预填 (tok/s) | 解码 (tok/s) | expert slots |
|---|---:|---:|---:|
| full，shortlist auto（优化前） | 1.99k | 89.7 | 7080 |
| slim，shortlist auto（优化前） | 1.99k | 79.5 | 6600 |
| **full，auto（优化后，2 轮 ABBA）** | **2.37k** | **99.1** | 7080 |
| **slim，auto（优化后，2 轮 ABBA）** | **2.37–2.38k** | **97.7–98.1** | 7080 |
| full，off（优化后，单次） | 2.37k | 98.5 | 7120 |
| slim，off（优化后，单次） | 2.37k | 97.3 | 7080 |

65K prompt（max-new 8）下 full/slim、auto/off 全部输出同 SHA `6DEF158B5BF894FB`，预填约
2.26–2.27k（优化前 off 为 1.70k）；32K/128K needle（rk4v4，full/slim auto）均返回 `739155`，
且 full 与 slim 输出逐字节一致（MTP 接受率 55.6% / 57.1%）。

### 12.43 slim 主机专家缓存的安全 lend/admit 与异步交换（2026-12-22）

- **slim auto 启动份额**：首轮 slots 从可用预算的 1/2 提到 19/20（95%）。rk4v4 的首轮 pinned
  host_pages 峰值 8589.7→5009.4 MiB（−41.7%），最终 slots 6600 与最终 host_pages 4675.2 MiB
  不变；bf16p 峰值 8876.2→5582.2 MiB、最终 6080 slots 不变；97% 在 bf16p 丢 40 slots，故用 95%。
- **每层一个 pinned spare cell**：首轮 `HostPages` 为每层多留一个 cell，grow 后保留
  `new_cells + 1`。durable victim 先 D2H 到 spare（成为 victim 新 home），incoming 再 H2D 到
  slot，incoming 原 cell 成为下一个 spare；去掉 D2D exchange buffer 拷贝。已有 host cell 的
  victim（lent/backed）直接切表，不复制。
- **恢复 slim lend/admit**：prefill slot pools 借给缓存作 decode 的额外 slots（6600→7080，
  与 full 相同）；lent 槽专家始终保留 host cell，reclaim 只切回 host 指针（无同步写回）。
  `admit`/`admit_free` 对 slim 开放，但 incoming 必须有 host cell、victim 必须已有 host cell
  （否则退回 staging，不在 miss 服务线程里做 D2H）；`hand_over` 对 slim 生效。
- **异步交换与 drift 门控**：free-slot/backed swap 的 H2D 在 side stream 上与下一轮 forward
  重叠，表在下次 adapt land 后按 compute stream 顺序上传（host adapt 2.3→0.18 ms/次）；swap
  只对连续 ≥2 个 decode pass 被路由为 miss、且 tier 预测 gain ≥ min_gain（1.5×victim+2）的
  候选入队。无 host cell 的 durable victim 也先只把 D2H 发到 side stream（victim 当轮仍在 slot
  服务、不切表），下一 adapt 查询 event 后完成 victim→spare、incoming H2D→slot 的第二步；
  incoming 的旧 cell 在其 H2D 落地时释放为下一个 spare。这样 D2H 真正与下一轮 forward 重叠，
  且不依赖在 CUDA Graph 中插入逐层 wait。slim decode 8K 从 79.5→97.7–98.5 tok/s（full
  99.1–99.6 的 ABBA 区间内，差距约 0.6%），与 full 的输出 SHA、MTP 接受率、slots 完全一致；
  128-token 输出 SHA `570519A127A4285B` 与 full 一致；65K/128K ablation 见上。固定小 N
  短名单回退路径现在也把 active ring 前缀与 held 归档槽两段传给 `qsa_page_keep_kernel`
  （只对这些 active 页做 radix select；固定 64 页输出 `137C84A3A02C0DDE` 与改动前一致）。
  按层非均匀 slots 经有界熵权重实测无收益（slots 还因字节对齐少了 3/21），保持均匀分配。

### 12.44 Volta hyper-connection 宽 GEMM 改走 FP16 tensor core（2026-12-22）

在 Qwen4-35B-A3B 的 V100 基线上，8K full auto 的一次推理 GPU kernel 合计 3.16s，其中
`magma_sgemmEx_kernel<float, __nv_bfloat16, float>` 占 734.6ms / 811 次：主要是每层两条
hyper-connection 宽读链的 down `[lowrank, width]×[width, T]` 与 up `[width, lowrank]×[lowrank, T]`
（另有 160 次 router logits）。V100 没有 BF16 tensor core，这条 `CUDA_R_16BF` cuBLAS 路线落到
SIMT；而 `sm70` 构建的既有 dense GEMM 已证明 BF16→FP16 饱和转换 + FP16 tensor core
（FP32 累加）的可用性。现在 `hyper_connection.cu` 在 Volta 的宽路径（`tokens > 8`）把
normalized 激活、Q8_0 解码后的 BF16 权重与 low-rank 激活转为 FP16（每列记录是否超过
65504），调用 `sm70::gemm` 的 cuBLAS FP16 tensor-core GEMM；`hc_low_kernel` / `hc_mix_kernel`
在对应权重行或激活列带饱和标记时，从原始 BF16 操作数计算
`sum(w_bf16*x_bf16 - w_fp16*x_fp16)` 并加回 FP32 结果，保持 BF16 的数值范围。inject 4 行仍走
原 FP32 GEMV。`NINFER_HC_FP16=0` 可切回旧 BF16 cuBLAS 路线做 A/B。

**实测（同构建，`perf-run/goal2/ab_r1.ps1`，rk4v4，8K prompt，full auto，DFlash2 3 drafts）**：

- 32-token ABBA（B/A/A/B/A/B 交替，3 跑/臂）：prefill 2.37/2.37/2.38k → 2.76/2.78/2.76k
  （均值 2.373→2.767k，**+16.6%**）；profile 中 `magma` 从 734.6ms 降至 51.4ms（只剩 router），
  新增 FP16 tensor GEMM/转换共约 147ms，净省约 536ms。输出 SHA 由 `152B8A74BB41E837` 变为
  `4DB35FCF8B44DD8A`（文本近义措辞不同），MTP 接受 40.5%→35.6%（14→15 rounds），decode
  均值 98.8→92.2 tok/s（−6.7%）；同一 workload 的 wall 仍从约 25.6s 降到 24.8s。
- 128-token ABBA（2 跑/臂）：prefill 2.39/2.37k→2.77/2.77k，decode 101.1/103.4→101.1/101.5
  （均值 102.3→101.3，−0.9%，在短语轨迹与噪声量级），MTP 41.5→40.1%，输出 SHA 均
  各自确定（base `570519A127A4285B`，新 `B690E55C90693E45`）。未观测到 decode 内核回退：
  宽路径仅 `tokens>8`，单 token decode 仍走原 narrow 内核。
- 65K prompt、max-new 8（同一 prompt，单次对照）：base 2.26k/50.8、MTP 6.7%、SHA
  `6DEF158B5BF894FB`；新路线 2.60k/79.7、MTP 44.4%、SHA `FC31CA3123B87922`。

**验收**：`ninfer_hyper_connection_test` 通过（三种隐藏几何、BF16/Q8_0、T=1..300、graph
replay、以及 >65504 的归一化激活/权重饱和组合用例）；`NINFER_HC_FP16=0` 与默认路径在
同一测试均通过。遗留：32-token 短输出的贪心文本与 MTP 接受率变化需在后续集成中按 Op
oracle/质量门评估；GPU 实测只跑了 V100 sm70，其他平台继续走原 BF16 cuBLAS 路径。

### 12.45 active-page 紧凑行域扩到 verify/decode 图 + 并行 map 尾填充（2026-12-22）

§12.42 的 active-page 紧凑域原先只服务 eager prompt chunk；verify（`graph_body`、token 数
小于 64）与单 token decode 仍按 `900 多页` 能力池的完整持有域（8K 档
`(544 + 6144) × 16 = 107008` 行）建 keys 并做 score/select。即使归档几乎为空，每层仍对
107008 行打分选择。本轮改动：

- `qsa_indexer_pool_active_mask` 新增设备 `first_position` + 固定 `tokens` 的重载
  （`qsa_pool_active_mask_tokens_kernel`）：内核自行计算已写 ring 前缀
  `min(ring_pages, ceil((first+tokens)/64))`、窗口归档边界，再标记 `block_table` 指向
  recall pool 的 held archive 页。整个 mask 可被 CUDA Graph 捕获，重放时随设备位置增长；
  `NINFER_ACTIVE_COMPACT=0` 回退旧路径。
- `executor.cpp::qsa_part`：对 verify/decode（含图捕获的首跑与重放）使用固定 compact 容量
  `(ring_pages + pool_pages) × 16`（8K 档 16896 行，约为全域的 1/6.3）；无短名单语义
  （不丢活跃页），映射尾部由 `qsa_shortlist_map_kernel` 写 -1。eager 小 token 路径复用原
  host 精确 active mask。
- `qsa_shortlist_map_kernel`：尾部 `-1` 填充原先由 thread 0 串行写最多上万 int（decode
  每次 84µs，287 次 24.2ms）；改为 512 线程并行填充后 avg 22.1µs，总耗时 6.35ms；再把
  thread 0 的 512 项串行前缀改为 warp scan，avg 7.81µs、总耗时 2.24ms。
  该内核也服务 prompt shortlist。
- `qsa_indexer_select_workspace_bytes` 给 compact map 预留 worst-case 一个 I32 row map
  （capacity 项），避免一个 query 的紧凑选择在 keys + row_map 峰值上超预算。

**实测（同一构建，8K prompt、rk4v4、full host、auto shortlist、DFlash2 3 drafts）**：

| 场景 | base decode (tok/s) | compact decode (tok/s) | 变化 | 输出 |
|---|---:|---:|---:|---|
| 8K，32-token ABBA 3 跑/臂（并行尾填充） | 91.6 / 91.9 / 91.9（均 91.8） | 96.1 / 94.7 / 95.5（均 95.43） | **+3.96%** | 均 `4DB35FCF8B44DD8A` |
| 8K，32-token ABBA 2 跑/臂（再加 warp scan） | 92.1 / 91.8（均 91.95） | 95.9 / 96.3（均 96.10） | **+4.51%** | 均 `4DB35FCF8B44DD8A` |
| 8K，128-token 2 跑/臂 | 102.5 / 102.7（均 102.6） | 107.0 / 107.3（均 107.15） | **+4.4%** | 均 `B690E55C90693E45` |
| 8K，`--spec none` 2 跑/臂 | 70.0 / 69.9（均 69.95） | 71.9 / 71.6（均 71.75） | **+2.6%** | 均 `4DB35FCF8B44DD8A` |
| 65K prompt，max-new 8，单次对照 | 84.7 | 87.6 | +3.4% | 均 `FC31CA3123B87922` |

Prefill 不变（2.76–2.78k）；`NINFER_VERIFY_GRAPH=0` eager verify 冒烟相同输出
`4DB35FCF8B44DD8A`。node profile：decode `qsa_score_kernel` 35.8→13.38ms（280 次），
`qsa_split_select_kernel` 17.06→10.66ms，新增 `qsa_pool_active_mask_tokens_kernel` 0.72ms、
map 6.35→2.24ms（avg 7.81µs）、unmap 1.03ms，净省约 25ms/32-token 轮。

**验收**：`ninfer_qsa_indexer_test` 新增 `active_compact_case`：固定 56 页（ring 24、recall
pool 12、archive 32）规模，验证图重放 8 个位置（含 ring 未满/回绕、archive 空/部分/满）下
设备 mask 逐页等于 host 期望，且 compact 与全域 selected/counts 逐值相同；全套
`PASS qsa_indexer`。`ninfer_kv_window_test` 与 `ninfer_hyper_connection_test` 通过。
**仍未处理**：captured pass1 的 `archive_held/boundary` 仍按捕获时 host 位置快照（见本节
调研记录），当图首次捕获后很久才发生首次归档时需重捕获或改为设备侧范围；本轮 compact
只处理 pass2 的活跃页行域，长解码跨窗口回归留待后续。

### 12.46 负面实验：MoE 宽 down 写入固定点 epilogue 的原子融合（2026-12-22）

针对 §12.45 profile 中 prefill 的 `accumulate_fixed_kernel` 56.4ms（268 次）与 down FP32
plane 的写回/再读，尝试在 `ggml_bridge_sm70.cuh::moe_matrix_kernel` 的输出循环直接
`atomicAdd` 写入 2^-32 固定点和（`fixed_product(__fmul_rn(acc, factor), pair_weights[pair])`），
跳过 down plane 与 `accumulate_fixed_kernel`。该融合在数学上逐位一致：每个 pair 的 FP32 乘积与
`fixed_product` 相同，模 2^64 加法可交换/结合；`ninfer_moe_experts_gguf_test` 全部通过
（含 3,300/4,125-token wide calls 与 expert-parallel/shared 对照，输出零字节差异）。

但 V100 实测为负，已完整回退（API/实现均删除，源码不留开关）：

- 同构建 ABBA（2 轮，8K full auto）：base prefill `2.75k/2.75k`，融合 `2.72k/2.75k`
  （无提升，均值略低）；decode 均约 95.5–95.7 不变，输出 SHA 均 `4DB35FCF8B44DD8A`。
- node profile：融合后 `moe_matrix_kernel<IQ3_S,64>` 从基线 469.7ms（355 次）升至
  518.3ms（355 次）；`moe_matrix<Q8_0,64>` 103.8→136.8ms；虽然消掉 56.4ms
  `accumulate_fixed_kernel`，矩阵主体的 64-bit 原子争用（同 token 的 8 个专家 CTA 写同一
  fixed 行）使总时间反而增加约 100ms（两次 profile 的启动/预填窗口总计 2.26s→2.52s）。
  结论：该形状/卡上保留“写 plane + 非原子累加”的旧路径更优，不将原子融合作为默认。

### 12.47 captured pass 1 的归档边界设备化（2026-12-22）

§12.45 末留下的正确性缺口：verify/decode 图捕获时 pass 1 的 `boundary`/`archive_held`/
`keep_pages` 来自捕获时 host 位置快照，图重放后归档槽增长/换页而参数不变。本轮补上：

- `qsa_indexer_page_select` 增加 `live_boundary`（缺省 false）与 `live_min_keep` 参数；激活时
  使用新 `qsa_page_score_tokens_kernel` 在设备上从 `first_position`、固定 `tokens` 和
  `KvWindow` 推导 `used -> boundary`，只对 `KvArchive::absolute_page(slot,boundary) >= 0`
  的槽打分；`qsa_page_keep_kernel` 增加 `active_only` 分支，动态有效页数 `held` 下按与 host
  相同的 `min(held, max(64, held/4))` 选择（有效页不足时直接标记全部有效页），精确 mask 的
  平局顺序仍按槽号；compact 容量取 host 固定的 `coarse_keep_pages(archive capacity)`，
  映射尾部由既有并行/warp-scan `qsa_shortlist_map_kernel` 填 -1。
- `executor.cpp::qsa_part`：图体 pass 1 使用 `live_boundary=true`、固定 worst-case keep；
  未捕获的 eager pass 1 保持原 host boundary 与动态 keep。归档没有 coarse page keys 时
  原 race-free 全归档 `select_rows` 路径继续工作（其 score kernel 早已从设备位置算 gate）。
- 验证：`ninfer_qsa_indexer_test` 新增 `live_page_select_case`（1024 页 archive，6 个设备位置
  从 held=0、held<64、held>256 到满环回绕，图重放），live mask 在动态 keep 下与 host-boundary
  mask 逐字节一致，held<keep 时等于全部 held 页；全套 `PASS qsa_indexer`。
- 真机 4K window smoke（budget/recall 4096、archive 32768、8K prompt、32-token、full auto）：
  正常完成 prefill 2.78k / decode 103.8 tok/s、slots 7800、SHA `2B89A57B46726E05`，覆盖
  了 archive 非空且 pass 1 已进入 verify graph 的路径。默认 8K benchmark（窗口 32K，
  archive 仍空、pass1 被 gate）prefill/decode 不变。

### 12.48 负面实验：HC norm 直接写 FP16 操作数（2026-12-22）

§12.44 的 Volta HC 宽路径每层每块都要把 `normalized_bf16` 再经一个 `convert_activation`
kernel 转成 FP16，并 memset 每 token 饱和标志。尝试把该转换并进 `hc_norm_kernel`：norm
写 BF16 的同时用 `bf16x2_to_f16x2` 写 FP16、在超出 FP16 范围时 `atomicOr` token 标志，省掉
独立转换 kernel。结果位/数值测试（`ninfer_hyper_connection_test`，含极端饱和）通过，输出 SHA
与基线一致，但 V100 ABBA 2 跑/臂（同构建，`NINFER_HC_NORM_FP16=0/1`）无收益：
base prefill `2.77k/2.77k`、fused `2.77k/2.75k`；decode base `96.4/96.4`、fused `95.9/95.8`
（都在噪声内且略低）。原因是 norm kernel 本已写 FP32+BF16，多写 FP16 与转换指令使单
kernel 变重，省掉的转换 kernel 本来就是带宽受限、可与前后工作衔接的短 kernel。
已完整回退该融合与 A/B 开关，保留原 norm + 独立转换路径。

### 12.49 短多 token QSA append 的 pool+tail+写尾分离融合（2026-12-22）

verify 宽度（2–8 token）此前每个 QSA 层先 D2D 拷贝 committed `state.tail` 到
`rank.tail_scratch`，再启动 `qsa_pool_kernel` 与 `qsa_tail_kernel` 两个 CTA 完成建池与写新 tail。
本轮：

- `qsa_indexer_append` 增加可选 `tail_out`：输入 committed `tail` 与输出 tail 可以是不同设备
  缓冲。短调用（1–8 token）改由一个 `qsa_pool_tail_multi_kernel` CTA 完成：先（需要时）把旧
  tail 逐槽拷到 `tail_out`，依次完成本次至多两个完整 block 的 mean/norm/RoPE 入池，再按
  incomplete block 语义写新 raw keys；1-token 的既有融合 kernel 也扩展为支持分离 in/out。
  `tokens>8` 的 prompt 路径保持原 pool+tail 两 kernel（`tail_out` 不同时补一次拷贝）。
- `executor.cpp::target_inputs` 去掉 verify 的 tail D2D 拷贝；`qsa_part` 在 verifying 时把
  committed `state.tail` 直接作为输入、`rank.tail_scratch` 作为输出传入 append。非 verify 仍
  原地更新 `state.tail`。
- A/B：`NINFER_QSA_APPEND_FUSED=0` 回退为一个 D2D 拷贝 + 两个旧 kernel。
- 验收：`ninfer_qsa_indexer_test` 新增 `small_append_case`：按 `{3,5,4,2,8,3,3}` 分块从分离
  tail 输入/输出累计 28 个 position，每个 chunk 后 tail 与 oracle 逐 float 相同、最终 7 个
  pooled block key 对 FP64 oracle 在 `{2e-5,2e-5}` 内；默认与 `NINFER_QSA_APPEND_FUSED=0`
  均 `PASS qsa_indexer`。
- 8K 32-token ABBA（2 跑/臂）：base decode `96.3/96.0`（均 96.15）→ fused `97.1/97.5`
  （均 **97.30**，**+1.20%**）；prefill 均约 `2.77k`，两臂输出 SHA 均
  `4DB35FCF8B44DD8A`。

### 12.50 GDN verify 的 qkv projection 直写 replay record（2026-12-22）

verify 的 GDN 层此前先把 qkv projection 写入通用 `rank.a` plane，再用一次 D2D
`cudaMemcpyAsync` 拷到 `rank.records` 的该层 replay conv 行，然后才做 causal conv/replay record。
本轮在单 part、无 loop adapter、非 branch capture 的 verify 路径上：

- `run_mixer` 取得本层 `rank.records->layer(gdn_local[i], verified.size(),
  active_verify_width)` 的 conv 行 slice（布局为连续 `[qkv.rows, n]` BF16），作为
  `qkv_destination` 传给 `gdn_project`；所有 projection 分支（含 side a/b、GGUF 分组）都直接
  写该目标，不再写 `p.qkv`。
- `gdn_part` 增加 `qkv_recorded` 标志：为真时直接用 `record->conv` 作为 `qkv` 输入做
  causal conv / replay record，跳过 D2D 拷贝；其余多 part、loop update 等路径保持旧复制。
- 数值语义不变：写入的 BF16 projection 值、record conv 内容和后续 causal conv 输入逐位相同，
  只是去掉中间 staging 写回与拷贝。8K 32-token 实际输出 SHA 仍为 `4DB35FCF8B44DD8A`，
  `ninfer_qsa_indexer_test`、`ninfer_hyper_connection_test`、`ninfer_kv_window_test` 均通过。
- node profile 结构证据（与 §12.49 融合合并后同一 8K max-new32 run）：graph-internal
  memcpy rows 从 `880` 降到 `120`；1536-byte tail copy `233→0`；GDN record 大小的
  49152/65536-byte copies `155/224 → 1/38`。单次 8K 复测 prefill `2.76k`、decode `96.7 tok/s`。

### 12.51 QSA 紧凑尾域的空 part/CTA 跳过（2026-12-22）

§12.45 的固定 compact 行域（8K 档 16896 行）只有前面约 2 千行是当前 active ring 页，后面是
`row_map == -1` 的不可读尾域。score/select 原先仍对整段固定行数工作：

- `qsa_split_select_kernel` 增加 `row_map` 参数：某 part 起始行 `row_map[lo] < 0` 时跳过
  该 part 的 keys 读取与 radix；part 内尾域在 staging 时直接写 `kUnreadable`，不读 keys；
  `part_any` 在并行 staging 时聚合，若整 part 无可读 key 则跳过 radix 仍照常做完成计数。
  最终合并只统计 active parts（`row_map[p*4096]>=0` 的前缀），避免对空 candidate 行做 radix。
- `qsa_score_kernel`：对 split 路线的 compact 调用（`row_map != null, gridDim.y<64,
  capacity>4096`），若 CTA 起始 `row_map[b0]<0` 直接返回，不再为整段不可读尾域
  normalize query / 写 kUnreadable keys；split select 已改为按 row_map 处理尾域，不依赖这些 keys。
- 非 compact、compact 但未 split（rows<=4096）的路径保持原样。
- 验证：`ninfer_qsa_indexer_test` 在默认与 env0 路径均 PASS；8K 实际输出 SHA 仍
  `4DB35FCF8B44DD8A`。node profile（同 8K max-new32）：`qsa_score_kernel`
  `13.44ms → 11.34ms`（280 次，avg 48.0→40.5µs，median 17.4→10.8µs）；
  `qsa_split_select_kernel` 在同次优化前 `10.66ms → 9.87ms → 8.87ms`（280 次，
  avg38.1→31.7µs）；单次 8K 复测 prefill`2.75k`、decode**98.0 tok/s**（此前同构建单次约
  96.6–97.3，profile 合计再省约 3.9ms/32-token）。
- 后续再收紧（同轮）：split-select 用 `row_map` 单调性在 thread 0 二分出精确活跃行数
  `active_rows`（8K 约 2 千而非固定 16896），活跃 part 的 staging/radix 只处理
  `live_length=min(part length, active_rows-lo)`；最终候选数按精确 active_rows 计算；
  当最终候选行数 <=512 时用一次并行 `radix_select_compact` 直接输出（避免 thread0 串行
  emit；该实现曾短暂出现 105µs 尾巴，已改为并行）。profile `qsa_split_select_kernel`
  `8.87ms → 6.71ms`（280 次，avg31.7→24.0µs，median28.2→23.7µs）；8K SHA 仍
  `4DB35FCF8B44DD8A`，单次 prefill2.78k/decode96.5。

### 12.52 取舍实验：shared expert 宽 T 走 dense dequant-once（默认开；NINFER_SHARED_DENSE=0 回退）

在 §12.47 对 shared expert（Q8_0，宽度512）宽 T 重复解码权重的分析上，尝试让 Volta 宽调用
（tokens>64、全宽或部分宽度 shared bank）走 `gguf_swiglu` + `gguf_project` 的 dense
dequant-once 路线，再把 down FP32 平面按 `fixed_product` 折回固定点和；新增了
`GgufExpertTable::single`（单 expert 原始数据指针）、workspace 估算与 `accumulate_shared_dense_kernel`。
所有 MoE oracle、单测、whole-vs-halves bitwise、partial shared-width 组合均能通过（后者仅
2e-4 容差内的一例 0.0001002，属不同宽度 FP16 GEMM 累加顺序差）；wide_call T200 对半调用逐位一致。

**true-model 128-token 预测接受率显著下降；最早按用户要求保留为 opt-in 默认关，2026-12-22 晚结合
PPL/needle 质量结果后用户确认改为默认开启（`NINFER_SHARED_DENSE=0` 可回退）：**

- 8K 32-token ABBA（`NINFER_SHARED_DENSE=0/1`）：prefill base `2.77/2.76k` → dense
  `2.82/2.83k`（均 2.765→2.825k，**+2.17%**）；decode base 约 97.2 → 97.9（同短语）。
- 8K 128-token：dense prefill `2.86k` 但 decode 仅 **94.5 tok/s**、MTP 接受率 34.0%、
  fallback 24、SHA `CDE257A4396FE1D4`；关掉 dense 后 prefill `2.75k`、decode **108.7 tok/s**、
MTP 40.1%、fallback 8、SHA `B690E55C90693E45`。prefill 省的约 3% 被 decode ~13% 的轨迹回退
完全抵消，故 dense shared 不做默认路线。其根因是 FP16 GEMM 累加顺序差异会改变贪心/MTP 轨迹。

**保留方式（2026-12-22 用户最终确认）**：默认开启；未设置或 `NINFER_SHARED_DENSE=1` 时启用，
`NINFER_SHARED_DENSE=0` 显式回退原 MoE matrix 路径（及其原输出）。
`shared_dense_enabled()` 每次进程读取该环境变量，开关同时控制 `moe_experts_gguf_add` /
`moe_experts_gguf_shared` 的宽 T（`tokens>=65`、Volta/`sm70::takes`、全宽或部分 shared-width、
Q8_0、`device_resident`、无 `expert_scales`）分支和 workspace 估算；`=0` 走原 MoE
matrix 路径（workspace 估算也不增加 dense 预算）。验证（最终构建）：

- `ninfer_moe_experts_gguf_test` 默认（dense）与 `NINFER_SHARED_DENSE=1` 均 PASS；新增
  `a3b q8 shared dense` wide_call T200=2×100 逐位一致；partial shared-width 组合在 dense
  默认/`=1` 时 2e-4 容差，`=0` 时仍为原 1e-4。
- 8K full auto 32-token：`NINFER_SHARED_DENSE=0` prefill **2.77k**、decode **96.8**、
  SHA `4DB35FCF8B44DD8A`、MTP 9,6,1；默认（dense 开，等同 `=1`）prefill **2.83k**、decode **98.0**、
  SHA `50426FC5E0FA3E72`、MTP 10,5,1。默认现在输出 dense 路线，`=0` 恢复原基线输出。
- 本路径新增 `GgufExpertTable::single`、workspace 估算、`shared_dense_weight`、
`accumulate_shared_dense_kernel`、`run_shared_dense`；`NINFER_SHARED_DENSE=0` 保留旧路径行为。

#### 12.52.1 真实模型质量与多长度性能评测（2026-12-22）

对保留的 opt-in dense 路线做真实模型评测（GSQ-RCO-IQ3_S-DFlash2 模型、V100、rk4v4、KVMem）：

- **needle in a haystack（质量）**：本地补丁探针 `perf-run/goal2/kvmem_needle_probe_dense.py`
  （给原 `tools/kvmem_needle_probe.py` 补 `--kvmem`、去掉超过 `--max-context` 的 archive），
  固定 seed、on/off 各跑 8 个 cell（8192/4096、32768/4096+16384、131072/16384 × depth
  0.5/0.9）：**所有 cell 的命中判定与答案文本完全一致**。HIT 代码如 294634/994546/
  970419/618435/403807/357011 在两臂逐字相同；behind 过大的 depth0.5 cell 在两臂都 TRUNC
  且开头文本相同。prefill on 略高（8K 3.06→3.15k、32K 3.10→3.18k、128K 3.12→3.20k），
  无检索质量退化证据。原始 JSON 在 `perf-run/goal2/r13_needle_{off,on}_*.json`。
- **多长度性能 ABBA（8K prompt、full:auto、dflash2，base=off / new=on）**：
  - 32-token：prefill base `2.75/2.77k` → on `2.83/2.83k`（**+2.6%**）；decode base
    `98.1/96.5` → on `97.3/98.3`（噪声内）；MTP 均 35.6%，SHA 按臂一致。
  - 128-token：prefill base `2.75/2.75k` → on `2.84/2.86k`（**+3.6%**）；但 decode base
    `106.1/109.2` → on `94.9/96.8`（**约 −12%**），MTP 接受率 `40.1% → 34.0%`，
    SHA `B690E55C… → CDE257A4…`。
  - 8-token：prefill base `2.77/2.76k` → on `2.84/2.83k`（+2.6%）；decode base
    `54.0/55.3` → on `62.8/63.8`（**+17%**），MTP `6.7% → 13.3%`，**SHA 全臂一致**
    `C94313B6…`。这是 MTP 接受率可升可降的直接证据：8-token 轨迹未变而接受率上升，
    128-token 轨迹变化导致接受率下降。
  - 65K max-new8 smoke：on prefill `2.84k`/decode `61.7`/MTP 13.3%，off `2.78k`/`56.5`/6.7%。
  ABBA 原始 TSV：`perf-run/goal2/r13_dense_ab{8,32,128}.tsv`。
- **PPL**：当时 `ninfer-perplexity` 因 stale app object 启动崩溃，未取得数值；后续已定位
  `apps/perplexity/main.cpp.obj` 为 12/18 旧 ABI/旧 build-id `f0a38952b` 对象，强制重编
  后运行正常，并补测 PPL（见 §12.58）；dense on 的 PPL 略低于 off，无质量退化证据。
- **结论**：dense 路线不降低 needle/长上下文检索质量，prefill 稳定 +2~4%；decode 与 MTP
  依输出轨迹可升可降（8/32-token 不受损或上升，128-token 明显下降）。质量证据支持默认开
  （PPL 略低/持平、needle 一致）；如长生成对 MTP decode 敏感，可用 `NINFER_SHARED_DENSE=0`
  回退并恢复原输出轨迹。

### 12.58 serve/perplexity 启动崩溃根因与 shared dense PPL 质量评测（2026-12-22）

**启动崩溃根因（stale object / 旧 ABI，而非 Qwen4 kernel 或 runtime bug）**：

- 早先 `ninfer-perplexity` 启动只打印 `CUDA 12 backend` / `build f0a38952b` 后在引擎构造期以
  `0xC0000005`（异常地址 `0x2`）崩溃；`ninfer-serve` 同一时期也以相同异常崩溃，而
  `ninfer.exe` CLI 正常。`--kvmem-capabilities`、launcher `--version` 等未进入模型加载的
  路径也不崩溃，minidump 的栈只有极短片段。
- 定位到 `build/apps/CMakeFiles/ninfer_app_perplexity.dir/perplexity/main.cpp.obj` 的时间戳为
  **2026-12-18 14:44**，其中冻结的 `NINFER_BUILD_ID` 为旧值 `f0a38952b`；当前运行时/CLI
  的 build-id 是 `cc51dcf0a-dirty`。该 object 在多次增量构建（含头文件/运行库更新）中
  未被重编，导致旧 ABI/旧 build-id 与当前 `ninfer_runtime` 静态库混链。`ninfer-serve` 的
  `apps/serve/main.cpp.obj` 也是同类 stale object（在加入调试打印强制重编后 serve 矩阵即可
  运行；调试打印随后已移除）。因此不是模型/GPU/kernel 的问题，也不是 launcher 与 DLL
  的 build-id 检查失败（该检查是显式错误文本，而非访问冲突）。
- 修复：删除 stale 的 `main.cpp.obj` 并重编 `ninfer_runtime` + `ninfer-perplexity`
  （新 object 时间戳 2026-12-22 19:03，build-id 与运行时一致），`ninfer-perplexity` 立即正常；
  `ninfer-serve` 在强制重编其 app object 后也正常。建议：切换源码/头文件或看到
  0xC0000005@0x2 时执行 clean rebuild（至少删 `build/apps/CMakeFiles/ninfer_app_{perplexity,serve}.dir` 的 .obj）。

**PPL 对照（`NINFER_SHARED_DENSE=0` vs `=1`，同一模型/参数逐项固定）**：

固定 `--kv-dtype rk4v4 --expert-residency host --expert-profile
configs/qwen4-35b-a3b-v100-16g.route-profile --ngram-table ...`；模型为
`Qwen4-35B-A3B-OS-Software-Heretic-V2-GSQ-RCO-IQ3_S-DFlash2-Q8_0-Vision-NInfer-v3`
（Qwen4-35B-A3B 35B）。PPL 越低越好：

| corpus / 协议 | dense off (0) | dense on (1) | on−off | 相对 |
|---|---:|---:|---:|---:|
| heldout arxiv-00, ctx2048/stride1024（65017 scored tok） | 7.295151 | 7.292736 | −0.002415 | −0.033% |
| heldout wikipedia_zh-00, ctx2048/stride1024（65476 tok） | 11.656021 | 11.645590 | −0.010431 | −0.090% |
| wikitext_40k, ctx4096/stride2048（9214 tok） | 6.807229 | 6.785943 | −0.021286 | −0.313% |

结论：dense on 在三组真实语料上 PPL 均**略低或持平**（相对 0.03–0.31%），没有质量退化
的数值证据；但差异很小，且 dense 会改变贪心/MTP 输出轨迹（§12.52.1）。因此质量上可视为
近似等价；用户据此确认将 dense 改为默认开启（`NINFER_SHARED_DENSE=0` 回退）。报告 JSON：
`perf-run/goal2/ppl_{arxiv,zh}_{0,1}/report.json` 与 `ppl_wiki4096_{0,1}/report.json`。

### 12.53 保持累加顺序的 shared FP16 预反量化（逐位一致但无收益，已回退，2026-12-22）

在 §12.52 要求“先保持 MoE matrix 累加顺序”的方向上，实现了真正的 order-preserving
dequant-once：

- `gguf::dequantize_rows(Q8_0→__half)` 把 shared gate/up/down（含 full/partial shared-width）
  在 run_bank 中每次投影先反量化到 workspace FP16（2MB 量级），随后
  `moe_matrix_f16_product` 走原有 `sm70::moe_matrix_kernel` 的同一 grid/warp/quadpair 映射、
  同一 kStep=128 的 slice 顺序、同一 `mma884` 顺序；仅把每 slice 的 `Decoder<Q8_0>` +
  `slice_value→half2_word` 换成从预反量化 FP16 行读两个 `uint32` 的 A-fragment（`flat_weights`）。
- 因为 FP16 权重值由同一 `slice_value` 按相同 pair 舍入，A/B fragment 与累加顺序逐位相同，
  属精确语义等价而非近似。新增 `GgufExpertTable::single` 单 expert 指针、workspace 估算、
  `NINFER_SHARED_F16=0` 回退开关与 MoE 单测。
- 验证：8K full auto 32-token on/off 输出 SHA 均 `4DB35FCF8B44DD8A`（逐位保持）；
  `ninfer_moe_experts_gguf_test` 全通过（含 whole-vs-halves 与 partial shared-width）。
- **性能结论：无收益，已完整回退。** 同 8K max-new32 profile（280? 全模型）：
  `slice_dequantize_kernel<GGML_Q8_0,__half>` 从 `48 次 /2.03ms` 增至
  `519 次 /6.44ms`（+4.41ms 额外反量化开销）；而 `moe_matrix_kernel<Q8_0,64>` 471 次
  `121.7ms→122.3ms`（FP16 读带宽翻倍抵消了 decode 指令消除，MMA 计算顺序不变故算力上限
  不变）。单次 8K on/off：prefill `2.76k vs 2.77k`、decode `95.2 vs 97.9`（运行波动，
  但 profile 已证明净增加约 4.4ms/prompt）。结论：保持 m8n8k4 累加顺序时，shared 宽 T
  的 m8n8k4 MMA 计算量本身是主成本，预反量化不能减少这部分；下一步应转向原生 Volta
  sparse attention/GDN tile，或寻找可减少 MMA/访存的等价分块，而不是再做同一顺序的预反量化。

### 12.54 Volta sparse attention 原生 tile 的路线勘察（2026-12-22）

在 `sparse_attention.cu` 确认：`tensor_cores_faster` 对 `DeviceTier::Volta` 的所有 Group/Storage
都返回 false（注释明确Volta模拟m16n8k16），因此 Qwen4 Group8、rk4v4 的**推理 prefill**
走 `sparse_attention_kernel<8,false,RotatedInt8KeyInt4ValueGroup64,Shift>`：

- 每 CTA 一个 `(query token, KV head)`，`Group=8` 个 warp 各一个 query head；
  K/V 每个32-key tile由全 CTA 从 rk4v4 页解码到 FP16 共享内存（`kTile=32`，`kRowStride=258`）。
- 每个 lane 负责一个 key：对256维以 `half2→float2` + FP32 FMA 串行点积；PV 值循环为
  32 keys×4 half2 pairs，每 lane 8 个 FP32 累加器在线 softmax 校正。
- 当前 profile（8K max-new32，r10sel2_prof）：该 prefill kernel 47 次调用合计 **495.3ms**
  （GPU kernel 总时间约14.4%，avg10.5ms/次，max15.4ms）；split decode
  `sparse_attention_kernel<8,true,Storage6>` 270次仅9.7ms，split+merge不是重点。

原生 tile 设计注意：

- 复用 `sm70::mma884` 的 Volta `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32`：一个 warp 的
  该指令实际覆盖32行×8列（四组 quad-pair 共享8列B），`Group=8` 若直接映射仅填8/32行，
  有效利用率低；更适合用 WMMA `16×16×16`（或把多组 query 行打包，但 sparse 各 query
  的 selected 列表/页地址不同，不能共享同一 B tile）。
- 精度：现有 rk4v4 staging 的 K/V 已为 FP16，但 rotated query 与 softmax P 为 FP32。
  FP16 TC 需沿现有 TC 路径的 **two-part**（high + low×2^-12）处理 query 与 P，分别累加
  后再合并，并保持在线 softmax max/sum 更新的 FP32 语义；不能简单单part FP16。
- 下一步（Round 3）：先写独立的 `16 query rows ×16 key rows ×256 dim` WMMA(rk4v4 staged
  FP16) 微基准/原型，对 `sparse_attention_kernel` 做 same-input 输出 oracle（不看真模型），
  测 QK+softmax+PV 的微基准和寄存器/共享内存占用；确认命中率与数值后再接入
  `launch_tensor_cores` 的 Volta Group8/rk4v4 分支与图捕获，最后8K ABBA与SHA/MTP轨迹验证。

### 12.55 Volta WMMA sparse attention 独立原型微基准（负结果，2026-12-22）

按 §12.54 写了独立原型 `perf-run/goal2/sparse_wmma_probe.cu`（不接入产品代码）：

- 输入 Q `[queries,8,256]` FP32、连续 FP16 K/V `[N,256]`；WMMA `16×16×16`：
  Group8 填前8行（另8行补零），rotated query 和 softmax P 都用
  high+low×2^-12 两段 FP16；QK 4 warps 各算64维并在 shared 合并 partial；
  在线 softmax 维护 FP32 running max/sum/correction；每16-key tile 用 WMMA 做两段 PV，
  输出 FP32 accumulator 存 shared 做 online rescale/add；最终归一化到 FP32 输出。
- 精度：与同输入 FP32 scalar 在线 softmax 的参考 kernel 对比，
  `qn=32,N=2048`：max abs `5.12e-8`、RMS `5.56e-9`（ref max约0.0168）；
  `qn=256,N=2048`：max abs `5.03e-8`、RMS `5.70e-9`。two-part 数值语义成立。
- 性能（V100 CUDA 12.8，只测算术/staging，不含 rk4v4 page decode；原型 128 threads/CTA、
  shared约76KB、1 CTA/SM；scalar 256 threads/CTA、shared约33KB、可2 CTA/SM）：
  - `qn=32,N=2048`: WMMA `1.079ms` vs scalar `0.672ms`（**1.61× 慢**）；
  - `qn=256,N=2048`: WMMA `4.187ms` vs scalar `2.340ms`（**1.79× 慢**）。
- 归因：Group8 只填 WMMA 16行的一半；4 warps 需要每 tile 做 QK partial 合并、两次 PV、
  shared accumulator rescale/add 和多道同步；shared占用高使 occupancy 1 CTA/SM。
  原型尚未做寄存器 accumulator/单次PV合并，但即使不算额外 rk4v4 解码仍明显落后，
  因此**不把这个 WMMA 路线接入产品**。若后续继续 sparse TC，只有把两个不同 query
  打包填满16行（但 selected/page 地址不同，需 gather 代价评估）或改用减少 shared 同步的
  寄存器软最大 rescale 方案才可能改变结论；本轮不做产品改动。

### 12.56 GDN two-stage 原生 Volta tile 的硬件约束与归因（2026-12-22）

- Profile（同8K r10sel2）：`gated_delta_net::two_stage::chunk_recurrence_kernel<64>` 120次
  合计 **356.9ms**（avg2.97ms，约10.4% GPU kernel时间），`prepare_kernel`27.7ms，GDN卷积
  prefill 21.2ms。recurrence 是主要可归因热点。
- 源码 `two_stage/prepare.cu`、`two_stage/recurrence.cu` 经 `ops/common/mma.cuh` 使用
  `mma_bf16` 与 `mma_tf32_bits`。在 `defined(NINFER_SM70_DEVICE)` 下分别落到
  `pre_sm80::mma_m16n8k16<Bf16Operands/F16Operands>` 与 `pre_sm80::mma_m16n8k8_tf32`：
  按 PTX m16n8 片段布局做 warp shuffle gather，再以 FP32 FMA 精确模拟 BF16/TF32 的语义
  （TF32 用 `bits & 0xffffe000` 截尾；BF16 用 `uint_as_float(bits<<16/&0xffff0000)` 展开）。
- 硬件约束：Volta 唯一可用的原生 warp MMA 是 `mma.sync.aligned.m8n8k4...f16.f16.f32`
  （`sm70::mma884`），**没有原生 BF16 或 TF32 MMA**。若为了使用 m8n8k4 把 BF16/TF32
  操作数转成 FP16，FP16 只有5-bit指数（范围约6e-5..65504，次正规以下归零），会丢失
  BF16/TF32 的指数范围；two-stage 的 state/Delta/概率尺度可能跨此范围，不能作为默认无损替换。
  保持语义只能用 FP32 FMA 模拟，因此不存在“直接换成本机原生 BF16/TF32 tile”的低风险路线。
- 评估结论：本轮不进入 GDN kernel 重写（重写等价于 FP32 模拟层的寄存器/指令重排，风险高且
  预期收益不确定；需要独立精度/ABBA 大工程）。Sparse WMMA 原型已为负、shared order-preserving
  dequant-once 已为负，故本新目标的两条优先路线均已给出可复现的量化结论，不保留未验证改动。

### 12.57 ninfer-serve 的 KV 格式 × shortlist × 驻留模式性能矩阵（2026-12-22）

用 `ninfer-serve` 对 Qwen4-35B-A3B 做性能矩阵，固定 `kvmem-budget=32768`、
`kvmem-archive=393216`、`kvmem-recall=32768`；维度为 shortlist `auto/off` ×
驻留模式 `full/slim` × KV 格式 `bf16p/fp8(nvfp8)/rk8v4/rk4v4/nvfp4`。
每个组合独立启动 serve（避免 prefix cache 影响），8K prompt、`max_tokens=32`、
DFlash2 3 drafts，指标取 serve 日志 `req#1 done` 行（prefill/decode tok/s、MTP）
与 `/stats` 端点（experts slots/hits/routes）。原始 TSV/日志在
`perf-run/serve-matrix/matrix_clean.tsv` 与 `srv_*.{out,err}`。

**full 模式**（bf16p/nvfp8/rk8v4 启动失败，按用户要求忽略）：

| KV | shortlist | prefill tok/s | decode tok/s | MTP 接受 | slots | hits | 命中率 |
|---|---|---:|---:|---:|---:|---:|---:|
| rk4v4 | auto | 2360 | 115.8 | 60.6% | 7000 | 2,212,903 | 85.9% |
| rk4v4 | off | 2340 | 116.4 | 60.6% | 7040 | 2,218,123 | 86.1% |
| nvfp4 | auto | 2330 | 93.8 | 40.5% | 7000 | 2,201,616 | 85.4% |
| nvfp4 | off | 2390 | 98.0 | 40.5% | 7040 | 2,208,937 | 85.7% |

`bf16p` 失败原因是 `cudaMallocHost failed to pin 288 MiB ... cudaErrorMemoryAllocation:
out of memory`（WDDM 下 pinned host 映射到 GPU 地址空间，与 393216 archive 争用；
与 §12.52/配置注释一致）；`nvfp8` 在 full 下启动超时；`rk8v4` 同 bf16p 为 pinning OOM。

**slim 模式**：

| KV | shortlist | prefill tok/s | decode tok/s | MTP 接受 | slots | hits | 命中率 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16p | auto | 1460 | 86.5 | 40.5% | 6480 | 2,519,723 | 97.7% |
| bf16p | off | 1470 | 87.7 | 40.5% | 6560 | 2,523,305 | 97.9% |
| fp8 (nvfp8) | auto | 2268 | 94.4 | 40.5% | 6800 | 2,532,601 | 98.3% |
| fp8 (nvfp8) | off | 2259 | 94.3 | 40.5% | 6800 | 2,532,574 | 98.3% |
| rk8v4 | auto | 2310 | 93.9 | 40.5% | 6880 | 2,535,526 | 98.4% |
| rk8v4 | off | 2340 | 93.7 | 40.5% | 6920 | 2,537,086 | 98.4% |
| rk4v4 | auto | 2370 | 112.4 | 60.6% | 7040 | 2,540,138 | 98.6% |
| rk4v4 | off | 2360 | 115.8 | 60.6% | 7040 | 2,540,125 | 98.6% |
| nvfp4 | auto | 2330 | 93.2 | 40.5% | 7000 | 2,539,942 | 98.5% |
| nvfp4 | off | 2350 | 95.7 | 40.5% | 7000 | 2,539,968 | 98.5% |

说明与结论：

- `nvfp8` 不是 CLI 接受的 dtype 名，有效名是 `fp8`（FP8 E4M3）；以 `fp8` 重跑 slim 两格成功。
- **rk4v4 是唯一 60.6% MTP 接受的格式**（prefill 2.36k，decode 115.8/116.4 full、
  112.4/115.8 slim）；其余格式均为 40.5%，对应输出轨迹不同（rk4v4 的 rotated-k4 表示
  改变了 DFlash2 草稿与 target 的吻合度）。
- slim 的 expert 命中率约 97.7–98.6%，full 约 85.4–86.1%，但 full 的 decode 在 rk4v4
  上略高于 slim（116.4 vs 115.8），差异在噪声内。
- bf16p 的 prefill 明显低（slim 1.46k，比 rk4v4 低约 38%），与其无损 bf16p archive 的
  访存代价一致；nvfp4/fp8/rk8v4 介于其间。
- shortlist auto/off 对性能影响很小（多数在 1–2% 内），rk4v4 的 decode 在 off 略高。
- 输出 SHA 未采集：请求使用 thinking 模板，`max_tokens=32` 全被 reasoning 消耗，
  `choices[0].message.content` 为空；MTP 接受率可作为轨迹差异的代理指标。

### 12.59 slim bf16p 的性能归因：按需分配 host archive、warp 协作解码（2026-12-22）

§12.57 的矩阵里 slim bf16p 的 prefill 只有 1.46k tok/s（fp8 2.27k、rk4v4 2.37k），
decode 也低约 8%。本机同构建（V100-SXM2-16GB、WDDM、CUDA 12.8、HEAD
`e51936f87` + 本轮到 paged archive / sparse attention 改动、shared dense 默认开）
复现与归因如下。

**归因（CLI，8K prompt 8090 tokens，slim auto，budget/recall 32768，archive 393216，
DFlash2 3 drafts，max-new 32，route profile）：**

- 原状 bf16p：prefill **1.65k**、decode **70.2**、MTP 23.3%、slots 6560、
  `ngram stalls 41 (2023.24 ms)`、`generate text prefill 4.9s`。
  同负载 rk4v4：prefill **2.83k**、decode 90.2、MTP 35.6%、slots 7080、
  `ngram stalls 31 (13.47 ms)`、prefill 2.9s。
- 只把 archive 容量降到 65536（budget/recall 不变）：bf16p prefill **2.81k**、
  `ngram stalls 0.17 ms`、slots 6960、state 1668→1218 MiB、expert cache 8054→8509 MiB。
  `full archive=65536` 2.81k；`slim budget=recall=8192, archive=65536`：
  prefill 2.83k、decode 76.0、slots 7560、state 451 MiB。**bf16p 算子本身并不比其它
  格式慢 38%**：prefill 的约 2.0s 停顿与 n-gram 行读取的磁盘 stall 精确对应。
- 机制：n-gram 表是 40.96 GB 的 mmap 文件（`row cache 0`），Windows 默认为
  `--ngram-io mmap`，行读取依赖系统 page cache。bf16p D256 行占 392 B，393216 positions
  的 archive 在启动时为每个 sparse layer pin 下共 **5880 MiB** host 内存（rk4v4 2100 MiB、
  fp8 3870 MiB、nvfp4 2160 MiB）；slim 模式的 cold expert pinned 池再叠加在其上，
  把 n-gram 表挤出 page cache，prefill 每 chunk/每层读 PLE 行时反复落盘。另 archive
  的 device 索引键（`state.pooled` 的 archive 半区、`page_keys`、shortlist 状态）随
  archive 容量常驻，bf16p state 比 fp8 多 346 MiB、比 rk4v4 多 650 MiB，expert slots
  少约 320（spec）或 520（no-spec）；这与 bf16p 行宽更大一致，不是单独的 kernel 缺陷。
- `ninfer_benches ninfer_kv_cache_append_bench`（d256-kv2，eager/warm，新增 bf16p 选项）：
  bf16p append T=1/4/32 约 23.6 µs（launch 主导），T=2048 为 37.9 µs（fp8 36.9 µs）；
  append encode 不是 prefill/decode 的瓶颈。

**改动：**

1. `src/models/qwen4_exp/executor.cpp`：`LayerState::archive` 的 pinned host 平面改为
   按需分配 `ensure_archive()`，仅在 `archive_evicted` 第一次有页面真正离开 window
   （`gone` 非空）时分配该 layer 的 archive 平面并 pin；startup 只保留逻辑容量计入
   `memory.kv_archive_bytes` 与日志。8K prompt（< budget 32768）全程不分配，长上下文在
   首次 eviction 时分配并照常写入/召回。`NINFER_ARCHIVE_EAGER=1` 保留启动期全量分配，
   作为同构建 A/B 回退开关。非 attention（GDN）`LayerState` 没有 `archive_page`，
   `archive_evicted`/`report_archive` 以 `archive_page.empty()` 早退。
2. `src/ops/sparse_attention/sparse_attention.cu`：bf16p scalar（Volta prompt/split）与
   tensor-core `stage` 路径原先每线程调用 `bf16p_decode8(..., c)`，遇到 escape 行的
   chunk c 要重新扫前面所有 nibble 并重读 side record；scalar 循环的 `c` 本来就是 lane，
   改为整 warp 协作 `bf16p_load_chunk(..., lane)`（`bf16p_decode_regs` + `bf16p_patch`
   的 warp scan），输出位级不变。`tests/ops/test_sparse_attention.cpp` 新增 bf16p
   带 exponent escape 与零行的 split/whole-list、group 8/12 用例；测试 PASS。
3. `bench/ops/kv_cache_append_bench.cu` 补齐 `--kv-dtype bf16p` 及默认 all 列表。

**验证结果：**

- 同构建 8K CLI slim bf16p auto，`NINFER_ARCHIVE_EAGER=1`(base) vs lazy(new) ABBA：
  prefill 1.66k/1.66k → **2.69k/2.79k**（均值 +65%）；decode 70.7/68.5 → 71.2/73.1
  （均值 +3.7%）；MTP 均 23.3%、slots 均 6560、输出 SHA 均 `7473EC10669C84E9`。
  `ngram stalls` 2023 ms → 0.16 ms，engine ready 32.3 s → 约 21 s。
- 最终构建 `--spec none`（去除 MTP 轨迹差异）8K slim auto：
  bf16p **2.84k/70.9**（slots 7080）；fp8 2.88k/69.2（7400）；rk4v4 2.91k/66.9（7600）；
  nvfp4 2.92k/70.4（7600）。原始 decode 已与各格式同档，prefill 差距收窄到 1.4–2.8%。
- 65K prompt（68347 tokens，跨 window）：lazy prefill **2.35k**、decode 44.1、
  MTP 6.7%、SHA `4D5E336C9A3CB5B4`、stalls 0.93 ms；eager 对照 prefill 2.06k、decode43.3、
  同 SHA/同 MTP；lazy 首次 eviction 分配正确且比启动期 pin 更快（startup 21.6s vs30.3s，
  wall54.0s vs66.9s）。
- 最终构建 `ninfer-serve` 默认矩阵（thinking 模板，prompt 8195，max32，shared dense 默认开；
  每个组合独立启动）：

| KV | shortlist | prefill tok/s | decode tok/s | MTP 接受 | state/cache MiB |
|---|---|---:|---:|---:|---:|
| bf16p | auto | 2227 | 92.4 | 50.0% | 1668 / 7957 |
| bf16p | off | 2301 | 96.0 | 50.0% | 1635 / 8044 |
| fp8 | auto | 2349 | 119.6 | 77.8% | 1322 / 8340 |
| rk4v4 | auto | 2417 | 110.4 | 60.6% | 1018 / 8643 |
| nvfp4 | auto | 2406 | 93.0 | 40.5% | 1028 / 8574 |

  用户原矩阵条件（`NINFER_SHARED_DENSE=0`）下的同构建复测：bf16p auto
  **2261/84.5**（原 1460/86.5）、off **2270/89.5**（原 1470/87.7），MTP 40.5%；
  fp8 auto 2280/94.0、rk4v4 auto 2339/111.3、nvfp4 auto 2366/95.2。
  即 bf16p prefill 已从低 38% 恢复到与 fp8 相差 <1%、与最快的 nvfp4 相差约4.4%
  （主要剩 bf16p 行宽→少 320~520 个 expert slots 的容量差）；同 MTP 的 serve decode
  仍比 fp8/nvfp4 低约6–10%，而 `--spec none` 原始 decode 持平，说明差距集中在
  MTP verify 路径（更多路由/更少 slots），不在单 token decode 内核；不通过改变输出轨迹
  来提高接受率。长上下文首次 eviction 的分配成本为一次 5.88 GB pin，已由 65K
  lazy/eager 对照量化，lazy 仍然更快。

隔离验证 slots 的影响：把 serve 的 bf16p 配置临时缩为 budget/recall 16384、archive 65536
（只为诊断，不改变默认参数），state 1668→706 MiB、expert cache 7957→8899 MiB，在
`NINFER_SHARED_DENSE=0` 且 MTP 同样 17/42 (40.5%) 时 decode 由 84.5 升到 **98.0 tok/s**。
因此剩余 speculate decode 差距主要由 bf16p 行宽带来的 device state/expert slots 容量差
决定；在不改变固定预算或输出质量的前提下，本轮不通过缩小 KV window/recall 来换取数字。


### 12.60 Qwen4 KV dtype PPL 质量测试与最终性能/质量汇总（2026-12-23）

对 §12.57/§12.59 同一 Qwen4-35B-A3B 产物（IQ3_S + DFlash2，host experts，route profile）做 KV dtype 的 PPL 质量测试，
使用重新链接到当前 runtime 的 `ninfer-perplexity`（HEAD `e51936f87-dirty` 加本轮到 sparse attention 改动，
shared dense 默认开启），全部为独立启动、`--expert-residency host --device 0`。质量协议固定：
`--context 2048 --stride 1024`（滑窗、截断上下文 causal PPL，自然对数 mean NLL，再取 exp）。

| KV | arxiv/00 PPL（65,017 tok） | Δ vs bf16 | zhwiki/00 PPL（65,476 tok） | Δ vs bf16 |
|---|---:|---:|---:|---:|
| bf16 | 7.282548 | baseline | 11.621564 | baseline |
| bf16p | 7.282548 | 0.000% | 11.621564 | 0.000% |
| fp8 | 7.288254 | +0.078% | 11.618057 | −0.030% |
| rk8v4 | 7.290955 | +0.115% | 11.635441 | +0.119% |
| rk4v4 | 7.292736 | +0.140% | 11.645590 | +0.207% |
| nvfp4 | 7.295584 | +0.179% | 11.676497 | +0.473% |

说明：语料为 held-out `eval/corpora/perplexity-heldout-2026-09` 的 `data/arxiv/00.txt` 与 `data/wikipedia_zh/00.txt`；
bf16p 两语料与 bf16 逐位等价（PPL 到显示精度完全相同），fp8/rk8v4/rk4v4/nvfp4 均为有损格式，arxiv 上增幅
0.078–0.179%，中文 wiki 上 fp8 略低于 bf16（−0.030%，属单语料 PPL 噪声/分布差异），量化后最大增幅 nvfp4 +0.473%。
PPL 仅代表语言建模似然质量，不等于生成/检索质量全矩阵（未做新的 needle/PPL 下游任务评测）。
原始报告：`perf-run/kv-quality/primary_{bf16,bf16p,fp8,rk8v4,rk4v4,nvfp4}_0/report.json`、
`perf-run/kv-quality/zh_{...}_0/report.json`；汇总 `perf-run/kv-quality/summary.tsv`；脚本 `run_ppl.ps1`、`summarize_all.py`。

**最终性能 × 质量汇总**（同一表格 `perf-run/kv-quality/final_perf_quality_summary.tsv`，以 TSV 为准）：

原矩阵（§12.57，用户原始性能矩阵，thinking 模板、8K prompt 8195 tokens、max_tokens 32、DFlash2 3；
full bf16p/nvfp8/rk8v4 启动失败按要求忽略）：

| mode | KV | shortlist | prefill tok/s | decode tok/s | MTP | 命中率 | arxiv PPL | zh PPL |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| full | rk4v4 | auto/off | 2360 / 2340 | 115.8 / 116.4 | 60.6% | 85.9 / 86.1% | 7.292736 | 11.645590 |
| full | nvfp4 | auto/off | 2330 / 2390 | 93.8 / 98.0 | 40.5% | 85.4 / 85.7% | 7.295584 | 11.676497 |
| slim | bf16p | auto/off | 1460 / 1470 | 86.5 / 87.7 | 40.5% | 97.7 / 97.9% | 7.282548 | 11.621564 |
| slim | fp8 (nvfp8) | auto/off | 2268 / 2259 | 94.4 / 94.3 | 40.5% | 98.3% | 7.288254 | 11.618057 |
| slim | rk8v4 | auto/off | 2310 / 2340 | 93.9 / 93.7 | 40.5% | 98.4% | 7.290955 | 11.635441 |
| slim | rk4v4 | auto/off | 2370 / 2360 | 112.4 / 115.8 | 60.6% | 98.6% | 7.292736 | 11.645590 |
| slim | nvfp4 | auto/off | 2330 / 2350 | 93.2 / 95.7 | 40.5% | 98.5% | 7.295584 | 11.676497 |

同一产物优化后（§12.59，lazy archive + warp 协作解码；`ninfer-serve` 默认 shared dense 开；
`NINFER_SHARED_DENSE=0` 复现原矩阵条件）。PPL 与性能格式一一对应，shared dense 只影响性能/生成轨迹、不改 KV 格式的 PPL 表。

| 构建/条件 | KV | shortlist | prefill tok/s | decode tok/s | MTP | arxiv PPL | zh PPL |
|---|---|---:|---:|---:|---:|---:|---:|
| 优化默认 | bf16p | auto / off | 2227 / 2301 | 92.4 / 96.0 | 50.0% | 7.282548 | 11.621564 |
| 优化默认 | fp8 | auto | 2349 | 119.6 | 77.8% | 7.288254 | 11.618057 |
| 优化默认 | nvfp4 | auto | 2406 | 93.0 | 40.5% | 7.295584 | 11.676497 |
| 优化默认 | rk4v4 | auto | 2417 | 110.4 | 60.6% | 7.292736 | 11.645590 |
| 优化 `SHARED_DENSE=0` | bf16p | auto / off | 2261 / 2270 | 84.5 / 89.4 | 40.5% | 7.282548 | 11.621564 |
| 优化 `SHARED_DENSE=0` | fp8 | auto | 2280 | 94.0 | 40.5% | 7.288254 | 11.618057 |
| 优化 `SHARED_DENSE=0` | nvfp4 | auto | 2366 | 95.2 | 40.5% | 7.295584 | 11.676497 |
| 优化 `SHARED_DENSE=0` | rk4v4 | auto | 2339 | 111.2 | 60.6% | 7.292736 | 11.645590 |

结论：
- 质量：bf16p 与 bf16 完全等价（两份语料 PPL 逐位一致）；有损量化格式的 PPL 增幅排序
  arxiv: fp8 < rk8v4 < rk4v4 < nvfp4；zh: fp8 < rk8v4 < rk4v4 < nvfp4（nvfp4 最大 +0.473%）。
- 性能：原矩阵 slim bf16p prefill 为 1460/1470 tok/s（§12.59 已定位为 host archive pin 导致 ngram
  page-cache 饥饿），优化后同格式 2227/2301 tok/s（默认 shared dense）或 2261/2270（原矩阵条件），
  与 fp8 同档、仅低于最快 rk4v4 约 6–7%；bf16p raw decode 已与各格式持平，原生推测 decode 差异
  来自 MTP 接受率轨迹（bf16p 40.5–50.0% vs fp8 77.8% / rk4v4 60.6%），非 KV 算子变慢。
- 取舍建议：要无损/建模质量等同 bf16 → `bf16p`；要极致压缩（约 1/3.7 体积）且可接受 PPL +0.12~0.47%
  → `rk4v4`（速度最好、中文 PPL +0.207%）或 `nvfp4`（体积最小、PPL +0.179/+0.473%）；`fp8` 质量最接近
  bf16（−0.03~+0.078%）但体积压缩有限；`rk8v4` 居中。所有有损量化建议按任务做质量门。


### 12.61 Qwen4 KVMem 支持 native FP16 KV（研究、实现与验证，2026-12-23）

**研究结论**：Qwen4 executor 已具备完整的 FP16 KV 基础：
- `paged_kv_storage_layout(Float16,D256)` 为 FP16 K/V 各 512 B/行、无 scale；
- `kv_input_type()` 对 Float16 输出 `DType::FP32`，QSA key/value projection 以 FP32 写临时平面，`kv_cache_append` 在 append 时一次 FP32→FP16 RNE 到 cache（`kv_cache_append.h`/`launch.cu:116`）；
- sparse attention 对 Float16 直接 stage/消费 FP16 tile（`TileElement<Float16>=__half`，不走 Hadamard，FP32 累加，输出 BF16）；`rmsnorm`/`rope` 走 FP32 分支；stage cache 走 generic `kv_planes()`；indexer pooled keys 是 FP32（与 KV 存储格式无关，仍按 QSA block budget 压缩池化键，KVMem archive/recall/pool 直接搬运字节平面）。
因此 KVMem 的 window/archive（已按需 pin 的 pinned host planes）/recall、page shortlist、device compact、单 GPU MTP/DFlash2 graph 均与 bf16p 相同代码，无需新 kernel；此前拒绝 fp16 的唯一限制是 serve_options 与 model_instance 的 KVMem 白名单只给 Qwen4 开了 bf16p。

**改动**（2 处，已保留）：
- `src/serve/serve_options.cpp`：KVMem 校验增加 `options.kv_cache == Float16 && artifact is Qwen4Exp` 例外（与 Bf16Packed 同级，仅 Qwen4 artifact 可用）；错误提示补 `bf16p/fp16`；
- `src/runtime/engine/model_instance.cpp`：`validate_options` 同样为 `Float16 && is_qwen4_exp_artifact` 放行 KVMem。
其他模型仍要求原白名单（FP16 KM 非 Qwen4 产物继续拒绝）。KVMem fp16 的 `--kv-mem`/archive/budget/recall/shortlist 参数与原 bf16p 配置完全兼容。

**验证**（V100-SXM2-16GB、WDDM、CUDA12.8，runtime `e51936f87-dirty` + 本目标改动）：
- `ninfer-serve` 8K prompt 8195 tokens、slim auto、budget/recall 32768、archive 393216、DFlash2、max_tokens8：startup ready 28.3s，KVMem 日志 `window of 32768 positions`、`archive ... 7680 MiB`、`recall pool 32768`、**prefill 2.20k tok/s、decode 79.8 tok/s、MTP 4/9(44.4%)**；`capacity | KV 524,288 tokens, fp16, explicit`。8K prompt 8195 tokens、max_tokens=8 的 serve fp16+KVMem 结果：prefill 2.20k / decode 79.8 / MTP 4/9(44.4%)；与 bf16 的差异主要来自 fp16 舍入后的 MTP 概率轨迹（见下文同协议对照）。同协议 bf16 KVMem 对照（同 prompt、max-new 8、budget/recall 32768、archive 393216、slim auto）：prefill 2.81k、decode 81.4、MTP 66.7%、slots 6360、hits 97.3%、输出 SHA 同 `07544D4130EA53B6`；fp16 为 prefill 2.82k、decode 64.2、MTP 33.3%、slots 6360、hits 97.3%，输出文本一致，MTP 差异来自 fp16 KV 舍入改变草稿/target 概率与接受率（非速度内核退化）。
- CLI 8K slim auto（max-new 8）：prefill 2.82k、decode 64.2、MTP 33.3%、slots 6360、hits 97.3%，**无错误**；与 bf16 KVMem 同协议（bf16 8K maxnew8 见 `perf-run/serve-matrix` 的 8195 prompt）对比，slots同为 6360、hits 97.3%，说明 FP16 state 尺寸/archive 逻辑一致。
- 65K prompt（68,347 tokens）跨 window，prompt 后规划 archive 首次分配到 7680 MiB：`rc=0` elapsed 62.1s，prefill 1.97k/decode 57.2、MTP 5/15(33.3%)、expert slots 6360、hits 92.8%；输出 SHA `CF5AE049455ADC6D`（与 bf16 KVMem 输出 SHA `4D5E336C9A3CB5B4` 不同属数值精度轨迹差）。该次 fp16 出现 ngram stalls 50 (4858.09ms)，但模型运行/归档无错误（ngram page cache 受瞬时压力；可复测）。
- **KVMem 归档/召回正确性**：`ninfer.exe --kv-dtype fp16` 65K prompt、budget/recall32768、archive393216、slim、dflash2，设 `--kvmem-verify-transfers`，`rc=0` elapsed 65.9s：`held_slots=5250 layers=10 pages_copied=5250 kv_bytes=688128000 key_bytes=43008000 lost_pages=0 keyring_copy=5250 keyring_use=516 keyring_sweep=5250 keyring_checked=11016 keyring_bad=0 kv_copy=10500 kv_use=10320`；说明 fp16 KV 的 ring→host archive D2H、host archive→pool recall D2H/H2D、可读性与 key-ring 对拍全部正常，无 KV 失配。输出 SHA 同时与 bf16 no-spec/`4D5E336C9A3CB5B4` 一致。
- **Needle**：`tools/kvmem_needle_probe.py`（本仓库 `p4`，用 `perf-run/goal2/kvmem_needle_probe_dense.py`）fp16、context 61440×depth0.10、window32768、archive65536/recall32768、shortlist auto、`--verify`：**HIT**（53161 token prompt、53,229 behind；prefill 2.11k/decode 48.4），`keyring read-back: 7974 checked (copy 3810/use 354/sweep 3810), 0 bad`；证明跨 window FP16 archive 的深召回与 transfer 正确。

**备注/边界**：`NINFER_ARCHIVE_EAGER` 仍默认为 lazy（首次 eviction 才 pin 65536 等 archive）；fp16 不会自动代替 bf16p（bf16p 无损、fp16 有少量溢出/轨迹差异）；KVMem FP16 的 384K archive 在 WDDM host pinned 预算下可与 slim/full 配置按常规 memory guard 选择。后续若需对 fp16 KVMem 加端到端矩阵按默认 5 格式性能矩阵口径另记。


### 12.62 Volta 优化续（2026-12-23 round 2）：GDN 调度与 TF32 模拟微调的负结果、权限边界

- **权限与基线**：本会话按非管理员身份运行。`nsys profile` 的 2024.6.2 注入在新构建 b16prof 仅留下 39,481 B report，sqlite 无 `DIAGNOSTIC_EVENT`/`CUPTI_ACTIVITY_KIND_KERNEL`；`ncu` 在 `ninfer_tests.exe` 上报 `ERR_NVGPUCTRPERM`。因此不能据此归因 GDN/sparse 的硬件 stall；管理员权限下的全量 kernel profile 待补。此前 `r10sel2_prof_sum.txt` 历史采集（旧构建）仍可参考：sparse_attention_kernel<8,false,Storage6> 47次/495.3ms，two_stage::chunk_recurrence_kernel<64> 120次/356.9ms，prepare_kernel<true> 27.7ms。
- **GDN benchmark 基线**（V100，`ninfer_gated_delta_net_bench --chunked-only --breakdown --tokens 1024 --qk-heads 16 --value-heads 32 --warmup 3 --repeat 10`）：默认 chunked route 2.45ms；`NINFER_GDN_TWO_STAGE=1` 1.885ms（prepare 607µs、recurrence 1127µs、output 641µs）。T=2048 two-stage 3.398ms（prepare 1150µs、recurrence 2035µs、output 1257µs）vs default 4.822ms。two-stage recurrence 是 GDN prefill 最大段，适合调度微调/分块但 Volta 无原生 BF16/TF32 MMA。
- **负实验（已回退）1：GDN recurrence 加载顺序**。`src/ops/linear_attention/gated_delta_net/two_stage/recurrence.cu` 把 k 与 k+8 的 TF32-A ldmatrix 由连续改为在 BF16-A 加载两侧分置（`qa` 提前），重编 runtime 后 8K slim rk4v4 auto（与前次同协议，默认编译）2.82k prefill/91.8 decode、MTP35.6%、SHA50426FC5，和未改前同协议另一测量 2.82k/94.9 的差异在 MTP 单次波动；无稳定收益。第二次重复启动遇 WDDM `cudaMalloc failed ... out of memory`，不作为实验效果。已回退，不改数值或编译结果。
- **负实验（已回退）2：TF32 模拟层循环展开**。`src/ops/common/pre_sm80.cuh::mma_m16n8k8_tf32` 将 j=0..3 的 `#pragma unroll 1` 改 `#pragma unroll 2`（同 FMA 顺序、只是寄存器/指令重排），`ninfer_benches` 重编后 `NINFER_GDN_TWO_STAGE=1` T=1024：1.667ms vs baseline 1.885ms；其中 state_passing 1113µs vs baseline 1128µs、output 682µs vs 641µs、prepare 762µs vs 607µs（不同 stage 计时不可作直接总和归因，整运行只快/慢内），主要变化在非目标的 stage，无法确认 recurrence 本身净收益；未接入默认，已恢复 `unroll 1`。后续按用户目标，无管理员 profile 时优先评估算法分块/寄存器 accumulator，需独立微基准和 ABBA，不保留未验证数值改动。
- **Sparse attention 分层**：本轮源码检查确认 Volta `tensor_cores_faster` 对 Group8 全部返回 false；Group8 scalar kernel 每个 `(token,kvhead)` 8 warps、shared query 8×256×4=8192B、keys/values 各 32×258×2=16512B（K/V 共 33024B，总 13632B shared/共49,152 B），而地址步长 258 避免 bank conflict。两段式 query/probability FP16 path尚不适合 Group8（先前独立 WMMA 原型§12.55 慢 1.61–1.79×，因半行、两次 PV 和 shared 76KB OCC1）。本轮未保留 sparse kernel 改动；下一候选：真正的寄存器 accumulator online rescale（不将每组 PV 写回/读 shared）或经微基准验证的跨 query 打包，必须保持 softmax/FMA 语义。
- **KVMem fp16 支持（已完成，§12.61）**：原生 FP16 KV（512B/行，无 scale）走现有 FP32→FP16 append、FP32 QSA norms/RoPE 和 native FP16 sparse attention；KVMem 长窗/归档/召回/needle 正确性已验证（8K/65K verify transfers/needle61440 HIT，keyring 0 bad）。保留改动 `src/serve/serve_options.cpp`、`src/runtime/engine/model_instance.cpp`；其余仅为早前保留的 lazy archive、bf16p warp 协作解码及测试/文档。


### 12.63 问答复核：BF16/FP16 同参数 prefill、KVMem 上下文与专家槽位、非 Qwen4 的 FP16 边界（2026-12-23）

**BF16 是否比其它 KV type（含 FP16）prefill 快很多？** 同构建复核：不是。CLI 8K（prompt_8k 8090 tokens，slim auto，budget/recall 32768、archive 393216、shortlist auto、DFlash2 3 drafts、max-new 8，单变量 `--kv-dtype`）prefill：bf16 **2.81k**、fp16 **2.84k**、bf16p 2.82k、fp8 2.84k、rk4v4 2.83k、nvfp4 2.83k tok/s（各 ±0.02k 波动，decode 的差异是 MTP 接受轨迹不同，与 prefill 无关）。serve 同参数（cfg_slim_*_kvmem，8195 prompt，max_tokens32，shared dense 默认）bf16 **2257.8** vs fp16 **2257.5** tok/s prefill；decode 84.8 vs106.2、MTP 46.2% vs77.8% 属接受轨迹差异。65K prompt（68347 tokens）ABBA：先跑的 fp16 冷启动 1.96k（ngram stalls 51 次/5009.60 ms），随后 bf16 2.32k（3.53ms）、bf16 2.29k（5.17ms），最后已热的 fp16 2.31k（1.09ms）。即 65K 首跑 FP16 的约 15% prefill 差是 host page cache/ngram 读盘 stall，不是 FP16 KV 算子慢；热态 bf16/fp16 约 2.29–2.32k 持平。源码上 FP16 的 QSA K/V projection 实际写 FP32、norm/rope 分开做（kv_input_type() 对 Float16 返回 FP32，executor.cpp:6769、6840-6885），理论上比 BF16 略多工作；实测大负载差异在噪声内。后来观测到很大差异时先看两次运行是否在同一冷/热 host page cache、同一 prompt tokens/输出长度和 MTP 接受率下。

**KVMem 下最大上下文与显存专家（V100-16GB + 32GiB/WDDM，bf16/fp16）**：artifact `max_position_embeddings=1048576`；`--max-context 1048576` 在 kvmem budget32768/recall32768/archive393216、slim auto 下 bf16/fp16 均启动并完成 8K 推理（rc=0，prefill 2.81k 两者一致）。显存数据相同：state 1977 MiB、workspace 1355 MiB、expert cache 7787 MiB（GPU expert cache 7.60 GiB）、**expert slots 6360**、expert hits 97.3%，window storage 1320 MiB、host archive 7680 MiB。6360 是跨 40 层的总 expert slot 数（模型每层 256 routed experts、top-8；约 159 槽/层，总专家身份 10240），不是 6360 个不同专家。`--max-context` 受活跃历史控制，而 KVMem 开启窗口后 device KV pages/pooled slots 只随 budget/recall/archive 变（executor.cpp:1741-1775）；512K→1M 只增加 block table 约32KiB/序列/rank，故专家槽位不减少。注意当前 archive=393216 只保留384K被淘汰历史，1M 中更早的 token 不在可召回范围；完整1M归档按393216→7680MiB线性约需20,480MiB pinned host，本机32GiB/WDDM放不下，不宜把 max-context=1M 说成“1M全量KV常驻/可召回”。默认配置 max-context=524288 只是保守默认。

**非 Qwen4 的 FP16 KVMem 为什么不能用、能不能开？**
- `with_family_attention`（engine.cpp:144-153）规定 `--kv-dtype fp16` 仅适用于 Qwen4ExpForCausalLM、dense Qwen4ForCausalLM、Gemma4、Flint、Inkling2 等 own-family；Qwen3.5 Program（generic ModelInstance，即多数非Qwen4模型）attention 固定读 BF16，连 FP16 KV 本身都不接受，不只是 KVMem 白名单问题。
- 非 Qwen4 中真正有 KVMem 的常用路径是 Qwen3.5 Program（其 KVMem storage 支持 BFloat16/INT8/FP8/NVFP4/K8V4/RK 系列，`kvmem_window.cpp:180-198` 不包含 Float16；attention 固定 BF16）。要给这类模型启用 FP16 KVMem，需要在 Program 的 KVMem 页格式/写入/attention/索引器/归档快照与图捕获整链新增原生 Float16 支持并做 oracle+性能（或只把 FP16 append 时转 BF16 存，但那是 BF16 存储，没有 FP16 KV 带宽/容量收益）。
- Gemma4 支持正常 FP16 KV cache 但 engine.cpp:702 明确 `KVMem is not supported for gemma4`；Flint/Inkling2/Hy4-Flash/DeepSeek-V4.1 是独立 core，没有 KVMem 的窗口/归档/召回实现（DeepSeek-V4.1 core 另外拒绝 FP16）。因此不能只放宽 `serve_options.cpp`/`model_instance.cpp` 的 KVMem 白名单：那只会让参数被接受但模型没有对应执行路径。当前只有 Qwen4Exp/Qwen4 dense 的 Qwen4 executor 同时具备 FP16 KV 原生路径和完整 KVMem（本次已放行并验证）。


### 12.64 管理员权限 NCU 归因与 GDN two-stage 正向优化（2026-12-23 round 3）

**权限**：用户本轮授权管理员权限；以 `Start-Process -Verb RunAs` 启动的独立辅助进程成功运行 Nsight Compute 2025.1.1，报告在 `perf-run/v100-kernels/gdn_two_stage_r3.ncu-rep`。非提权本会话仍 `admin=False`（后续一次 RunAs 请求被取消，不将取消当作工具/代码结论）。

**GDN baseline NCU（two_stage::chunk_recurrence_kernel<64>，V100，T=1024,H=32,qk=16）**：
- Grid 64 blocks、block 256 threads、80 SMs（0.8 waves）；Registers/thread 128；Dynamic shared/block 61.95 KB；Shared Memory Configuration 65.54 KB → **Block Limit Shared Mem=1**；Theoretical/Achieved occupancy 12.5%（8 warps/SM，2 warps/scheduler，Scheduler issues 0.46/cycle，No Eligible 53.94%）。NCU 明示：估算 20% 来自 grid<SM 数，12.74% 来自 shared 未合并/冲突；Memory 警告 local loads/stores（spilling）。
- 根因：DV=64 的每 CTA shared 为 61.95 KiB（2 个 prefill stage 的 QK/Control/Value + FP32 snapshot delta），Volta 默认 shared carveout 64 KiB 只能放 1 个 CTA，同时 32 value heads × (128/64)=64 blocks < 80 SM，16 个 SM 完全空闲。

**改动（src/ops/linear_attention/gated_delta_net/two_stage/recurrence.cu）**：
1. 在 V100 80-SM、value_heads=32 的 two-stage 路由选 **DV=32**（每 CTA 负责 32 个 value dims，blocks=value_heads×(kStateDim/DV)=32×4=128；sizeof(RecurrenceShared<32>)=41,472 B），并对 DV=32 kernel 在每 device 首次 launch 前设置 `cudaFuncAttributePreferredSharedMemoryCarveout=100`（96 KiB carveout），使 2 个 CTA/SM 可驻留（128 blocks 在一个 wave 内覆盖全部 80 SM，理论 occupancy 25%）。仅该模板/路径设置，不改其它设备/其它 value_heads 的既有 heuristic。
2. 增加 `NINFER_GDN_VALUE_TILE=8|16|32|64` 作为同构建 A/B lever（默认行为不变；仅 profiling/回归使用）。
3. 保持数值/算法不变（同一 MMA、同一数据布局、同一规约顺序），因此输出 SHA 与所有 precision profiles 保持。

**微基准（`ninfer_gated_delta_net_bench --chunked-only --qk-heads16 --value-heads32`，`NINFER_GDN_TWO_STAGE=1`，CUDA Graph cold-L2）ABBA 同构建**：

| tokens | DV64 baseline（两测） | DV32+96KiB carveout（两测） | 改善 |
|---:|---:|---:|---:|
| 1024 | 1885.184 / 1885.184 µs | 1521.664 / 1520.640 µs | **−19.3% (1.24×)** |
| 2048 | 3742.720 / 3742.720 µs | 3011.584 / 3009.536 µs | **−19.6% (1.24×)** |

DV16/DV8 试测（同一构建未改变其 carveout）：T=1024 median 2459.6/3263.5 µs，明显慢于 DV32，因此不采用。

**端到端 ABBA（CLI 8K prompt8090、slim auto、budget/recall32768、archive393216、shortlist auto、rk4v4、DFlash2 3、max-new32，同构建 env `NINFER_GDN_VALUE_TILE=64/32`）**：A64 2.83k/96.9、B32 2.86k/96.7、B32b 2.90k/95.9、A64b 2.85k/95.5 → prefill 均值 **2.84k→2.88k（+1.4%）**；MTP 均35.6%、slots7080、hits98.3%、输出 SHA 均 `50426FC5E0FA3E72`（四次一致）；decode 在噪声内（two-stage 主要用于 prefill，decode 不走此 kernel）。

**正确性**：重编 `ninfer_runtime`/`ninfer_tests` 后 `ninfer_gated_delta_net_two_stage_test` rc=0（最大 rel_l2 与改动前逐项相同：chunked-normalized out 0.004445343/limit0.006、state0.003556638/0.0045、chunked-raw out0.0034597923/0.0045、state0.002350088714/0.003）、`ninfer_gated_delta_net_test` rc=0、`ninfer_gdn_state_fp16_test` rc=0。原始 NCU details 在 `perf-run/v100-kernels/gdn_two_stage_r3_details.txt`；benchmark 结果在 `perf-run/v100-kernels/q4_gdn_ab_*.log`。

**Sparse attention**：本轮未得到有代表性的 full-prefill NCU（一次 Nsight Compute skip=15 捕获到 warmup token=16 的短 kernel：grid32、shared41.22KB、regs71、理论 occupancy25%、实际12.3%；不能代表 prefill）；后续需以 skip=30 捕获真实 prompt chunk（warmup 三次 forward ×10 QSA 层=30 calls）再针对 shared/半行做修改。保留原有源码改动不动。


### 12.65 问答复核：ninfer-serve 与 CLI 的 prefill 差距来自默认 prefix/context cache（2026-12-23）

同构建、同 dtype=bf16、同 8K prompt（CLI raw 8090 tokens；serve chat template 8195）、slim auto、budget/recall32768、archive393216、shortlist auto、DFlash2 3、max-new8：CLI prefill 2.81–2.84k（text prefill 2.8–2.9s），serve 默认（配置含 `host-cache-mib=512`、`prefix_reuse=true`、`context_cache.enabled=true`）prefill **2.26–2.28k**。请求 JSON 日志 `timings_seconds` 显示真实 engine prefill=3.595s、ttft=3.613s（非日志分母差异）。同一 serve 配置只加 **`--no-prefix-reuse`**：prompt 8195 不变，但 `context_cache.enabled=false`、`prefix_reuse=false`，ttft=2.884s、engine prefill=2.872s、prefill **2.85k**，与 CLI 2.81k 仅差模板多105 tokens/噪声级。根因是 Qwen4Exp 的 native context cache：`Qwen4ExpCore::begin` 设 `anchor_at`（chat 模板最后一条用户消息结束/助手续写前缀之前），`prompt_step` 把 prompt 在 anchor 处切开并保存私有前缀；`end_prefill` 到 anchor 时调用 `executor.snapshot`（复制全层循环/DFlash2 ring 等设备状态），首次请求虽 cache hit=0 也付出约0.72s；关闭 prefix reuse 后此 snapshot/anchor 成本消失。`--host-cache-mib 0` 只能到约2.33k（仅省 host image 写入/驱逐，设备 snapshot 仍在）；`prefill-chunk=2304` 到约2.17k（更大 chunk 变慢）；请求 `enable_thinking:false` prompt 8196/prefill约2.29k也不是原因。因此单次吞吐/基准若要与 CLI 对齐，应给 serve 加 `--no-prefix-reuse`（或同等关闭 context cache），代价是多轮/重复前缀不再复用；要保留多轮前缀缓存，默认的2.26k包含创建可复用前缀状态的合理成本。原始日志 `perf-run/v100-kernels/sv_timing_2048.jsonl`、`sv_noprefix_2048.jsonl`、`sv_hostcache0_2048.*`、`sv_think_on_2304.*`、`sv_think_off_2048.*`。


### 12.66 prefix-reuse 性能影响归因与优化（2026-12-23）

**根因（临时 `NINFER_CC_TRACE` 记录，已从源码移除）**：8K chat prompt 8195 tokens、bf16、KVMem budget/recall32768/archive393216、host experts slim、DFlash2、max-new8，serve 默认 context cache 下 `anchor=8189, checkpoint=7424, shared=[7424]`。由于 `kv_recall_positions!=0` 时 `planned_span_tokens()` 返回0（chunk-major 顺序，保证各层归档/召回正确），`narrow_prompt_tokens()==0`（无 prompt spans）。旧 `prompt_step` 遇到 frontier7424 无法用 PromptCut 与后缀合并，只能拆成 prefill steps **2048,2048,2048,1280,765,6（6 步）**；无 prefix reuse 时为 **2048,2048,2048,2048,3（5 步）**。多出的一次宽 pass 在 host experts 下重复搬运未命中 experts，约 **0.72 s**。实测 `executor.snapshot` 在 anchor8189 仅 **26.6 ms**，不是主因；`--host-cache-mib 0` 仍约2.33k（host image 非主因）；`--max-cache-markers-per-request 0` 未移除该 frontier（仍3.56s）；prompt chunk2304/thinking-off 均未解决。

**改动（`src/runtime/engine/qwen4_exp_core.cpp::prompt_step`）**：当 `executor.narrow_prompt_tokens()==0`（无 prompt spans）且 `r.shared_at.size()==1 && r.shared_at[0]==r.checkpoint_at` 时，跳过把该单独启发式 message checkpoint 当作 frontier 的切分。保留 anchor_at（template turn closure）快照，因此 chat prompt 的 prefix reuse 仍在 anchor8189 生效；有 prompt spans、显式声明多个 frontier 或其它情况不变。懒/重复前缀收益保留：相同请求第二次 `cache_n=8189 (99.9%, turn closure)`, prompt_n=6, TTFT约116–122ms。代价：单个启发式 mid-message checkpoint（本 prompt 的7424）不再保存设备快照；如需从该中间位置分支复用需重新计算，完整 turn closure 不受影响。

**最终实测（同配置，清理 instrument 后）**：
- serve 默认 prefix reuse 开启，首次请求：prefill step **2048,2048,2048,2045,6**；TTFT **2.964s**（engine prefill约2.90–2.96s），报告 prefill **2.77k tok/s**；多次2.77–2.82k（此前旧默认2.26–2.28k，约+22%，TTFT3.6s→2.9s）。
- 同请求第二次：`cache_n=8189`，`prompt_n=6`，TTFT **115.7–122 ms**，prefix reuse 正常工作。
- `--no-prefix-reuse` 对照最终2.82k；默认 prefix reuse 与它的差距已从约0.55k缩到约0–0.05k（相当于只留下约26ms snapshot 成本）。
- 原始干净记录：`perf-run/v100-kernels/cc_final_repeat.{err,jsonl}`、`cc_final_noprefix.err`；instrument 归因记录：`cc_default.err`（旧默认）、`cc_opt_default.err`（优化后）。回归：`ninfer_qwen4_exp_config_test`、`ninfer_context_cache_defaults_test`、`ninfer_prefix_cache_index_test` 均 rc=0。


### 12.67 Sparse attention：非量化 KV 的查询压缩 shared 驻留（2026-12-23 round 4）

**动机（结合代表 profile）**：Qwen4 prefill kernel-time 中 `sparse_attention_kernel<8,false>` 占约18.8%（495ms/2627ms，旧r12f16b profile），Volta上全部走scalar；Group8 scalar每CTA shared query 8×256×4=8KB，K/V各32×258×2=16.5KB，总41.2KB→2 CTA/SM（96KiB carveout限制）。查询原本是BF16输入，但非量化路径先转float放进shared，每pair做两次float LDS+一次K pair load+2FMA。

**改动（`src/ops/sparse_attention/sparse_attention.cu`）**：对 `kQuantized==false` 的 storage（BFloat16、Float16、Bf16Packed）把 shared query 改为 packed `__nv_bfloat16[Group][256]`（4KB，较8KB减半）；写入时由 BF16 输入精确回转（不丢位）；score循环用 `__nv_bfloat162` 一次读取两个query并在同样嵌套顺序做2个FMA（先 q.y*k.y 再 q.x*k.x，保持逐位相同）。量化/旋转路径（需要FP32 Hadamard）保持原float query不变；rotated values scratch也仅量化路径使用。

**正确性与性能**：
- `ninfer_sparse_attention_test` 全量 **PASS**（rc=0，含原有bf16p escape/zero/split/wide group等）。
- 8K CLI slim auto、bf16、budget/recall32768、archive393216、max-new8，DLL级干净ABBA（同构建仅稀疏query差异，临时交换runtime DLL）：base 2.83/2.85k、packed 2.84/2.83k，均值2.84→2.835k；输出SHA均07544D4130EA53B6，MTP/slots/hits不变。**端到端收益在噪声内，未观察到明确加速**。
- 原因：query shared只从41.2→37.2KB，Block Limit Shared Mem仍为2（96/37=2），occupancy不变（25%理论，16warps/SM）；LDS减少被shared load延迟/同步/其他阶段稀释。保留该改动是因为位级正确、无回归且降低shared/指令数，为后续3CTA/SM路线（需≤32KB）留余地；但不把它记作已验证的端到端优化。下一步若做sparse prefill正优化，应优先减少K/V staging（或tile重组）将shared降至≤32KB、或实现真正的在线max/多query方案，再做ABBA。
- 结果日志：`perf-run/v100-kernels/r4_sparse_{base,opt}_*_bf16.log`；测试日志 `sparse_attention_packedq_test.log`。


### 12.68 Sparse attention：非量化 K/V 单 buffer 复用，Group8 shared 从41.2KB降到20.6KB（2026-12-23 round 5）

**改动（`src/ops/sparse_attention/sparse_attention.cu`）**：非量化 storage（BFloat16/Float16/Bf16Packed）的 scalar kernel 不再同时保留 K、V 两个 16.5KB shared tile；每个 tile：
1. 协作把 K 载入唯一 `kv_tiles` buffer（普通 BF16/FP16 用16B pieces；bf16p 用 warp 协作 `bf16p_load_chunk`）；
2. 同步→各 warp 用 packed BF16 query 做 QK、在线 softmax、acc rescale；
3. 同步确认所有 warp 已读完 K → 把 V 载入同一 buffer → 同步；
4. 用 V buffer 做 PV，下一轮顶部同步后再覆盖为下一 tile 的 K。
量化 storage（需要同时解码 K/V 的复杂格式）保持原双 buffer 路径不变；FP32 query Hadamard 路径不变。shared query仍为上一轮 packed BF16（4KB）。

**编译器资源（`cuobjdump --dump-resource-usage`，最终runtime，Group=8 non-split Shift=6）**：
- BFloat16: REG 62 / SHARED 20,608 B / STACK0 / LOCAL0
- Float16: REG 64 / SHARED 20,608 B
- Bf16Packed: REG 53 / SHARED 20,608 B
（优化前 scalar BF16 为 SHARED 41,216 B、REG约71。）V100 96KiB shared与65536 registers/SM下，2 CTA/SM→**4 CTA/SM**，理论 occupancy 25%→**50%**（32 warps/SM）；量化 storage 仍41,216 B/2 CTA。

**正确性**：`ninfer_sparse_attention_test` 全量 **PASS（rc=0）**；bf16p escape/zero、split/whole、wide groups等原有用例全部通过；8K bf16输出SHA仍`07544D4130EA53B6`。

**端到端 ABBA（DLL级，bf16 8K slim auto budget/recall32768 archive393216 DFlash2 max-new8，同构建仅sparse路径不同）**：
- 上一轮 packed query（双 buffer）：2.84k / 2.88k（均值2.86k）
- 本轮单 buffer：2.88k / 2.87k（均值2.875k）→均值约**+0.5%**，范围重叠，属小幅正向但仍在噪声附近；MTP接受率轨迹不同（66.7% vs33.3%）导致decode不可比，SHA一致。
- 解释：理论occupancy已翻倍、shared占用已解决一半以上，但新增两次`__syncthreads`/K、V分阶段加载，抵消了部分延迟隐藏收益；说明Group8 scalar主要瓶颈可能已从occupancy转为每线程LDS/FMA和同步，而不是单纯的共享内存容量。保留此改动（正确、bitwise一致、资源显著更低）；要获得明显端到端收益需进一步压掉同步/重组PV或上原生`mma.m8n8k4`。
- 日志：`perf-run/v100-kernels/r5_sparse_sparseq_*_bf16.log`（双buffer基线）、`r5_sparse_sparse1buf_*_bf16.log`（单buffer）、`sparse_attention_onebuf_final_test.log`。


### 12.69 Sparse PV 展开试测（中性回退）与 BF16→FP16 混合路径现状复核（2026-12-23 round 6）

**PV loop `#pragma unroll 4`**：在单 buffer sparse kernel 上试加 PV loop unroll4；cuobjdump 资源不变（BF16 REG62/SHARED20608，FP16 REG64/SHARED20608，BF16P REG53/SHARED20608）。DLL级 bf16 8K ABBA共8跑（无unroll 2.79/2.86/2.88/2.90k 均值2.858k；unroll4 2.87/2.91/2.80/2.87k 均值2.863k，+0.17%在噪声内；SHA均07544D4130EA53B6、slots6360/hits97.3%）。无明确收益，已回退（恢复单buffer无pragma源码与runtime）。下一步 sparse 要取得实收益需减少同步/重组PV或原生化TC，不是循环展开。

**A4 BF16→FP16 混合路径评估（基于现有实现/实测，非本轮新增代码）**：
- HC 宽 GEMM：§12.44 已实现BF16→FP16饱和转换 + 每列/行饱和标记 + FP32 excess回加（`hyper_connection.cu`，`NINFER_HC_FP16`默认开）；8K ABBA prefill 2.37→2.77k(+16.6%)，profile magma FP32 SGEMM从734.6ms降到51.4ms；测试含>65504饱和组合。说明V100上“FP16 TC + FP32补回”的路线有效。
- GGUF MoE prefill：`ops/linear/gguf/ggml_bridge_sm70.cuh` 的 `moe_matrix_kernel` 已用mma.m8n8k4 f16（FP32累加），并通过每列2的幂因子把激活缩到<2^15，输出再乘回逆因子以保留BF16范围；profile中该kernel占prefill kernel约27.7%（主导TC使用者）。
- 通用GGUF/native投影：`sm70_gemm.h`、`sm70_small.cuh` 已对适合的宽度将BF16激活/权重转FP16走Volta TC；decode GGUF/host experts因CPU bitwise一致性和低算术强度仍走DP4A/向量。
- 不宜直接转的：GDN two-stage recurrence（模拟BF16/TF32状态操作数指数范围跨FP16，需FP32 fallback，当前DV32优化走SIMT）与Qwen4 sparse attention（当前Volta scalar；TC化评估§12.55/§12.67，需要新内核设计）。故A4的结论：可安全转且已验证的热点已用FP16 TC/饱和补回；剩余大块不是无损单开关转换，需专门FP16 TC kernel+范围回退 oracle。

### 12.70 Sparse attention Group8 scalar：PV 维度归属消除 4-way shared bank conflict（2026-12-23 round 1）

**问题**：单 buffer 后 Group8 非量化 kernel 每 tile 4 次 `__syncthreads`，PV 对每个 key
用 `values[j * kRowStride + lane * 8]` 读 8 个连续维；一个 32-bit half/bf16 pair 的
shared bank 为 `(j*129 + lane*4 + i) mod 32`（i=0..3），每个 i 只有 8 个不同 bank，
4 个 lane 落到同一 bank，**4-way conflict**；且每个 lane 承担 8 个连续维还使最终 8 个维
的写回不是最规整的 half2 合并写。

**改动（`src/ops/sparse_attention/sparse_attention.cu` scalar kernel）**：保留单 buffer、
QK/softmax、同步结构不变，只重排每个 lane 的 8 个输出维为四对
`(2*lane + 64*r, 2*lane + 64*r + 1)`（r=0..3）。PV 的 half2 下标改为 `lane + 32*r`，
地址 bank 为 `(j + lane) mod 32`，每个 32-bit 载入命中 32 个不同 bank；结果按
`__nv_bfloat162` 写到相同维位置（每 warp 写 64 个连续 dim）。每个输出维沿 key 的
`fmaf(p, v, acc)` 顺序不变，BF16 probe 逐位相同。同步覆盖非量化/量化 storage、
`kRotatedValues` 的 scratch 顺序、split partial 槽位和最终输出映射。

**资源（cuobjdump，Group8 non-split Shift6，旧→新 REG / SHARED）**：BFloat16 62→60 /
20608B；Bf16Packed 53→51 / 20608B；Float16 64→60 / 20608B；rk4v4 71→71 / 41216B（量化
storage 仍保留双 buffer）。occupancy 不变（非量化 4 CTA/SM、量化 2 CTA/SM）。

**微基准**：独立 probe（`perf-run/v100-kernels/sparse_group8_probe.cu`，BF16 paged
K/V、tokens=1024、kv_heads=2、每 token 256 selected blocks、first_position=2048，V100）
旧 PV 映射 vs 新映射：baseline 4.0169 / 3.7317 ms，stridedPV 3.5780 / 3.4612 ms
（−7%～−11%，两次都更快），**bitwise_diff=0 / 4,194,304 values**；日志
`perf-run/v100-kernels/r1_c1_sparse_probe_1024_256.log`。

**正确性**：`ninfer_sparse_attention_test` 全量 **PASS**（重编后 tests，含全部 11 storage、
split/whole、group8/6/4/12、bf16p escape/zero 等；日志 `r1_c1_sparse_test.log`）。

**端到端 8K ABBA（DLL 级，仅此改动；两边统一 `NINFER_BUILD_ID=9af225910` 重链 runtime
和 launcher 以匹配 build id）**：slim auto、budget/recall32768、archive393216、DFlash2 3、
max-new8，prompt_8k 8090 tokens，V100：
- bf16：base 2.88 / 2.87k，new 2.87 / 2.91k（均值 2.875→2.89k，约 +0.5%，范围重叠）；
- rk4v4：base 2.89 / 2.90k，new 2.91 / 2.92k（均值 2.895→2.915k，约 +0.7%，两次 new 均在
  两次 base 之上）；
- 两协议输出 SHA 分别保持 `07544D4130EA53B6` 与 `C94313B61DAEEAE7`，slots/hits/MTP 不变。
  增益仍小（处于/接近噪声边界），保留依据是逐位正确、资源下降、独立 kernel probe 实测
  −7~11%；不把它宣称成显著的端到端收益。日志 `perf-run/v100-kernels/r1_c1d_*`。

### 12.71 Sparse attention Volta mma.m8n8k4 Group8 独立原型（研究，产品未接入，2026-12-23 round 1）

**布局验证**：`perf-run/v100-kernels/mma884_layout_test.cu` 在 V100 上验证
`mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32`：每个 quad pair
`q=(lane>>2)&3` 独立算一个 8×8×4；A 行/ B 列 local = `(lane&3)+4h`（h=lane>>4）；
累加器 i 的行 `(lane&1)+(i&2)+4h`、列 `(i&4)+(lane&2)+(i&1)`；`a0/a1` 装
`(k0,k1)/(k2,k3)`，`b0/b1` 同样 `(k0,k1)/(k2,k3)` 时 bad=0（另一交错顺序 bad=256）。

**原型核**（`perf-run/v100-kernels/sparse_group8_mma884_probe.cu`，standalone，尚未接产品）：
- CTA=(token,kv_head)，**8 warps**，每 CTA 256 threads，静态 shared 42560B，ptxas
  **119 regs / 0 spill / 2 CTA per SM**（V100 96KiB carveout，16 warps/SM）；
- **QK**：256 K 维按 warp 分 8 片（每 warp 32 维），每片内 8 个 k=4 step ×
  two-part FP16 Q（`q_hi = rn_fp16(x)`, `q_lo = rn_fp16((x-q_hi)*2^12)`）各一条 mma884；
  四个 quad pairs 共用同一组 8 行 query（A mirrored）、各负责 8 个 keys，故 1 条指令
  天然覆盖 Group=8 × 32 keys × k=4，无 16 行半行浪费。每 warp 写 partial[8×32] FP32
  （`hi + lo/4096`），CTA 归约后做 FP32 softmax。
- **online softmax**：规则化后的 warp-per-row（warp w = query row w，lane = 32 个 key），
  running_max/running_sum 留 FP32 寄存器；P 写为 two-part FP16（p_hi + p_lo*2^-12）。
- **PV**：256 输出维按 warp 分 8 片（每 warp 32 维，四 quad pairs 各 8 dims）；A=P
  8×4，B=V 4×8，每 tile 8 个 k=4 step，高/低 part 分别累加在 FP32 `acc_hi[8]` /
  `acc_lo[8]`（每 lane 16 个 float），每 tile 按在线 correction 重缩放，最后
  `acc_hi + acc_lo/4096` 再除以 FP32 running_sum。K/V 仍按原分页 block_table gather 到
  两个 shared tile（32×258 halfs），未解决范围回退/产品 split 路径。

**精度/微基准**：相同输入（FP32 pre-rotated Q、分页 FP16 K/V，tokens=1024、kv_heads=2、
每 token 256 selected blocks、first_position=2048）对比产品同语义 scalar 参考（FP32 Q
shared + FP16 双 buffer + 同 stridedPV）：mma884 vs scalar **max_abs=6.71e-7、
rms=4.34e-8、max_ref=0.220、nonfinite=0**；耗时 scalar 4.1228 / 3.9654 ms →
mma884 2.3683 / 2.1524 ms（**1.7–1.85×**）。日志
`r1_c2_mma884_probe_1024_256.log`。下一步：接入产品 quantized storage（优先 rk4v4，
复用 decode_key/decode_value 和 Hadamard 后的查询 staging），处理范围缩放/饱和/回退、
split/rotated-values 路径，再做 oracle 与端到端 ABBA；本原型不改产品默认路由。

### 12.72 Sparse attention Group8 接入 Volta 原生 mma.m8n8k4（rk4v4 +7.3%、fp16 +2.1%，2026-12-23 round 2）

**产品接入**（`src/ops/sparse_attention/sparse_attention.cu`）：
- 新增 `VoltaShared`、`volta_stage_kv`、`sparse_attention_volta_kernel<Split, Storage, Shift>`
  与 `launch_volta_native`。`launch_group` 在 `DeviceTier::Volta && Group==8 && Storage` 为
  Float16 或任一经 `decode_key/decode_value` 解码为 FP16 的 quantized storage（rk4v4、
  rk8v4、nvfp4、k8v4、int8、fp8、rk4v4-e8、rk2v4-e8、rotated-e8）时走原生 mma；
  BFloat16/Bf16Packed 保留 scalar（直接 BF16→FP16 可能丢指数范围），Mxfp8 不支持。
- 非 split（prefill 主路径）与 tokens<=8 split 均走原生；split 仍由既有
  `sparse_attention_merge_kernel` 合并（原生 kernel 对空/非空 split 都在循环后写齐
  max/sum 与 partial 零位，避免 stale workspace；初版把 max/sum 写在 tile loop 内，导致
  空分片不写，已在完整 oracle 前修正）。

**布局与数值**：
- CTA=(query token, KV head)、8 warps；QK 8 warps 按 K 维各 32 分片，每个 k=4 step 对
  QK 高/低 part 各一条 mma884；每 warp 四个 quad pair 各负责 8 keys，A mirrored 同一组
  8 行 query，让 Group=8 正好填满一个 m8 矩阵。partial[8 warps][8×32] FP32 在 shared
  归约后由 FP32 warp-per-row online softmax 处理（warp w=query row w，lane=key）。
- PV 8 warps 按输出维各 32 分片，四 quad pair 各 8 dims；A=P 的 hi/lo two-part FP16，
  B=V（shared 32×258 half，从分页 block_table gather/量化解码）四行 16-bit 组装；每个
  lane 8 个 FP32 acc 的 hi/lo 两套累加器每 tile 按 row correction 重缩放，最后
  `acc_hi + acc_lo/4096` 再除 FP32 running_sum。
- 量化 storage 的 BF16 query 先在 FP32 `normalized_hadamard_d256_inplace` 旋转，再按每个
  query row 的最大绝对值取 `frexpf` 指数（clamp [-120,127]），乘 2 的幂把该行缩入
  FP16 安全指数带，写入复用 KV buffer 的 FP32 scratch，随后每 warp 把自己 32 维 k-slice
  拆成 hi/lo 两个 FP16 寄存器；softmax 中乘回 `query_scale * scale`。这样 BF16/Hadamard
  后的 FP32 值不会在 FP16 上溢/下溢。NVFP4/K8V4 的 rotated values 在末尾通过同一 scratch
  做 row-wise inverse Hadamard。

**资源（cuobjdump，Group8 non-split Shift6）**：rk4v4 REG114 / split REG118，
shared 42560B，STACK0/LOCAL0；其余 storage REG 111–126，均 shared 42560B；
V100 96KiB carveout 下 2 CTA/SM（16 warps/SM）。BF16/Bf16Packed scalar kernel 资源不变。

**正确性**：
- 修复后重编的 `ninfer_sparse_attention_test` 全量 **PASS**（11 种 storage、split/whole、
  group8/6/4/12、Tensor并行 kv_heads=1、rotated-values、bf16p escape/zero；
  日志 `perf-run/v100-kernels/r2_c2_sparse_test.log`）。
- `tests/ops/test_sparse_attention.cpp` 新增 query 范围覆盖：q 乘 `2^16`（超 FP16 max）、
  `2^-20`（FP16 normal 以下）、全零 q；覆盖 rk4v4 split/wide 与 Float16 split。
  完整 oracle（含新用例）**PASS**（rc=0，日志
  `perf-run/v100-kernels/r2_c2_sparse_test_range.log`）：确认 per-row 2 的幂缩放、
  hi/lo 分段与全零行的 uniform-softmax 边界均正确。

**端到端 8K CLI ABBA（DLL级，base=§12.70 C1 runtime，new=本改动，同 clean build id，
slim auto、budget/recall32768、archive393216、DFlash2 3、max-new8、prompt8090）**：

| KV | 版本 | 两次 prefill tok/s | 均值 | 相对 |
|---|---|---:|---:|---:|
| rk4v4 | base (C1) | 2.89 / 2.89k | 2.89k | |
| rk4v4 | new (mma884) | **3.10 / 3.10k** | **3.10k** | **+7.3%** |
| fp16 | base (C1) | 2.83 / 2.86k | 2.845k | |
| fp16 | new (mma884) | **2.92 / 2.89k** | **2.905k** | **+2.1%** |

两格式输出 SHA 均保持 `C94313B61DAEEAE7`（rk4v4）/`07544D4130EA53B6`（fp16），slots/hits
相同；decode/MTP 在不同接受的轨迹与单次启动噪声间波动（rk4v4 base 59.8→new 64~66，
fp16 MTP 33.3%→66.7%），但 prefill 在两次 new 都稳定高于两次 base。日志
`perf-run/v100-kernels/r2_c2_{base,new}_{A,B}_{rk4v4,fp16}.log`。

### 12.73 GDN two-stage prepare：BF16 指数缩放后上 Volta FP16 mma884（2026-12-23 round 3）

**目标与范围**：本轮先改 two-stage 的 `prepare_kernel`（QK/KK 两个 16×16×128 小 GEMM）；
`recurrence.cu` 的 TF32/BF16 模拟矩阵乘仍是后续（C3 保持 active）。两者共用同一个
`QkChunk` BF16 语义边界，prepare 的产物仍与旧路径逐位一致的 BF16 写入 workspace。

**实现**（`src/ops/linear_attention/gated_delta_net/two_stage/prepare.cu`）：
- 先把 q/k 按原路径规约/归一化并四舍五入到 BF16，再把该**已经表示的 BF16 值**按行转成
  FP16 副本 `qf/kf[16][128]`（只影响 sm_70 镜像；其他架构的 PrepareShared 和代码路径
  不变）。
- 行缩放：每 16 个线程负责一行 128 维，求最大绝对值 `mx`，`frexpf(mx,&e)` 后乘
  `2^(14-e)` 把该行最大值放到 `[2^13,2^14)`；BF16 只有 7 个显式尾数位，缩放后只要仍是
  FP16 normal 就无损，可覆盖相对最大值约 27 个二进制数量级。产物乘回 `2^(e-14)`
  （每行 `q_undo/k_undo`，用 `ldexpf` 精确恢复指数）。
- 安全/回退：max 为 0 的零行取 factor1；非有限 max、指数超出 `[-113,128]`、或任何
  非零 scaled 值掉出 FP16 normal（`<2^-14`）时，`__syncthreads_or` 置位，
  **整块回退**到原 emulated `mma_bf16` 路径，保持极值输入的数值/范围语义。
- 原生路径：`prepare_mma884_f16` 以 `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32`
  计算；warp0 用 A=K、warp1 用 A=Q，四个 quad pair 分别覆盖输出四个 8×8 象限
  （q0..q3 = rows0-7/rows8-15 × cols0-7/cols8-15），B 都来自 K；每个 k=4 step 一条
  mma，128 维共 32 条。输出按 `ldexpf(prod[i], undo_a[rr]+k_undo[cc])` 还原真实点积，
  再按原 lower/mqk 三角与 decay 逻辑写入 shared。BF16→FP16 无损时是精确表示后的
  FP32 累加，仅改变 tensor-core 求和顺序。

**资源（cuobjdump，sm70）**：`prepare_kernel<false/true>` REG62 / SHARED19968B
（旧 shared11648B；新增 qf/kf 8KiB + undo 128B）；`__launch_bounds__(256,2)` 仍 2 blocks/SM，
STACK/LOCAL 0。

**正确性**：重编后 `ninfer_gated_delta_net_two_stage_test` 全量 **PASS**（rc=0）：
chunked-normalized out 最大 rel_l2=0.004444583948（旧0.004445343019，limit0.006）、
state=0.003556638468（limit0.0045）；chunked-raw out=0.0034597923、state=0.002350088714
（与旧逐位相同）；recurrent 各项与旧一致；`ninfer_gdn_state_fp16_test` PASS。
日志 `perf-run/v100-kernels/r3_c3_gdn_two_stage_test.log`、`r3_c3_gdn_state_fp16_test.log`。
说明：fallback 分支已实现并编译进 sm70 kernel，现有回归用例主要走安全快路径；单独强制
极值触发 fallback 的测试留待 recurrence 同批补齐。

**性能（V100，CUDA Graph cold-L2，`NINFER_GDN_TWO_STAGE=1 NINFER_GDN_VALUE_TILE=32`，
`ninfer_gated_delta_net_bench --chunked-only --qk-heads16 --value-heads32`）**：
- T=1024：1520.640/1520.640µs（round1 基线，DV32） → **1492.992µs**（−1.8%，min1490.944）；
- T=2048：3011.584/3009.536µs（历史基线） → **2958.336µs**（−1.77%，min2953.216）。
  T1024/T2048 改善幅度稳定，与 prepare 小 GEMM 占比较小一致。

**端到端 8K ABBA（DLL级，base=C2 runtime，new=prepare TC runtime，同为 clean
`9af225910`，slim auto rk4v4 maxnew8）**：base 3.13/3.04k、new 3.15/3.15k（均值
3.085→3.15k，+2.1%，但 base 两次范围较宽，e2e 噪声大于微基准的稳定 −1.8%）；输出 SHA
均 `C94313B61DAEEAE7`，slots/hits 不变。日志 `perf-run/v100-kernels/r3_c3p_*`。

**下一步**：把 recurrence.cu 的 TF32/BF16 模拟 MMA 换成原生 FP16 mma884：先验证
snapshot/delta/solve/mqk/K/Q 的分块 2 的幂缩放与 FP16 精度（TF32 与 FP16 同 10-bit
尾数、BF16 更窄），为每类 operation 加范围/饱和检测与 FP32 emulated fallback，再以
two-stage oracle、microbench、8K ABBA 验证。

### 12.74 GDN recurrence 原生 FP16 mma884 状态更新试验（负结果，已回退，2026-12-23 round 4）

**尝试**（在 `recurrence.cu` 的 `chunk_recurrence_kernel<32>` 加 `VoltaState` 模板分支，
仅 V100 DV=32 启用；完整失败尝试副本在
`perf-run/v100-kernels/recurrence_volta_state_attempt_r4.cu`）：
- 把 FP32 master state 从旧 m16n8 片段布局改为每 warp 两块原生 mma884 tile：
  32 keys × 8 values；状态更新时复用 `sm.snapshot` 存放 Kt[128][18]/Bt[32][18] half
  转置与缩放 scratch；
- 仅替换 `S^T = decay*S^T + K^T diag(suffix) Delta` 这一状态更新；prediction/history/
  solve/mqk/output 仍走原 TF32/BF16 模拟路径。K 从 BF16 直接转 FP16 并检查
  overflow/underflow-to-zero；B=BF16(suffix*Delta) 按 value 列用纯位运算
  `recurrence_b_scale` 取 2 的幂（max→[2^13,2^14)），计算后用 b_scale 乘回；
  不安全/非有限/指数越界时整块走 FP32 FMA fallback（保持 B 的 BF16 舍入）。
- 初版全局 K 缩放 + B 列缩放 + `__syncthreads_or(fallback)` 实现后 **两次 two-stage
  oracle 均 PASS**（之前曾因 `bt = kt + kChunkSize*18` 偏移少算 128→16 行导致
  kt/bt 重叠而失败，修正为 `kStateDim*18` 后通过）；native fallback=0（常规基准
  kmax≈0.163、bmax≈0.322）。为使 scratch build 轻量又试了 K 直接转换、B 只做列缩放
  的简化版（该简化版未再跑完整 oracle，因为性能已明确负向）。

**性能（V100，T=1024，H_v32，DV32，cold-L2 graph）**：
- 原 emulate 基线（round3 prepare 已启用）：**1492.992µs**；
- 原生状态更新版本（launch_bounds min2，REG128 / STACK112 / 108B spill）：
  **2281.472µs（+53% 回归）**；
- 放宽为 min1 去 spill：REG181 / STACK0，占用率降为 1 CTA/SM → **3259.392µs**；
- 强制 fallback FP32 FMA（仍有 scratch build 与屏障）：**3443.712µs**。
  结论：仅换状态更新这一子 GEMM 不划算——新增 K/B 转置+缩放 scratch build、
  两次全 CTA 屏障、register pressure/spill 以及失去旧路径中 warps 0-3 与 4-7 的
  输出/状态更新重叠，成本远超自然状态更新的收益。

**处置**：完整回退 `recurrence.cu`（`git checkout` 恢复，保留尝试副本与日志
`r4_c3b_*`）；重编后 `ninfer_gated_delta_net_two_stage_test` 再次 **PASS**，T1024
微基准恢复 **1492.992µs**（`r4_c3b_restored_T1024.log`、`r4_c3b_gdn_restored_test.log`）。
后续若继续 C3b，需要**全 kernel 原生重排**（在 stage 加载时就写出缩放 FP16 layout，
避免每 chunk 再扫 K/B、不留两套 state 布局/不额外加屏障），而不是局部替换状态更新；
该负结果与 round1 WMMA 原型同样说明局部单 GEMM 改写不足以抵消布局转换成本。

### 12.75 GGUF Q8_0 decode GEMV：FP16-fragment + mma.m8n8k4 原型与逐位 CPU fallback（2026-12-23 round 5）

**原型**（`perf-run/v100-kernels/gguf_decode_mma884_probe.cu`，standalone，未接产品）：
- 表示：Q8_0 block = binary16 `d` + 32 个 signed int8 码；激活用 q8_1-like
  int8 码/每32值 binary16 scale；输出 FP32。
- GPU：每个 block 8 warps 分担 K 切片，warp 以 mma884（32 rows × 8 token columns）
  每 32-value slice 求精确整数点积（int8 码转 FP16 用 `__byte_perm` magic+`__hsub2`
  位技巧，无 int→float→half 链）；每 slice 的
  `prod = __fmul_rn(__fmul_rn(d_w, d_a), float(integer_dot))` 在各输出上按 slice 升序做
  `__fadd_rn`，再按 split-warp 0..7 升序合并。每输出结果与归约顺序确定。
- CPU fallback：实现同一 `d_w,d_a` 乘法顺序、同 split-warp/slice 升序与 FP32 RN 加法
  （`hmul/hadd` 防 contraction）。

**正确性**：2048×2048 Q8_0（64 slices，随机 int8 码/scale，T=1/2/4/8）
**GPU mma884 vs CPU fallback bit_diff=0（全部输出 float 位级相等）、max_abs=0**；
覆盖 8 split warps 的部分和合并顺序。日志 `r5_c4_q8_tc_probe2.log`。

**小 batch 性能（T=1/2/4/8，2048×2048，V100）**：

| T | 现有 vector/DP4A 基线（`ninfer_gguf_linear_bench --format q8_0`） | 本 mma884 原型 | 相对 |
|---:|---:|---:|---:|
| 1 | 21.5 µs (207 GB/s) | 62.84 µs (70.9 GB/s) | 慢 2.9× |
| 2 | 22.5 µs (198 GB/s) | 64.20 µs (69.4 GB/s) | 慢 2.85× |
| 4 | 24.6 µs (181 GB/s) | 67.28 µs (66.2 GB/s) | 慢 2.73× |
| 8 | 25.6 µs (174 GB/s) | 73.76 µs (60.4 GB/s) | 慢 2.88× |

基线日志 `r5_c4_q8_0_baseline.log`；原型 ptxas 55 regs / 0 spill / 8192B shared。
**归因与处置**：原型每 lane 负责一个 A 行，32 lanes 同时读32个相邻权重行（行步长
2176B），全局权重访问几乎完全非合并，实测仅 60–71 GB/s；同时 T≤8 时 mma884 的8个
输出列有 8/T 浪费、每 slice 的权重解码/缩放/累加开销无法摊薄。小 batch TC 在此
GEMV 形状**尚未显示收益**（测量表明 T=1..8 均慢约3×），不接产品；下一步若要继续 C4，
必须先用 shared 协作合并加载/转置权重再喂 A 片段，并单独比较 T=1/2/4/8（尤其 T≥4）
的收益，同时保留本原型验证过的确定归约 CPU fallback 顺序。

### 12.76 Q8_0 decode GEMV 的 shared 协作合并权重加载与冷 L2 小 batch 实测（2026-12-23 round 6）

**改动（同一 standalone probe `gguf_decode_mma884_probe.cu`，未接产品）**：
- 用 `wstage[32 rows][8 slices × 34B = 272B]` 共享缓冲：每 CTA 每次把32行的连续8个
  Q8_0 slice（每行272B=17个uint4，整行连续，避免原每 lane 读不同行的2176B步长）
  由全部256线程以 `uint4` 协作合并读到 shared；每个 split-K warp 取自己那一片 slice
  的块（lane 仍负责一个 A 行），解码→mma884→FP32缩放/累加。每步共544个uint4/CTA。
- 由于8 warps 交错分担 slice（warp w 负责 s=w,w+8,w+16...，每个 warp 内按 s 升序
  累加，最后按 warp 0..7 升序合并），CPU fallback 同步改为相同 slice/warp 顺序；
  `hmul/hadd` 保持逐位舍入。
- **正确性**：三种形状、T=1/2/4/8 全部 **bit_diff=0、max_abs=0**（新增 staged 版本
  2048×2048 / 2048×512 / 512×2048 冷L2日志
  `r6_c4_q8_tc_staged_cold_*.log`）。

**性能（V100，256MiB evict cold-L2，每样本 event；与 `ninfer_gguf_linear_bench --format q8_0`
同口径）**：

| shape | T | vector baseline | staged mma884 | 相对 |
|---|---:|---:|---:|---:|
| 2048×2048 | 1 | 21.5 µs | 31.74 µs | 慢 1.48× |
| 2048×2048 | 2 | 22.5 µs | 32.77 µs | 慢 1.46× |
| 2048×2048 | 4 | 24.6 µs | 34.82 µs | 慢 1.42× |
| 2048×2048 | 8 | 25.6 µs | 41.98 µs | 慢 1.64× |
| 2048×512 | 1 | 17.4 µs | **15.36 µs** | **快 1.13×** |
| 2048×512 | 2 | 17.4 µs | **15.36 µs** | **快 1.13×** |
| 2048×512 | 4 | 18.4 µs | **16.38 µs** | **快 1.12×** |
| 2048×512 | 8 | 21.5 µs | **18.43 µs** | **快 1.17×** |
| 512×2048 | 1 | 18.4 µs | 31.74 µs | 慢 1.72× |
| 512×2048 | 2 | 17.4 µs | 31.74 µs | 慢 1.82× |
| 512×2048 | 4 | 19.5 µs | 34.82 µs | 慢 1.79× |
| 512×2048 | 8 | 23.6 µs | 40.96 µs | 慢 1.74× |

（warm-L2 staged 2048×2048 为 23.96/24.47/27.31/33.69µs，不可与 cold-L2 vector 基线直接
比较；正式表均用冷 L2。）staged 版本把原未合并原型从 ~63–74µs 降到 ~24–42µs（warm/cold），
并在 **Qwen4 MoE down 形状 2048×512** 上出现正向收益（T1–T8 +12–17%），但其余形状仍
负向（1.42–1.82×）。原因：grid=ceil(rows/32) 对 rows512 只有16个 block，远少于80SM；
rows2048时为64 blocks仍只覆盖64SM，且每 slice 的8列 tile 与解码/缩放开销在 T 小时占
主导。

**结论/边界**：FP16-fragment + mma884 decode GEMV 可以做到与 CPU fallback **逐位一致**，
且在特定小 batch 形状（2048×512 down projection）上冷L2快约12–17%；但大多数测试形状
仍慢于现有 vector/DP4A，且尚未完成产品级 decoder/多形状集成与 CPU fallback 接线。
不修改产品默认路由；C4 保持待继续（下一步可在 rows小场景用更细行/ K 切分提高 block
数，或仅对2048×512这类形状做 opt-in 并接入 `gguf_expert_cpu` 的同顺序 fallback）。

### 12.77 Q8_0 decode GEMV 的 CTA 级 split-K（grid 增并行）试验（2026-12-23 round 7）

**改动**（standalone probe，未接产品）：增加 `cta_split` 参数，把8-slice chunk 分摊给
`gridDim.y` 个 CTA（CTA c 处理 chunk c, c+cta_split,...；每 CTA 内8 warps 各取 chunk
中一片 slice，CTA 内先归约，再写 global partial[cta]）；第二 kernel
`reduce_cta_partial_kernel` 按 cta=0..split-1 升序 `__fadd_rn` 合并。CPU fallback
同步改为完全相同的 cta→warp→slice 顺序，全部结果仍 **bit_diff=0 / max_abs=0**。

**cold-L2 性能（µs；vector baseline 见 §12.76）**：
- 512×2048（rows512，原 split1 grid16 只覆盖16 SM）：cta_split=4 grid64 →
  T1/2/4/8 = **20.48/20.48/21.50/22.53**，比 split1 的 31.74/31.72/34.82/40.96 快约
  1.55–1.82×；相对 vector 基线（18.4/17.4/19.5/23.6）仅 **T8 快约4.5%**，T1–4 仍慢
  10–18%。
- 2048×2048：cta_split=2 grid128 → 28.67/29.70/32.77/38.91（比 split1 的
  31.74/32.77/34.82/41.98 快约8–11%），cta_split=4 → 30.72/30.72/32.77/38.91；
  均仍慢于 vector 基线（21.5/22.5/24.6/25.6）约1.3–1.5×。
- 2048×512：cta_split=2 反而从 split1 的 15.36/15.36/16.38/18.43 变慢到
  18.43/19.46/19.46/21.50（额外 partial write + reduce launch 抵消并行收益），故该形状
  保持 cta_split=1（仍快于 vector 12–17%）。

**结论**：CTA split-K 能恢复小 rows 形状的并行度（512×2048 明显改善），但多一次
global partial+reduce launch；QC 结论形状相关：**2048×512 split1 为正，512×2048 仅
T8 微正，2048×2048 仍负**。日志 `r7_c4_q8_tc_staged_cold_*`。仍不修改产品默认路由；
C4 可判定为“原型 + CPU 同结果 fallback + 小 batch 分形状测量”已交付，产品化 opt-in
仅对 2048×512 down 形状有明确价值，是否接入需与多格式 decoder/CPU fallback 工作量一起决定。

### 12.78（round 9 负结果复测）GDN recurrence 原生 state-update：隔离 fallback 降 spill 仍慢

在 §12.74 的原型副本上再次试验：把极端范围 FP32 fallback 拆成 `__noinline__` 设备函数
`recurrence_state_element`（按元素调用，减少 inline 分支对热路径的寄存器压力），恢复
`__launch_bounds__(...,2)`，其余沿用 B 列位运算 2 的幂缩放 + K 直接转换版本。
ptxas 从 REG128/STACK112（108B spill）降到 **REG128/STACK88**，但 T1024 cold graph：
**2298.880 µs**（基线1492.992µs，仍 +54% 回归）；回退后重测恢复 **1491.968µs**。
说明 spill 不是主因：新 state layout 的 snapshot 写出 bank 模式、每 chunk K/B scratch
build+屏障以及寄存器压力下的指令调度损失，使局部替换依然不划算。尝试副本保存
`perf-run/v100-kernels/recurrence_volta_state_attempt_r9.cu`，日志
`r9_c3b_restored_T1024.log`；产品 `recurrence.cu` 完整恢复，保持原有 emulated 路径。

### 12.80 四项 Volta TC 路线最终收口（goal-036d2da7，2026-12-23）

| 项 | 结果 | 证据 |
|---|---|---|
| 1 sparse scalar PV 重组 | 已落地：PV lane 重排消除4-way bank conflict，逐位一致，probe −7~11%，8K rk4v4 +0.7%（噪声附近） | §12.70，r1_c1_* |
| 2 sparse 原生 mma.m8n8k4 Group8 | 已落地：Float16+9 quantized storage，two-part Q/P+FP32 online softmax+per-row 2的幂缩放，oracle PASS；8K rk4v4 **+7.3%**、fp16 **+2.1%** | §12.71–72，r2_c2_* |
| 3 GDN recurrence/prepare FP16 TC | prepare 已落地：BF16 行缩放+原生 mma884+范围/整块回退，two-stage oracle PASS，T1024 **−1.8%**、T2048 −1.77%；recurrence 两次 local state-update 原型（含 noinline fallback 降 spill）仍 +54% 回归并完整回退，保留 emulated 路径 | §12.73–74、§12.78，r3/r4/r9_* |
| 4 GGUF decode TC 空缺 | Q8_0 standalone GEMV 原型 + 逐位 CPU fallback + cold-L2 分形状测量：2048×512 T1–T8 mma884 15.36–18.43µs vs vector17.4–21.5µs（**快1.12–1.17×**）；512×2048 仅T8微正；2048×2048 慢1.3–1.5×；未接产品默认 | §12.75–77，r5/r6/r7_c4_* |

回归：`ninfer_sparse_attention_test`（含 range/zero）、`ninfer_gated_delta_net_two_stage_test`、
`ninfer_gdn_state_fp16_test` 当前有效产品源码下均 PASS；`git diff --check` 干净；未创建 commit。
遗留风险/边界：C3b recurrence 未获得正向 FP16 TC 产品路径（只有 prepare 生效），需全 kernel
原生重排才可能改变；C4 仅原型，产品化需多格式 decoder 与 `gguf_expert_cpu` 同顺序 fallback；
prepare 极值 fallback 分支尚无强制触发单测；构建使用强制 clean-id `9af225910` 做 DLL ABBA
（实际源码 dirty）。

### 12.81 C3b GDN recurrence 全 kernel 原生 Volta FP16 mma884 重排（正向，2026-12-23 round 12）

**用户要求继续 C3b 全 kernel 原生重排**后新增 `two_stage/recurrence_volta.cu`
（`launch_recurrence_volta32`；`launch_recurrence` 在 `value_tile==32 && Volta` 时路由，
旧 emulated kernel 保留给其他 tier/DV 或回退历史；新增 `gated_delta_net/two_stage/launch.h`
声明、`linear_attention/sources.cmake` 源条目）。

**设计（DV=32, 8 warps/CTA, VEXT 44800B, REG112, 2 CTA/SM）**：
- master state 常驻寄存器，新布局为每 warp 两块32keys×8values原生 tile（warp w: key block
  w&3, value half w>>2），snapshot/final store 直接对应。
- 全 chunk 的五个矩阵乘都在原生 mma.m8n8k4 上完成：
  * `P = K·S` 与 `H = Q·S`：4+4 warps，每个 warp 负责一个16-value chunk × 半个 K(64 keys)
    的16×16输出（四 quadrants），16 个 k=4 step 共16条 mma；raw partial 存
    `p_part[4][256]`/`h_part[4][256]`，按 key-half 相加后还原 P/H。
  * `delta = value - prefix·P`；`R = solve·delta`：2 warps×4 mma；`MQ = mqk·R`：2 warps×4
    mma；输出 `scale*(prefix·H + MQ)` BF16写回。
  * state update `S = decay·S + K^T·diag(suffix)·R`：8 warps×2 value chunks×4 mma884，
    直接累加到 FP32 vstate。
  * shared 复用：P/H 阶段同时用 qh/kh/kt/s_t/p_part/h_part；H total 放进 `kh` 区域；R total
    放 `h_part`；mqk total 放 `delta`；solve/delta_t/mqk_h/r_t 与 BT 复用 s_t/kh 区域，峰值
    shared 44800B（96KiB carveout 下 2 CTA/SM）。
- **范围/回退**：Q/K/snapshot/solve/delta/mqk/R 直接转 FP16 前检查 half overflow/nonfinite
  以及每线程局部最大值 `<2^-20`（整块小到失去 FP16 表示），state update 的 B 检查 half
  溢出/非有限；任一步不安全则调用 `__noinline__ volta_fallback_chunk`：用 FP32 FMA 重算
  **整个 chunk**（prediction/history/delta/R/MQ/output/state update，保留 B 的 BF16 舍入），
  覆盖输出与状态后继续下一 chunk，保证极值范围语义。fallback 也复用同一 vstate 布局。
- **初始 direct-conversion 版本实测 1713~1747µs（慢于旧 1493）**，去掉逐矩阵 block-wide
  max/缩放阶段改为直接 FP16 转换 + 快速范围检查后，原生 kernel 到 **959µs**；证明此前
  block 级缩放/多次全 CTA 屏障是主要成本，而全 kernel 原生重算本身大幅优于模拟 FMA。

**正确性**：
- `ninfer_gated_delta_net_two_stage_test` 全量 **PASS**（rc=0）：
  chunked-normalized out max rel_l2=0.004444583948（limit0.006）、state=0.003556638468
  （limit0.0045）；chunked-raw out=0.003241119221（旧0.0034597923，略降）、
  state=0.002350088714；recurrent profiles 不变。
- 新增 `InputPattern::TinyState`（state×2^-24，触发 Volta fallback）用例
  `"tiny state fallback" H=16/32 T=65`，oracle PASS，heads_checked 增加、fallback 路径
  被强制覆盖。
- `ninfer_gdn_state_fp16_test` **PASS**（OK FP16 GDN state tracks FP32 over 4096 tokens）。
- 日志：`r12_c3b_volta_test.log`、`r12_c3b_volta_test_tiny.log`、
  `r12_c3b_gdn_state_fp16_test.log`。

**性能（V100，two-stage bench cold-L2 graph，NINFER_GDN_TWO_STAGE=1 VALUE_TILE=32）**：
- T=1024：旧（prepare TC 后）**1492.992µs** → 全原生 **959.488µs（−35.7%，min952.320）**；
- T=2048：旧 **2958.336µs** → 全原生 **1891.328µs（−36.1%，min1885.184）**。
- 端到端 8K CLI ABBA（slim auto rk4v4 maxnew8，base=C3a runtime `runtime_r3_c3prepare_clean.dll`，
  new=`runtime_r12_c3b_volta_clean.dll`，均 clean-id 9af225910）：
  base 3.07/3.07k → new **3.21/3.20k（约 +4.4%）**；输出 SHA 均
  `C94313B61DAEEAE7`，slots7080/hits98.3% 不变；日志 `r12_c3b_{base,new}_{A,B}_rk4v4.log`。

**结论**：全 kernel 原生重排解决了此前局部 state-update 负结果（新 kernel 完整覆盖五个
GEMM 并避免旧模拟路径的寄存器/布局转换成本），C3 recurrence 正向落地；后续 C5 全量回归
收口可复用本结论。
