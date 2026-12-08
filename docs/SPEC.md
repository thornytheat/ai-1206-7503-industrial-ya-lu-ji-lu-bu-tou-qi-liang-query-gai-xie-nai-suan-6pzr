# filter_cloth_query 技术与数据契约规范

## 1. 子包公开数据结构契约

### 1.1 `cloth_query_parser`
- `RawTextSpan`：`start_char: int`、`end_char: int`、`start_byte: int`、`end_byte: int`、`raw_slice: str`。约束：`0 <= start_char <= end_char <= len(original_text)`，且 `original_text[start_char:end_char] == raw_slice`，同时 `original_text.encode("utf-8")[start_byte:end_byte].decode("utf-8") == raw_slice`。
- `ParsedClothToken`：`normalized: str`、`raw_text: str`、`kind: str`、`span: RawTextSpan`、`flags: tuple[str, ...]`。
- `QueryParseResult`：`original_text: str`、`cleaned_text: str`、`tokens: tuple[ParsedClothToken, ...]`、`char_to_byte_map: tuple[int, ...]`、`anomalies: tuple[str, ...]`、`digest: str`。

### 1.2 `airperm_unit_norm`
- 透气量换算恒等式：标准压差 $\Delta P_{\text{ref}} = 125\,\text{Pa}$（$0.5\,\text{in H}_2\text{O}$）下，
  $$Q_{\text{L}\cdot\text{m}^{-2}\cdot\text{s}^{-1}} = Q_{\text{CFM}} \times 5.08000$$
  若来样标定压差 $\Delta P_{\text{obs}} \neq 125\,\text{Pa}$，按孔流平方根律折算：
  $$Q_{\text{ref}} = Q_{\text{obs}} \times \sqrt{\frac{\Delta P_{\text{ref}}}{\Delta P_{\text{obs}}}}$$
- 目数-微米换算：基于 20 目（850 μm）至 1200 目（10 μm）工业筛网分段对数线性插值。

### 1.3 `weave_syn_graph`
- `SynEdge`：`src: str`、`dst: str`、`weight: float`、`relation: str`、`polymer_tag: str`、`min_perm_l_m2_s: float`、`max_perm_l_m2_s: float`。
- Tarjan SCC 消环：若图存在节点数 $\ge 2$ 的强连通分量或自环，默认按字典序选取代表节点缩点并移除回边；严格校验模式下抛出 `CyclicRewriteGraphError(cycle_paths)`。
- 束搜索评分：序列长度为 $L$、累计对数得分为 $S$、惩罚系数 $\alpha \in [0, 1]$，归一化得分：
  $$\text{score}_{\text{norm}} = \frac{S}{\left(\frac{5 + L}{6}\right)^\alpha}$$
  同时阻断任意长度为 `no_repeat_ngram_size` 的重复子序列。

### 1.4 `acid_swell_guard`
- `PolicyWindow`：强制以 UTC 时间表示半开区间 `[start_utc, end_utc)`，满足 `start_utc <= eval_time_utc < end_utc` 视为生效。
- 区间重叠冲突判定：同材质策略 $A$ 与 $B$ 若满足 $\max(A_{\text{start}}, B_{\text{start}}) < \min(A_{\text{end}}, B_{\text{end}})$ 且 pH 域相交，则记入 `WindowOverlapConflict`。
- 溶胀错配规则摘要：
  - `PA`（锦纶）：`pH < 4.5` 触发强酸水解溶胀拦截 `ACID_HYDROLYSIS_SWELL_BLOCK`。
  - `PET`（涤纶）：`pH < 1.0` 或（`pH >= 10.5` 且 `temp_c >= 50`）触发强酸/强碱水解溶胀拦截 `PET_HYDROLYSIS_SWELL_BLOCK`。
  - `PP`（丙纶）：`temp_c > 95` 或强氧化性酸标签（`HNO3`/`OLEUM`/`AQUA_REGIA`）触发氧化热溶胀拦截 `PP_OXIDATIVE_THERMAL_BLOCK`。

### 1.5 `filter_prob_cal`
- 极值平移 LogSumExp：给定向量 $x = (x_1, \dots, x_n)$ 与温度 $T > 0$，令 $z_i = x_i / T$、$m = \max_j z_j$：
  $$\text{LSE}(z) = m + \ln \sum_{i=1}^n \exp(z_i - m)$$
  相对 60 位精度 `Decimal` 参考实现最大绝对误差容限 $\le 10^{-6}$。
- Helmholtz 自由能 OOD 判定：
  $$F(x; T) = -T \cdot \text{LSE}(x / T)$$
  当 $F(x; T) > \tau_{\text{energy}}$ 或最大校准概率 $< p_{\min}$ 时，置位 `is_ood = True` 并输出 `OOD_ENERGY_REJECT`。

### 1.6 `cloth_dict_rollout`
- SQLite 表结构：`cloth_edition_ledger`、`cloth_edition_events`、`cloth_rollout_snapshots`。
- 乐观并发锁：状态更新前在 `BEGIN IMMEDIATE` 事务内校验 `expected_version == actual_version`，不一致抛出 `StaleVersionConflictError`（HTTP 409）。
- 不可写路径降级：当目标 SQLite 文件无法创建或父路径被常规文件阻塞时，切换 `:memory:` 账本并返回 `fallback_mode = "MEMORY_FALLBACK"` 与警告码 `DB_PATH_UNWRITABLE_FALLBACK`。

### 1.7 `weave_trace_log`
- 链式哈希：`entry_hash = SHA256(canonical_json(entry_body) + "|" + prev_hash)`，创世前驱哈希为 64 个 `'0'`。
- 原子导出：写入同目录临时文件 -> `flush()` -> `os.fsync()` -> `os.replace()`。

### 1.8 `cloth_offline_eval`
- 指标定义：
  - $\text{MRR} = \frac{1}{r_1}$（首个相关命中排名 $r_1$）
  - $\text{NDCG}@k = \frac{\text{DCG}@k}{\text{IDCG}@k}$，其中 $\text{DCG}@k = \sum_{i=1}^{\min(k, |P|)} \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)}$
  - $\text{Recall}@k = \frac{|\text{TopK} \cap R^+|}{|R^+|}$
- 退化状态码：`EMPTY_RELEVANT_SET`、`EMPTY_PREDICTIONS`、`ALL_NEGATIVE_BUCKET` 均返回确定性数值 `0.0` 并在汇总中单独计桶，绝不抛出 `ZeroDivisionError`。

### 1.9 `eval_rollout_governance`
- 配对评测契约：同一 `comparison_id` 下，基线与候选词典必须对**同一批样本**与**同一标注修订号** `label_revision` 计分；无召回（空预测）查询以 `EMPTY_PREDICTIONS` 零分进入可引用分母，禁止剔除，另以 `zero_recall_rate` 显式披露。
- 标注生命周期：`eval_annotation_ledger` 每查询单行，`lifecycle ∈ {ACTIVE, WITHDRAWN}`，更正单调递增 `revision`；`eval_annotation_events.idempotency_key` 为唯一约束，同一键重放返回 `replayed=true` 且不产生新修订（同一笔标注更正重试只生效一次）。
- 引用与失效：报告与查询级引用持久化于同一 SQLite 库。撤回/更正事务（`BEGIN IMMEDIATE` + 进程内 `RLock` 串行化）提交时，同步把所有引用该查询的 `PUBLISHED` 报告级联置为 `INVALIDATED` 并写入 `invalidated_reason = LABEL_WITHDRAWAL|LABEL_CORRECTION:<query_id>`。
- 发布原子性：服务在同一把写锁临界区内完成"读标注快照 → 配对评分 → 发布提交"，并把评分时刻每个批次查询的 `(revision, lifecycle)` 快照传入发布事务；事务内逐查询复核：`ACTIVE` 标注的修订号或生命周期发生任何变化、或评分时已为 `WITHDRAWN`，整体回滚并抛 `CitationInvalidAtCommitError`（HTTP 409）。`MISSING`（未标注）在提交时仍缺失则允许发布，仅隔离其工况；若期间被补标则同样回滚。由此保证"撤回一旦生效，引用过它的旧结论不能再用于发版"，且并发下不存在撤回与发布交错成功。
- 工况（stratum）级裁决：任一查询出现 `LABEL_WITHDRAWN` / `LABEL_MISSING` / `EMPTY_RELEVANT_SET` / `ALL_NEGATIVE_BUCKET` 时，其所属工况整体判 `UNCITABLE` 并隔离，不参与汇总均值，避免略过难例把退步算成进步；其余标注齐全工况保持 `CITABLE`。报告顶层 `verdict` 仅在至少存在一个可引用工况时为 `CITABLE`，可引用工况清单显式列于 `citable_strata`。撤回生效后的批次必须剔除受影响工况后重建报告，系统不会静默丢弃撤回证据继续发布。
- 不可写路径降级与 1.6 一致：目标 SQLite 不可创建时切换 `:memory:`，返回 `fallback_mode = "MEMORY_FALLBACK"` 与 `DB_PATH_UNWRITABLE_FALLBACK` 告警。
