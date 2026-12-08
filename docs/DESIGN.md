# 工业压滤机滤布透气量查询改写与耐酸词典生效引擎 · 设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐（工业选矿脱水滤布检索理解与策略治理）
- 工程定位：纯 Python 3.11 标准库构建的多子包离线自足查询理解、图改写、耐蚀拦截与词典版本生效后端系统，使用 SQLite WAL 模式持久化词典版本台账并维持跨模块配置哈希一致性。
- 目标场景：选矿厂浓缩脱水车间工艺工程师输入混杂单位、工业俗称或错别字符的滤布检索请求时，系统将其解析并归一为标准透气量/孔径/编织特征，在消环约束下扩展等价工业牌号，拦截在强酸强碱或高温工况下发生溶胀水解的错配材质，并对候选排序得分做概率校准与分布外拒识。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `cloth_query_parser` | 混合编码清洗与字节/字符偏移保真分词 | `CLI expand` / `POST /api/query/expand` | `src/filter_cloth_query/cloth_query_parser/service.py` | `tests/test_cloth_query_parser.py` |
| `airperm_unit_norm` | 透气量换算、目数微米互转与织法分类 | `CLI expand` / `POST /api/query/expand` | `src/filter_cloth_query/airperm_unit_norm/service.py` | `tests/test_airperm_unit_norm.py` |
| `weave_syn_graph` | Tarjan 强连通消环与受限束搜索改写 | `CLI expand` / `POST /api/query/expand` | `src/filter_cloth_query/weave_syn_graph/service.py` | `tests/test_weave_syn_graph.py` |
| `acid_swell_guard` | 材质耐酸溶胀门控与半开时间窗校验 | `POST /api/guard/check` | `src/filter_cloth_query/acid_swell_guard/service.py` | `tests/test_acid_swell_guard.py` |
| `filter_prob_cal` | 平移 Softmax、温度校准与自由能拒识 | `POST /api/calibrate/score` | `src/filter_cloth_query/filter_prob_cal/service.py` | `tests/test_filter_prob_cal.py` |
| `cloth_dict_rollout` | SQLite 乐观锁发版灰度回滚与缓存失效 | `CLI rollout` / `POST /api/rollout/transition` | `src/filter_cloth_query/cloth_dict_rollout/service.py` | `tests/test_cloth_dict_rollout.py` |
| `weave_trace_log` | SHA-256 哈希链审计日志与原子导出 | `POST /api/trace/export` | `src/filter_cloth_query/weave_trace_log/service.py` | `tests/test_weave_trace_log.py` |
| `cloth_offline_eval` | MRR / NDCG@k / Recall@k 离线评测 | `CLI evaluate` / `POST /api/eval/run` | `src/filter_cloth_query/cloth_offline_eval/service.py` | `tests/test_cloth_offline_eval.py` |
| `eval_rollout_governance` | 标注生命周期、幂等更正撤回与工况级引用裁决 | `CLI governance-demo` / `POST /api/eval/governance/*` | `src/filter_cloth_query/eval_rollout_governance/service.py` | `tests/test_eval_rollout_governance.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| BOM、全角、零宽符、组合重音与四字节 Emoji 混排 | 字符归一后下标漂移，回切原文报错或错位 | 构造逐码点 `char_to_byte_map` 与归一化坐标映射表，还原原始 `[start_char, end_char)` 与 `[start_byte, end_byte)` | `src/filter_cloth_query/cloth_query_parser/service.py` | `tests/test_cloth_query_parser.py` |
| 同义词图存在互指环路或自环边 | 改写图遍历递归爆栈或束搜索复读死循环 | 采用 Tarjan 强连通分量缩点消环；束搜索实施 Wu 长度惩罚与 n-gram 重复阻断 | `src/filter_cloth_query/weave_syn_graph/service.py` | `tests/test_weave_syn_graph.py` |
| 词典策略时间窗边界重叠与跨时区表示 | 同一瞬间命中新旧两套耐酸限制策略 | 统一转 UTC 后按 `[start, end)` 半开区间判定，并前置检测同材质重叠冲突 | `src/filter_cloth_query/acid_swell_guard/service.py` | `tests/test_acid_swell_guard.py` |
| 极端 Logits 溢出与未校准分布外高置信误判 | `exp(±500)` 溢出为 NaN/Inf，随机噪声被高概率放行 | 采用局部最大值平移 LogSumExp/Softmax 并对齐高精度 Decimal；按温度校准与 Helmholtz 自由能阈值拒识 | `src/filter_cloth_query/filter_prob_cal/service.py` | `tests/test_filter_prob_cal.py` |
| 多客户端并发提交词典版本或回滚 | 陈旧版本覆盖新发布版本并沿用旧缓存 | SQLite WAL 事务内执行 `BEGIN IMMEDIATE` 与 `version_seq` 乐观锁比对，发版/回滚同步广播清除下游缓存 | `src/filter_cloth_query/cloth_dict_rollout/service.py` | `tests/test_cloth_dict_rollout.py` |
| 离线评测集中存在无正样本、空预测或全负分桶 | `IDCG=0` 引发除零或全负桶掩盖真实检索缺陷 | 显式划分 `EMPTY_RELEVANT_SET`、`EMPTY_PREDICTIONS` 与 `ALL_NEGATIVE_BUCKET` 三态并独立计数 | `src/filter_cloth_query/cloth_offline_eval/service.py` | `tests/test_cloth_offline_eval.py` |
| 标注撤回/更正与报告发布并发，旧结论被继续引用 | 撤回生效后引用它的报告仍用于发版，证据失真 | 标注台账、报告与引用关系同库存取，`RLock` 临界区覆盖"评分快照→发布提交"；撤回事务级联失效报告，发布事务携带评分时刻 `(revision, lifecycle)` 快照逐查询复核，撤回或漂移整体回滚（`CitationInvalidAtCommitError`，409） | `src/filter_cloth_query/eval_rollout_governance/store.py` | `tests/test_eval_rollout_governance.py` |
| 同一笔标注更正被超时重试重复提交 | 修订号被重复推进、报告被反复失效 | `eval_annotation_events.idempotency_key` 唯一约束，重放走同一事务回滚路径并回传首次结果（`replayed=true`） | `src/filter_cloth_query/eval_rollout_governance/store.py` | `tests/test_eval_rollout_governance.py` |
| 临近发版部分工况来不及补标 | 停用整份报告拖累证据齐全工况，或略过难例把退步算成进步 | 按工况（stratum）裁决：含任一不可引用查询的工况整体隔离并披露原因，齐全工况保持可引用，汇总均值只在可引用池上计算，空召回查询零分计入 | `src/filter_cloth_query/eval_rollout_governance/service.py` | `tests/test_eval_rollout_governance.py` |

## 4. 核心一致性与工程不变式
- **版本单调与缓存同步失效**：`cloth_dict_rollout` 每次状态跃迁（草稿发布、灰度调整、正式激活或回滚）都会在事务提交成功后计算新的 `config_hash`，并立即失效 `weave_syn_graph`、`acid_swell_guard` 与 `weave_trace_log` 持有的旧配置缓存。
- **有向无环依赖约束**：九个子包仅通过各自的 `__init__.py`、`contracts.py` 与 `service.py` 对外暴露能力，禁止跨子包穿透导入内部私有实现，顶层 `pipeline.py` 串联全流程。
- **引用可裁决不变式**：任何 `PUBLISHED` 报告在被查询时，其每条引用都必须能在标注台账中匹配到同修订号的 `ACTIVE` 标注；撤回/更正一旦提交，引用它的报告在同一事务内转为 `INVALIDATED`，且只有 `citable_strata` 内的工况允许进入发版证据汇总。
- **确定性与原子持久化**：不依赖随机种子漂移或外网接口；所有回执导出先写入同目录临时文件并执行 `os.fsync` 后再通过 `os.replace` 原子替换；SQLite 路径不可写时安全降级为内存模式并附带明确告警码。

## 5. 当前范围与运行边界
- 仅使用 Python 3.11 标准库离线运行，零第三方依赖，兼容 x86_64 与 Apple Silicon `linux/arm64` 容器环境。
- 当前耐蚀矩阵覆盖工业压滤常见 `PP`（丙纶）、`PET`（涤纶）、`PA`（锦纶/尼龙）、`PTFE`（聚四氟乙烯）与 `PVDF` 材质；非过滤压榨领域特种陶瓷膜与金属烧结网不在本引擎规则表内。
