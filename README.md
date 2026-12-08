> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# filter_cloth_query · 工业压滤机滤布透气量查询改写与耐酸词典生效引擎

面向选矿脱水工艺工程师的工业压滤机滤布检索预处理与耐酸碱词典版本控制后端引擎（Python 3.11 纯标准库实现，支持 CLI 子命令与 HTTP JSON API）。

## 核心业务场景

- **检索输入**：选矿脱水工程师输入的压滤机滤布目数、微米孔径、CFM / L·m⁻²·s⁻¹ 透气量俗称与编织牌号检索词（如 `750B丙纶斜纹 250目 18CFM 耐H2SO4`），以及耐酸碱化学溶胀词典灰度/正式版本。
- **处理产物**：无环且抑制重复循环的丙纶/涤纶编织改写有向图、基于半开时间窗与材质耐蚀矩阵的强酸溶胀错配拦截单、温度缩放校准与自由能分布外拒识评分、带版本哈希链的审计追溯回执，以及支持空正样本安全隔离的离线检索评测报告。

## 子包架构

- `cloth_query_parser`：BOM、全半角、零宽字符、组合附加符与多字节 Emoji 混合检索串分词，维护原始字符与 UTF-8 字节偏移精确映射。
- `airperm_unit_norm`：CFM、L·m⁻²·s⁻¹ 与压差换算，泰勒/国标目数与微米孔径插值互转，以及斜纹/缎纹/平纹与单复丝分类。
- `weave_syn_graph`：基于 Tarjan 强连通分量检测的同义词图消环、长度归一化与 n-gram 重复抑制束搜索改写规划及配置指纹缓存。
- `acid_swell_guard`：PP / PET / PA / PTFE 在不同 pH 与浆液温度区间下的耐酸溶胀门控、UTC 半开时间窗 `[start, end)` 校验及生效窗口重叠冲突检出。
- `filter_prob_cal`：极值平移 LogSumExp / Softmax（±500 稳定并对齐高精度 Decimal 参考值）、温度缩放校准及 Helmholtz 自由能 OOD 拒识。
- `cloth_dict_rollout`：基于 SQLite WAL `BEGIN IMMEDIATE` 乐观版本锁的词典发布、灰度与回滚控制，并向图规划、溶胀门控与日志模块广播配置失效。
- `weave_trace_log`：SHA-256 哈希链审计日志、配置指纹摘要缓存与临时文件 `fsync` + `os.replace` 原子 JSON 导出。
- `cloth_offline_eval`：计算 MRR、NDCG@k、Recall@k 及 PR-AUC 代理指标，显式隔离无相关文档、空预测与全负样本分桶。
- `eval_rollout_governance`：同一批样本在同一标注版本下对新旧词典配对评测，管理标注修订/撤回生命周期与幂等键，按工况（stratum）裁决哪些结论仍能作为词典发版依据；撤回与发版并发时通过单库 `BEGIN IMMEDIATE` 事务保证引用失效的原子性。

## 快速运行

```bash
# 运行全部单元测试（Python 3.11 标准库）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行端到端常规与退化演示
PYTHONPATH=src python3 -m filter_cloth_query.cli demo
PYTHONPATH=src python3 -m filter_cloth_query.cli degraded

# 运行标注撤回/幂等更正/工况级引用裁决治理演示
PYTHONPATH=src python3 -m filter_cloth_query.cli governance-demo

# 启动标准库 HTTP API 服务（默认端口 8000，容器映射 20003:8000）
PYTHONPATH=src python3 -m filter_cloth_query.server --host 0.0.0.0 --port 8000
```

## HTTP 接口清单

- `GET /healthz`：服务健康检查
- `GET /routes`：路由与能力清单
- `GET /api/rollout/status`：当前生效词典版本与配置指纹
- `POST /api/query/expand`：执行解析、单位归一、图改写、耐酸门控、概率校准与链路存证
- `POST /api/guard/check`：独立执行强酸/强碱浆液溶胀错配校验
- `POST /api/calibrate/score`：独立执行极值平移概率校准与自由能 OOD 判定
- `POST /api/rollout/transition`：发布草稿、推进灰度、正式生效或回滚词典版本
- `POST /api/eval/run`：运行离线评测数据集并返回分桶统计
- `POST /api/eval/annotation/correct`：以幂等键提交标注更正（同一请求重试只生效一次）
- `POST /api/eval/annotation/withdraw`：撤回标注并原子失效所有引用它的报告
- `POST /api/eval/governance/compare`：同批样本同版标注的新旧词典配对评测与工况级引用裁决
- `POST /api/eval/governance/check`：发版前复核报告当前是否仍可引用
- `POST /api/trace/export`：原子导出 SHA-256 哈希链审计日志
