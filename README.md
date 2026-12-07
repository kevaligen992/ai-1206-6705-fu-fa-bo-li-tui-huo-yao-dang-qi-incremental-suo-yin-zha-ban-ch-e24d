> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 浮法玻璃退火窑档期增量索引与炸板撤排回滚 (`anneal_kiln_index`)

面向浮法玻璃生产线的退火窑温区排产增量索引、炸板/卡辊撤排墓碑隔离与世代指针原子切换引擎，全程基于 **Python 3.11 纯标准库** 实现（零第三方运行时依赖）。

## 核心功能模块

- `ribbon_delta_in`：接收玻璃带退火增量排产事件（A/B/C/F 温区、厚度 mm、板宽 mm、降温速率），执行 UTC 半开区间 `[start, end)` 归一化、单调序号 `seq` 去重与最大余额法产能配额守恒。
- `shatter_tombstone`：维护炸板、卡辊与掉渣急停撤排墓碑围栏，保证已撤排档期在段合并与世代回滚中绝不复活，并维持 `Decimal` 吨位守恒。
- `lehr_zone_seg`：按温区与半开厚度/板宽区间构建不可变倒排段快照，并绑定 `(epoch_id, config_hash)` 缓存。
- `kiln_slot_seek`：基于倒排结构匹配与热工曲线余弦相似度的双路检索，经 IPS 曝光去偏与 Reciprocal Rank Fusion (RRF) 融合，显式区分空池与全墓碑安全状态码。
- `anneal_cal_rank`：平移稳定 `LogSumExp`/`Softmax` 概率校准、Helmholtz 自由能 OOD 拒识及动态 Padding 批不变性评分。
- `lehr_epoch_ctl`：基于 SQLite WAL `BEGIN IMMEDIATE` 乐观版本锁执行原子世代切换/回滚、非递归 Tarjan SCC 依赖环校验及跨模块 `config_hash` 缓存失效传播。
- `anneal_journal`：记录 `EPOCH_VIEW` 与 `SHATTER_ROLLBACK` 凭证台账，支持临时文件替换方式的原子 JSON 导出。
- `candidate_credential`：为现有 `kiln_slot_seek` 检索追加排产可引用的**候选凭证**（`query_order_id` 查询单幂等开证），冻结同一版排产 `(epoch_id, epoch_version, config_hash)` 下的候选与 RRF/校准分；提交事务内复核世代指针与生效墓碑围栏，并发撤排/切换/回滚撞检索时整体重算重试；系统裁定 `REUSABLE_AS_IS` / `REUSABLE_RECALIBRATED` / `PARTIALLY_REUSABLE` / `NOT_REUSABLE` / `VERSION_SUPERSEDED` 五种复用范围并持久化裁定依据，台账与 HTTP 均可查询。

## 快速运行

### 运行单元测试
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 运行命令行演示与退化诊断
```bash
PYTHONPATH=src python3 -m anneal_kiln_index.cli demo
PYTHONPATH=src python3 -m anneal_kiln_index.cli degraded
```

### 启动 HTTP 服务或 Docker Compose
```bash
PYTHONPATH=src python3 -m anneal_kiln_index.server --host 0.0.0.0 --port 8000
# 或
docker compose up --build
```

主要接口：`GET /healthz`、`GET /routes`、`POST /api/lehr/delta`、`POST /api/lehr/abort`、`POST /api/lehr/epoch/switch`、`POST /api/lehr/epoch/rollback`、`POST /api/lehr/search`（请求体带 `query_order_id` 时幂等开具候选凭证，响应含 `credential`）、`POST /api/lehr/credential`（与 `/api/lehr/credential/issue` 同义，独立开证）、`POST /api/lehr/credential/adjudicate`（裁定凭证复用范围并落台账）、`GET /api/lehr/credential`（按 `credential_id`/`query_order_id` 查凭证与裁定依据，不带标识则列全部）、`GET /api/lehr/journal`（台账视图同时包含 `candidate_credentials` 与 `credential_adjudications`，`export=true` 时原子 JSON 导出含这两节及 `CANDIDATE_CREDENTIAL`/`CREDENTIAL_ADJUDICATION` 凭证行）。

### 候选凭证与裁定（排产引用）

排产端在临近截止的一次检索中携带稳定的查询单号 `query_order_id`：

```bash
PYTHONPATH=src python3 -m anneal_kiln_index.cli search --json '{"kiln_id":"LINE_FLOAT_01","zone":"B","thickness_mm":5.0,"width_mm":2440,"ramp_c_per_min":3.5,"desired_thermal_profile":[510.0,495.0,480.0,466.0],"top_k":5,"query_order_id":"QO-SHIFT-A-B-001"}'
```

- 同一 `(kiln_id, query_order_id)` 重试只返回同一张凭证（`credential.replayed=true`），不会重复开证；同单号携带不同查询参数返回 `ERR_QUERY_ORDER_CONFLICT` (409)。
- 凭证候选与校准分来自同一次 `compile → seek → calibrate` 执行，并绑定完整版本元组；落库事务在 `BEGIN IMMEDIATE` 内复核指针版本与墓碑围栏，撞上并发撤排/切换/回滚会以最新一致状态整体重算（最多 6 次），已生效撤排档期不可能进入凭证候选。
- 后续撤排或世代变更后调用 `POST /api/lehr/credential/adjudicate`，裁定结果含被剔除候选、逐槽 RRF/校准分漂移对账与 `usable_candidates`（漂移时给出 `RECOMPUTED_CURRENT_POOL` 有效分）；每次裁定都写入 `credential_adjudications` 表与台账凭证，可经 `GET /api/lehr/credential` 或 `GET /api/lehr/journal` 审计。
