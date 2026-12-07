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

主要接口：`GET /healthz`、`GET /routes`、`POST /api/lehr/delta`、`POST /api/lehr/abort`、`POST /api/lehr/epoch/switch`、`POST /api/lehr/epoch/rollback`、`POST /api/lehr/search`、`GET /api/lehr/journal`。
