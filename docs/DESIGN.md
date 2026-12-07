# 浮法玻璃退火窑档期增量索引与炸板撤排回滚 设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐（索引增量发布与撤单回滚）
- 工程定位：基于 Python 3.11 标准库与 SQLite WAL 事务版本表，实现退火窑温区排产增量段构建、炸板撤排墓碑隔离、多路召回融合与世代指针原子切换回滚。
- 目标场景：玻璃厂生产调度员在连续拉引过程中实时接入退火窑 A/B/C/F 温区增量档期，原子发布可排窑炉世代视图；在发生炸板或卡辊事故时立即写入撤排墓碑并执行世代回滚，同时输出可核对的回滚凭证单。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `ribbon_delta_in` | 增量排产校验、半开时间窗归属、单调去重与配额守恒 | `CLI ingest` / `POST /api/lehr/delta` | `src/anneal_kiln_index/ribbon_delta_in/delta_parser.py` | `tests/test_ribbon_delta_in.py` |
| `shatter_tombstone` | 炸板/卡辊撤排墓碑记录、单调撤排围栏与吨位守恒 | `CLI abort` / `POST /api/lehr/abort` | `src/anneal_kiln_index/shatter_tombstone/tombstone_guard.py` | `tests/test_shatter_tombstone.py` |
| `lehr_zone_seg` | 温区及厚度/板宽半开区间倒排段编译、压缩与缓存绑定 | 内部服务调用 | `src/anneal_kiln_index/lehr_zone_seg/inverted_segment.py` | `tests/test_lehr_zone_seg.py` |
| `kiln_slot_seek` | 倒排匹配与热工余弦双路检索、IPS 去偏、RRF 融合与空池安全码 | `CLI search` / `POST /api/lehr/search` | `src/anneal_kiln_index/kiln_slot_seek/rrf_seeker.py` | `tests/test_kiln_slot_seek.py` |
| `anneal_cal_rank` | 平移 Softmax 校准、Helmholtz 自由能 OOD 拒识与动态 Padding 批不变性 | `POST /api/lehr/search` | `src/anneal_kiln_index/anneal_cal_rank/cal_scorer.py` | `tests/test_anneal_cal_rank.py` |
| `lehr_epoch_ctl` | SQLite WAL 乐观锁世代切换/回滚、非递归 Tarjan 环检与缓存失效传播 | `CLI switch`/`rollback` / `POST /api/lehr/epoch/*` | `src/anneal_kiln_index/lehr_epoch_ctl/epoch_fsm.py` | `tests/test_lehr_epoch_ctl.py` |
| `anneal_journal` | 世代视图与炸板回滚凭证台账、原子 JSON 导出与只读异常降级；聚合候选凭证/裁定台账节 | `GET /api/lehr/journal` | `src/anneal_kiln_index/anneal_journal/voucher_archive.py` | `tests/test_anneal_journal.py` |
| `candidate_credential` | 查询单幂等候选凭证、同版本候选+校准分冻结、提交事务围栏/版本复核与撞车重算、五态复用裁定与漂移对账、裁定依据落台账 | `POST /api/lehr/search`（带 `query_order_id`）/ `POST /api/lehr/credential` / `POST /api/lehr/credential/adjudicate` / `GET /api/lehr/credential` | `src/anneal_kiln_index/candidate_credential/service.py`、`builder.py` | `tests/test_candidate_credential.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 排产档期与厚度区间边界切分 | 整点交接或临界厚度被相邻区间重复统计 | 统一采用左闭右开 `[start, end)` 区间并拒绝零长/倒挂区间 | `src/anneal_kiln_index/ribbon_delta_in/delta_parser.py` | `tests/test_ribbon_delta_in.py::TestRibbonDeltaIn::test_half_open_schedule_boundary_partition` |
| 多调度终端并发切换或回滚世代 | 陈旧版本无条件覆盖最新生效世代快照 | SQLite `BEGIN IMMEDIATE` 事务内校验 `expected_version` 并抛出 `StaleEpochConflictError` | `src/anneal_kiln_index/core/lehr_wal_store.py` | `tests/test_lehr_epoch_ctl.py::TestLehrEpochCtl::test_stale_epoch_version_rejected_without_mutation` |
| 极端热工对数几率触发指数溢出 | 直接 `exp(x)` 产生 `OverflowError` 或 `NaN` | 减去局部最大值 `max(logits)` 执行平移 `LogSumExp`/`Softmax` 并与高精 `Decimal` 核对 | `src/anneal_kiln_index/anneal_cal_rank/cal_scorer.py` | `tests/test_anneal_cal_rank.py::TestAnnealCalRank::test_extreme_logits_shifted_softmax_no_overflow` |
| 温区全量撤排或无匹配候选池 | 平均/NDCG 分母为零崩溃或返回伪造高分 | 显式区分 `ERR_EMPTY_CANDIDATE_POOL` 与 `ERR_ALL_CANDIDATES_TOMBSTONED` 安全状态码 | `src/anneal_kiln_index/kiln_slot_seek/rrf_seeker.py` | `tests/test_kiln_slot_seek.py::TestKilnSlotSeek::test_empty_and_all_tombstoned_pool_safe_status` |
| 未校准高置信放行超规玻璃规格 | 模型对分布外厚度/降温速率给出虚高置信度 | 温度缩放校准降低 ECE，并叠加 Helmholtz 自由能、物理包络与马氏距离拒识 | `src/anneal_kiln_index/anneal_cal_rank/cal_scorer.py` | `tests/test_anneal_cal_rank.py::TestAnnealCalRank::test_temperature_calibration_reduces_ece_and_ood_energy_rejects` |
| 异构召回尺度差异与头部曝光偏置 | 倒排原始分放大垄断排序并埋没尾部优质档期 | 对每路施加 IPS 逆倾向加权后采用 RRF 秩融合，消除单路量纲放大影响 | `src/anneal_kiln_index/kiln_slot_seek/rrf_seeker.py` | `tests/test_kiln_slot_seek.py::TestKilnSlotSeek::test_rrf_scale_invariance_and_ips_debiasing` |
| 变长传感器序列动态补齐拼批 | 补齐哨兵值或跨样本统计破坏单条推理一致性 | 推理阶段锁定温区先验统计并对全路径携带有效掩码执行 Welford 归约 | `src/anneal_kiln_index/anneal_cal_rank/cal_scorer.py` | `tests/test_anneal_cal_rank.py::TestAnnealCalRank::test_batch_invariance_under_dynamic_padding` |
| 世代切换或策略变更后下游缓存陈旧 | 倒排段、检索或台账继续返回旧版本结果 | 基于 `config_hash` 与 `epoch_id` 同步失效下游三个模块缓存并校验阶段图无环 | `src/anneal_kiln_index/lehr_epoch_ctl/service.py` | `tests/test_lehr_epoch_ctl.py::TestLehrEpochCtl::test_config_hash_change_invalidates_downstream_caches` |
| 临近截止每次撤排都重查，健康档期赶不上当班排产 | 重查延迟与结果波动使调度员无法及时引用检索结果 | 检索携带 `query_order_id` 即开具不可变候选凭证，排产直接引用凭证；系统按后续撤排/世代变化裁定 `REUSABLE_AS_IS`/`REUSABLE_RECALIBRATED`/`PARTIALLY_REUSABLE`/`NOT_REUSABLE`/`VERSION_SUPERSEDED` 复用范围 | `src/anneal_kiln_index/candidate_credential/builder.py` | `tests/test_candidate_credential.py::TestAdjudicationDriftAndRaceGuards::test_adjudication_strikes_revoked_candidate_and_reconciles_score_drift` |
| 并发撤排在检索期间生效 | 已炸板/卡辊档期混入凭证候选 | 开证管线用最新围栏过滤，落库事务 `BEGIN IMMEDIATE` 内再按 `slot_seq <= tombstone_seq` 复核全部候选；冲突即作废并以最新一致状态整体重算重试 | `src/anneal_kiln_index/core/lehr_wal_store.py::LehrWalStore.insert_candidate_credential_if_absent` | `tests/test_candidate_credential.py::TestAdjudicationDriftAndRaceGuards::test_commit_transaction_revalidates_epoch_and_fence` |
| 切换/回滚与检索撞车 | 凭证候选来自旧版、校准分来自新版，拼接出矛盾凭证 | 每次尝试只走一条 `ActiveScheduleView → seek → rank` 管线；提交事务复核完整版本三元组，不一致抛 `EPOCH_CHANGED` 并整条重算，凭证整体落在同一版排产 | `src/anneal_kiln_index/candidate_credential/service.py` | `tests/test_candidate_credential.py::TestAdjudicationDriftAndRaceGuards::test_service_retries_on_commit_epoch_race_and_pins_new_version` |
| 同一查询单网络重试/多终端并发开证 | 同一查询单开出多张凭证，台账重复 | `UNIQUE(kiln_id, query_order_id)` + 每窑进程内锁 + 提交事务幂等读；重试返回原凭证并标记 `replayed`，同单号异参数返回 `ERR_QUERY_ORDER_CONFLICT` | `src/anneal_kiln_index/candidate_credential/service.py` | `tests/test_candidate_credential.py::TestCandidateCredentialConcurrency::test_same_order_concurrent_retry_storm_creates_one_credential` |
| 撤掉同温区一个档期改变其余档期校准分 | RRF 秩压缩使存活槽位 `rrf_score` 与 `final_rank_score` 漂移，冻结分失效 | 裁定器以相同查询在当前状态重放并逐槽对账冻结/当前分数，漂移时在 `usable_candidates` 给出 `RECOMPUTED_CURRENT_POOL` 有效分与差值依据 | `src/anneal_kiln_index/candidate_credential/builder.py` | `tests/test_candidate_credential.py::TestAdjudicationDriftAndRaceGuards::test_adjudication_strikes_revoked_candidate_and_reconciles_score_drift` |
| 凭证与裁定依据需可审计 | 排产引用无据可查、责任无法回溯 | 凭证/裁定各建专用表并双写 `anneal_vouchers` 新类型；`GET /api/lehr/credential` 与 `GET /api/lehr/journal` 及原子 JSON 导出均返回完整依据 | `src/anneal_kiln_index/anneal_journal/service.py` | `tests/test_candidate_credential.py::TestCandidateCredentialHttp::test_journal_view_and_atomic_export_contain_credential_and_basis` |

## 4. 核心一致性与工程不变式
- **版本单调与撤排不可复活**：档期序号 `seq` 与撤排序号 `tombstone_seq` 均单调递增；一旦槽位进入 `RevocationFence`，段压缩与世代回滚均不可使旧序号槽位重新上线。
- **吨位与配额守恒**：所有生产吨位计算采用 `Decimal("0.001")`，满足 `total_scheduled_tonnage == active_tonnage + tombstoned_tonnage`，且温区切分采用最大余额法保证总和零尾差。
- **跨模块传播与原子落盘**：世代切换在 `lehr_wal_store.py` 单事务提交后广播 `config_hash` 失效信号，JSON 凭证通过 `NamedTemporaryFile + fsync + os.replace` 原子写入，不可写路径稳定降级返回显式诊断码。
- **候选凭证幂等与同版本钉扎**：查询单 `(kiln_id, query_order_id)` 唯一，重试只回放原凭证；凭证候选与校准分取自同一条检索管线并绑定完整版本三元组，提交事务内复核指针与墓碑围栏，竞态一律整体重算，不产生跨版本拼接或已撤候选。裁定只追加不改写凭证，复用结论与逐槽对账依据全部入台账。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线运行，不依赖任何第三方数值或 Web 框架包。
- 当前单机部署面向单厂多线本地 SQLite WAL 调度索引，不覆盖跨数据中心分布式共识协议。
