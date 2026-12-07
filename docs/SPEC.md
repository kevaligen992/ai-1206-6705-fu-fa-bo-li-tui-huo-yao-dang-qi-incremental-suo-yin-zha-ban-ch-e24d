# 退火窑增量索引与校准排序技术规格 (`SPEC`)

## 1. 数据与时间区间契约

### 1.1 增量槽位事件 (`RibbonSlotEvent`)
- `seq`: 非负整数，单调递增版本序号。
- `zone`: 退火窑温区枚举 `{"A", "B", "C", "F"}`。
- `thickness_mm`: 玻璃带厚度 (`float`, mm)，常规支持包络 `[1.1, 22.0]`。
- `width_mm`: 有效板宽 (`int`, mm)，常规支持包络 `[1600, 4200]`。
- `ramp_c_per_min`: 退火降温速率 (`float`, °C/min)，常规支持包络 `[0.4, 12.0]`。
- `tonnage`: `Decimal` 定点数，量化精度 `0.001` 吨。
- `window`: 严格半开 UTC 时间区间 `[start_ts, end_ts)`，解析支持 `Z` 与 `+HH:MM` 偏移并统一归一为 UTC 整数秒；要求 `end_ts > start_ts`。

### 1.2 维度分桶半开区间
- 厚度段：`THK_ULTRA_THIN [1.1, 3.0)`、`THK_ARCH_STD [3.0, 6.0)`、`THK_HEAVY_FLOAT [6.0, 12.0)`、`THK_PLATE_MAX [12.0, 22.0)`。
- 板宽段：`WID_NARROW [1600, 2440)`、`WID_STANDARD [2440, 3300)`、`WID_JUMBO [3300, 4200)`。

## 2. 检索融合与校准数学公式

### 2.1 IPS 曝光去偏与 RRF 多路融合
对于候选档期 $d$，曝光位置 $r_{\text{exp}}(d) \ge 1$，衰减系数 $\gamma = 0.82$，下限裁剪 $\epsilon_{\text{clip}} = 0.12$：
$$w_{\text{IPS}}(d) = \frac{1}{\max(\epsilon_{\text{clip}}, \gamma^{r_{\text{exp}}(d)-1})}$$
结构匹配路（经 $w_{\text{IPS}}$ 加权后排序得秩 $r_{\text{lex}}(d)$）与热工余弦路（经 $w_{\text{IPS}}$ 加权后排序得秩 $r_{\text{vec}}(d)$）按 Reciprocal Rank Fusion 融合（$k=60$）：
$$\text{RRF}(d) = \frac{w_{\text{lex}}}{k + r_{\text{lex}}(d)} + \frac{w_{\text{vec}}}{k + r_{\text{vec}}(d)}$$

### 2.2 平移稳定 Softmax、Helmholtz 自由能与批不变性
对任意 logits 向量 $z \in \mathbb{R}^4$ 与温度 $T > 0$，令 $m = \max_i (z_i / T)$：
$$\text{LogSumExp}(z / T) = m + \ln \sum_{i} \exp\left(\frac{z_i}{T} - m\right), \quad p_i = \frac{\exp(z_i/T - m)}{\sum_j \exp(z_j/T - m)}$$
Helmholtz 自由能定义：
$$E(z) = -T \cdot \text{LogSumExp}(z / T)$$
动态 Padding 批处理时，对每个样本传感器序列 $s_1, \dots, s_L$ 按有效掩码 `valid_mask` 执行单趟 Welford 方差归约，结合锁定温区先验均值方差计算马氏距离与 logits，不读取掩码外元素、不引入跨样本批次统计量。

### 2.3 数值容限与校验不变量
- **概率归一化**：$\left|\sum_{i=1}^4 p_i - 1.0\right| < 10^{-12}$。
- **高精度基线对账**：相对 60 位精度 `Decimal` Oracle，极端输入（`±850`）最大逐元素绝对误差 $< 10^{-9}$。
- **批不变性误差**：`batch=1` 与混合变长动态 Padding 批推理输出之差 $< 10^{-9}$。

## 3. 状态传播与原因码表

- **世代状态迁移**：`lehr_epoch_ctl` 通过 `BEGIN IMMEDIATE` + `WHERE kiln_id = ? AND epoch_version = ?` 校验乐观锁，版本不匹配返回 `ERR_STALE_EPOCH_VERSION` (HTTP 409)。
- **缓存失效传播**：每次世代切换、回滚或策略更新生成新 `config_hash`（16 位 SHA-256 摘要），同步触发 `lehr_zone_seg`、`kiln_slot_seek`、`anneal_journal` 缓存清空。
- **标准错误码**：
  - `ERR_INVALID_HALF_OPEN_INTERVAL`：区间 `end <= start` 或配置段重叠。
  - `ERR_STALE_EPOCH_VERSION`：乐观锁版本号陈旧。
  - `ERR_EMPTY_CANDIDATE_POOL`：指定温区/维度内无可用档期。
  - `ERR_ALL_CANDIDATES_TOMBSTONED`：匹配档期全部被炸板/卡辊墓碑撤排。
  - `ERR_OOD_GLASS_SPEC`：超出物理包络或自由能/马氏距离超限。
  - `ERR_CYCLIC_STAGE_DEPENDENCY`：计算阶段拓扑图存在有向环。
  - `ERR_PERSISTENCE_UNWRITABLE`：持久化目标路径不可写触发只读降级标记。
  - `ERR_MISSING_QUERY_ORDER_ID`：开具候选凭证但未提供 `query_order_id`。
  - `ERR_QUERY_ORDER_CONFLICT` (HTTP 409)：同一 `(kiln_id, query_order_id)` 已以不同查询参数开证。
  - `ERR_CREDENTIAL_NOT_FOUND` (HTTP 404)：按 `credential_id`/`query_order_id` 查不到凭证。
  - `ERR_CREDENTIAL_ISSUANCE_RACE` (HTTP 409)：开证提交事务内复核发现世代指针或墓碑围栏已移动且重试耗尽（正常碰撞由服务自动整体重算重试）。

## 4. 候选凭证与复用裁定契约 (`candidate_credential`)

### 4.1 查询单幂等开证

- 检索请求体携带非空 `query_order_id`（查询单号）时，`POST /api/lehr/search` 与 `POST /api/lehr/credential`（含 `/issue` 别名）在正常检索响应之外返回 `credential`；不带单号时检索行为与历史完全一致。
- 凭证以 `UNIQUE(kiln_id, query_order_id)` 持久化于 `candidate_credentials` 表；同一查询单的任意重试（进程内锁 + SQLite 唯一约束 + 提交事务幂等读）返回同一张 `credential_id` 且 `replayed=true`，绝不重复开证。同单号不同查询摘要返回 `ERR_QUERY_ORDER_CONFLICT`。
- 凭证冻结字段：`credential_id`（`CCR-` + 16 位 SHA-256）、`kiln_id`、`query_order_id`、完整版本元组 `(epoch_id, epoch_version, config_hash)`、`snapshot_digest`、规范化查询 `query`/`query_digest`、`seek_status`、`candidate_digest`、`issued_at_utc` 与 `issuance_guard`；每个 `CredentialCandidate` 冻结 `slot_id/slot_seq`、校准序 `calibrated_rank`、RRF 序 `seek_rank`、`rrf_score/lexical_rank/thermal_rank` 以及校准输出 `calibration_score(=final_rank_score)`、`prime_confidence`、`calibrated_probs`、`free_energy`、`mahalanobis_dist`、`ood_rejected`、`decision_code`。

### 4.2 同版本一致性与并发撤排围栏

- 一次开证尝试内执行单一 `compile_active_view → KilnSlotSeekService.seek → AnnealCalRankService.rank_seek_candidates` 管线，凭证的候选与校准分只能来自该管线所绑定的同一版排产；禁止跨读取拼接候选与分数。
- 提交时在 `LehrWalStore.insert_candidate_credential_if_absent` 的单个 `BEGIN IMMEDIATE` 事务内：
  1. 幂等检查 `(kiln_id, query_order_id)`；
  2. 复核 `lehr_epochs` 当前指针的 `(active_epoch_id, epoch_version, config_hash)` 与凭证钉死版本完全一致，否则抛 `CredentialIssuanceRaceError(reason=EPOCH_CHANGED)`；
  3. 按 `RevocationFence.is_revoked(slot_id, slot_seq)` 同一规则复核全部候选对 `shatter_tombstones`，任一候选已生效撤排则抛 `reason=CANDIDATE_REVOKED`。
- 任一竞态冲突都使本次尝试作废并以最新已提交状态重跑整条管线后重试（上限 6 次）；因此“并发撤排已生效的档期”不可能出现在最终持久化凭证中，切换/回滚撞上检索时凭证整体落在新版本上。

### 4.3 系统裁定与复用范围

`POST /api/lehr/credential/adjudicate` 读取冻结凭证，按其规范化查询以当前状态重放（`top_k` 放宽至 `max(原top_k, 凭证候选数)` 以便全量对账），并对照当前指针与围栏输出 `CredentialAdjudication`（持久化于 `credential_adjudications` 表，同时双写 `VoucherType.CANDIDATE_CREDENTIAL`/`CREDENTIAL_ADJUDICATION` 台账行）。裁定枚举：

| verdict | reuse_scope | 触发条件 |
|---|---|---|
| `REUSABLE_AS_IS` | `CURRENT_SHIFT_DIRECT` | 版本元组一致、无候选被撤、存活候选校准分对账偏差均 ≤ `1e-9` |
| `REUSABLE_RECALIBRATED` | `CURRENT_SHIFT_WITH_RECOMPUTED_SCORES` | 版本一致、候选均存活，但同池删档导致 RRF 秩变化、校准分漂移 |
| `PARTIALLY_REUSABLE` | `CURRENT_SHIFT_SURVIVORS_ONLY` | 部分凭证候选已被后续生效墓碑撤排（`struck_candidate_ids`），仅 `usable_candidates` 可引用 |
| `NOT_REUSABLE` | `NONE` | 开证即无候选，或全部凭证候选均已撤排 |
| `VERSION_SUPERSEDED` | `AUDIT_PINNED_VERSION_ONLY` | 当前指针三元组与凭证不一致（切换/回滚/策略刷新）；凭证仅作钉版审计依据，当班排产须对当前版本重新开证 |

裁定依据 `basis` 必含 `version_check`（钉版/当前三元组与 `match`）、`revoked_candidates`（含 `tombstone_seq/reason_code`）、逐槽 `score_reconciliation`（冻结/当前 RRF 与校准分及差值、`score_drifted`）、`usable_candidates`（漂移槽位给出 `score_source=RECOMPUTED_CURRENT_POOL` 的 `effective_calibration_score`，否则 `FROZEN`）与 `rule_evidence` 规则码；规则码稳定集合为 `CREDENTIAL_VERSION_PIN_MATCH`、`CREDENTIAL_VERSION_SUPERSEDED`、`CREDENTIAL_CANDIDATE_REVOKED_AFTER_ISSUE`、`CREDENTIAL_CALIBRATION_SCORES_STABLE`、`CREDENTIAL_CALIBRATION_SCORES_DRIFT`、`CREDENTIAL_ALL_CANDIDATES_REVOKED`、`CREDENTIAL_NO_CANDIDATES_AT_ISSUANCE`、`CREDENTIAL_RECOMPUTED_ON_CURRENT_STATE`、`CREDENTIAL_FENCE_REVALIDATED_AT_COMMIT`。

### 4.4 台账查询

- `GET /api/lehr/credential?kiln_id=...&credential_id=...` 或 `&query_order_id=...` 返回 `{credential, adjudication_count, latest_adjudication, adjudications}`；仅给 `kiln_id` 时列出全部凭证（含 `latest_verdict`）与全部裁定。
- `GET /api/lehr/journal` 视图在既有 `vouchers` 之外附加 `candidate_credentials` 与 `credential_adjudications` 两节且每次读取刷新；`export=true` 的原子 JSON 导出同样包含这两节，凭证与裁定依据均可离线核对。
