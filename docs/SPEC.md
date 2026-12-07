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
