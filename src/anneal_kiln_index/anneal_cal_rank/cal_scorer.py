"""Shifted LogSumExp/Softmax, Welford masked reduction, ECE, Helmholtz OOD energy, and batch-invariant scoring."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Dict, List, Sequence, Tuple

from anneal_kiln_index.core import InvalidPayloadError

from .contracts import BatchSlotInput, CalibratedCandidateRank, ZoneCalibrationStats


DEFAULT_ZONE_STATS: Dict[str, ZoneCalibrationStats] = {
    "A": ZoneCalibrationStats("A", mean_stress=4.8, std_stress=1.15, mean_bow=0.32, std_bow=0.11),
    "B": ZoneCalibrationStats("B", mean_stress=3.4, std_stress=0.92, mean_bow=0.24, std_bow=0.08),
    "C": ZoneCalibrationStats("C", mean_stress=2.9, std_stress=0.85, mean_bow=0.19, std_bow=0.07),
    "F": ZoneCalibrationStats("F", mean_stress=1.8, std_stress=0.64, mean_bow=0.14, std_bow=0.05),
}


def shifted_logsumexp(logits: Sequence[float]) -> float:
    """Compute log(sum(exp(x_i))) without overflow/underflow by shifting by max(logits)."""
    if not logits:
        raise InvalidPayloadError("Logits sequence must be non-empty", "ERR_EMPTY_LOGITS")
    for val in logits:
        if not math.isfinite(val):
            raise InvalidPayloadError(f"Non-finite logit encountered: {val!r}", "ERR_NON_FINITE_LOGIT")
    max_val = max(logits)
    acc = 0.0
    for val in logits:
        acc += math.exp(val - max_val)
    return max_val + math.log(acc)


def stable_softmax(logits: Sequence[float], temperature: float = 1.0) -> Tuple[float, ...]:
    """Compute shifted softmax probabilities over temperature-scaled logits."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise InvalidPayloadError(f"Temperature must be positive finite, got {temperature}", "ERR_INVALID_TEMP")
    scaled = [float(x) / temperature for x in logits]
    max_val = max(scaled)
    exps = [math.exp(x - max_val) for x in scaled]
    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        raise InvalidPayloadError("Softmax denominator collapsed", "ERR_SOFTMAX_COLLAPSE")
    return tuple(e / denom for e in exps)


def decimal_softmax_oracle(logits: Sequence[float], temperature: float = 1.0) -> Tuple[Decimal, ...]:
    """High-precision Decimal reference oracle for shifted softmax stability verification."""
    if not logits:
        raise InvalidPayloadError("Logits sequence must be non-empty", "ERR_EMPTY_LOGITS")
    with localcontext() as ctx:
        ctx.prec = 60
        temp_d = Decimal(str(temperature))
        scaled = [Decimal(str(x)) / temp_d for x in logits]
        m = max(scaled)
        exps = [(x - m).exp() for x in scaled]
        total = sum(exps)
        return tuple(e / total for e in exps)


def helmholtz_free_energy(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Compute baseline-centered Helmholtz free energy E(x) = -T * (LogSumExp(logits / T) - ln(K))."""
    scaled = [float(x) / temperature for x in logits]
    return -temperature * (shifted_logsumexp(scaled) - math.log(len(scaled)))


def masked_welford_mean_std(
    values: Sequence[float],
    valid_mask: Sequence[bool],
    eps: float = 1e-8,
) -> Tuple[float, float]:
    """Single-pass masked Welford mean and std ignoring padded elements."""
    count = 0
    mean = 0.0
    m2 = 0.0
    for val, keep in zip(values, valid_mask):
        if not keep:
            continue
        x = float(val)
        count += 1
        delta = x - mean
        mean += delta / count
        delta2 = x - mean
        m2 += delta * delta2
    if count == 0:
        return 0.0, math.sqrt(eps)
    variance = max(0.0, m2 / count)
    return mean, math.sqrt(variance + eps)


def compute_ece(
    confidences: Sequence[float],
    labels: Sequence[int],
    num_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error across [0, 1] confidence bins."""
    if len(confidences) != len(labels) or not confidences:
        raise InvalidPayloadError("Confidences and labels must have equal non-zero length", "ERR_INVALID_ECE_INPUT")
    n = len(confidences)
    ece = 0.0
    for b in range(num_bins):
        low = b / num_bins
        high = (b + 1) / num_bins
        in_bin = [
            (c, y)
            for c, y in zip(confidences, labels)
            if (low <= c < high) or (b == num_bins - 1 and c == 1.0)
        ]
        if not in_bin:
            continue
        avg_conf = sum(c for c, _ in in_bin) / len(in_bin)
        avg_acc = sum(y for _, y in in_bin) / len(in_bin)
        ece += (len(in_bin) / n) * abs(avg_acc - avg_conf)
    return ece


def build_slot_logits(
    item: BatchSlotInput,
    zone_stats: ZoneCalibrationStats,
) -> Tuple[Tuple[float, ...], float]:
    """Construct 4-class thermal-quality logits and Mahalanobis distance using locked per-zone stats."""
    mask = item.effective_mask()
    series_mean, series_std = masked_welford_mean_std(item.sensor_series, mask)
    z_stress = (item.residual_stress_mpa - zone_stats.mean_stress) / max(1e-6, zone_stats.std_stress)
    z_bow = (item.edge_bow_mm - zone_stats.mean_bow) / max(1e-6, zone_stats.std_bow)
    z_series = (series_mean - zone_stats.mean_stress) / max(1e-6, zone_stats.std_stress)
    maha = math.sqrt(z_stress * z_stress + z_bow * z_bow + 0.25 * (series_std ** 2))

    # 4 classes: [PRIME_OPT, STD_PASS, ANNEAL_HOLD, CULLET_RISK]
    quality_margin = 3.2 - 0.85 * abs(z_stress) - 0.70 * abs(z_bow) - 0.35 * abs(z_series) + 18.0 * item.rrf_score
    std_margin = 1.6 - 0.35 * abs(z_stress) + 8.0 * item.rrf_score
    hold_margin = 0.4 + 0.45 * abs(z_bow)
    risk_margin = -1.2 + 0.90 * max(0.0, maha - 1.5)
    return (quality_margin, std_margin, hold_margin, risk_margin), maha


def score_single_slot(
    item: BatchSlotInput,
    zone_stats_map: Dict[str, ZoneCalibrationStats],
    temperature: float,
    free_energy_threshold: float,
    mahalanobis_threshold: float,
    envelope: Dict[str, float],
) -> CalibratedCandidateRank:
    """Score a single slot strictly independently of any batch siblings or padding length."""
    zone_key = item.zone.strip().upper()
    stats = zone_stats_map.get(zone_key, DEFAULT_ZONE_STATS["B"])
    logits, maha = build_slot_logits(item, stats)
    probs = stable_softmax(logits, temperature=temperature)
    energy = helmholtz_free_energy(logits, temperature=temperature)

    out_of_envelope = (
        item.thickness_mm < envelope.get("min_thickness_mm", 1.1)
        or item.thickness_mm > envelope.get("max_thickness_mm", 22.0)
        or item.width_mm < envelope.get("min_width_mm", 1600)
        or item.width_mm > envelope.get("max_width_mm", 4200)
        or item.ramp_c_per_min < envelope.get("min_ramp_c_per_min", 0.4)
        or item.ramp_c_per_min > envelope.get("max_ramp_c_per_min", 12.0)
    )
    ood_rejected = (
        out_of_envelope
        or energy > free_energy_threshold
        or maha > mahalanobis_threshold
    )
    decision_code = "ERR_OOD_GLASS_SPEC" if ood_rejected else "CALIBRATED_ACCEPT"
    prime_conf = probs[0] if not ood_rejected else min(probs[0], 0.25)
    final_score = (0.65 * prime_conf + 0.35 * item.rrf_score) if not ood_rejected else -1.0

    return CalibratedCandidateRank(
        slot_id=item.slot_id,
        zone=zone_key,
        raw_logits=logits,
        calibrated_probs=probs,
        prime_confidence=prime_conf,
        free_energy=energy,
        mahalanobis_dist=maha,
        ood_rejected=ood_rejected,
        decision_code=decision_code,
        final_rank_score=final_score,
    )


def score_dynamic_padded_batch(
    batch: Sequence[BatchSlotInput],
    zone_stats_map: Dict[str, ZoneCalibrationStats],
    temperature: float,
    free_energy_threshold: float,
    mahalanobis_threshold: float,
    envelope: Dict[str, float],
) -> List[CalibratedCandidateRank]:
    """Score dynamically padded batch items while preserving strict batch=1 invariance."""
    if not batch:
        return []
    max_len = max(len(item.sensor_series) for item in batch)
    padded_items: List[BatchSlotInput] = []
    for item in batch:
        pad_needed = max_len - len(item.sensor_series)
        base_mask = item.effective_mask()
        # Pad with extreme sentinel value to verify masked invariance
        padded_series = item.sensor_series + (9999.0,) * pad_needed
        padded_mask = base_mask + (False,) * pad_needed
        padded_items.append(
            BatchSlotInput(
                slot_id=item.slot_id,
                zone=item.zone,
                thickness_mm=item.thickness_mm,
                width_mm=item.width_mm,
                ramp_c_per_min=item.ramp_c_per_min,
                rrf_score=item.rrf_score,
                sensor_series=padded_series,
                residual_stress_mpa=item.residual_stress_mpa,
                edge_bow_mm=item.edge_bow_mm,
                valid_mask=padded_mask,
            )
        )
    return [
        score_single_slot(
            item=p_item,
            zone_stats_map=zone_stats_map,
            temperature=temperature,
            free_energy_threshold=free_energy_threshold,
            mahalanobis_threshold=mahalanobis_threshold,
            envelope=envelope,
        )
        for p_item in padded_items
    ]
