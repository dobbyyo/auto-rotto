"""XGBoost / LightGBM / MLP 모델용 피처 엔지니어링.

각 (회차, 번호) 조합을 1개 샘플로. 라벨 = 다음 회차 등장 여부 (0/1).

피처 카테고리:
    [recency]    최근 N회 출현 카운트 + 마지막 출현 후 경과
    [frequency]  누적 출현률, 이론치(0.133) 대비 비율
    [due]        평균 등장 간격 vs 현재 경과 (gambler's fallacy 정직 검증)
    [ball]       번호 자체 (홀짝/고저/정규화)
    [round]      회차 모듈로 + 사인/코사인 (계절/주기성 시도)
    [context]    직전 회차 통계 (합계/홀짝/고저)
    [trend]      최근 10회 합계 z-score 추세
    [affinity]   직전 회차 본번호와의 동시출현 친화도 (페어 신호 압축)
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, pi, sin

import numpy as np

from app.services.data import LOTTO_PICK, LOTTO_RANGE, Draw

NUM_BALLS = len(LOTTO_RANGE)
RECENT_WINDOWS = (3, 5, 10, 20, 50)
HIGH_THRESHOLD = 23
EXPECTED_PROB = LOTTO_PICK / NUM_BALLS  # ≈ 0.1333
ROUND_CYCLE = 52  # 연 1주기 가정

FEATURE_NAMES = (
    *(f"recent_{w}" for w in RECENT_WINDOWS),
    "rounds_since_last",
    "overall_freq",
    "freq_ratio_vs_expected",
    "mean_gap",
    "due_ratio",
    "ball_is_high",
    "ball_is_odd",
    "ball_div_45",
    "round_mod_4",
    "round_mod_7",
    "round_sin_52",
    "round_cos_52",
    "prev_sum",
    "prev_odd_count",
    "prev_high_count",
    "last10_sum_zscore",
    "affinity_to_prev",
)
NUM_FEATURES = len(FEATURE_NAMES)


@dataclass(frozen=True, slots=True)
class FeatureBundle:
    X: np.ndarray  # shape (n_samples, NUM_FEATURES)
    y: np.ndarray  # shape (n_samples,) — 다음 회차 등장 여부 0/1
    rounds: np.ndarray  # shape (n_samples,) — 회차 번호 (1-based)


def _multihot_matrix(draws: list[Draw]) -> np.ndarray:
    m = np.zeros((len(draws), NUM_BALLS), dtype=np.int8)
    for t, d in enumerate(draws):
        for n in d.numbers:
            m[t, n - 1] = 1
    return m


def _row_for_ball(
    ball: int,
    *,
    t: int,
    history: np.ndarray,  # shape (t, NUM_BALLS)
    co_matrix: np.ndarray,  # shape (NUM_BALLS, NUM_BALLS), 누적 페어 카운트
    prev_numbers: tuple[int, ...],
    prev_sum: int,
    prev_odd: int,
    prev_high: int,
    last10_sum_mean: float,
    last10_sum_std: float,
    rounds_since: np.ndarray,
    overall_freq: np.ndarray,
    mean_gap: np.ndarray,
    recent_counts: dict[int, np.ndarray],
) -> np.ndarray:
    idx = ball - 1
    rs = rounds_since[idx]
    mg = mean_gap[idx]
    due = rs / mg if mg > 0 else 0.0
    of = overall_freq[idx]
    fr = of / EXPECTED_PROB if EXPECTED_PROB > 0 else 0.0
    sum_z = (prev_sum - last10_sum_mean) / last10_sum_std if last10_sum_std > 0 else 0.0
    # affinity: 직전 회차 6개 본번호와의 누적 동시출현 합 (정규화)
    if prev_numbers:
        affinity = sum(co_matrix[idx, n - 1] for n in prev_numbers) / len(prev_numbers)
        affinity_norm = affinity / max(t, 1)
    else:
        affinity_norm = 0.0

    return np.array(
        [
            *(recent_counts[w][idx] for w in RECENT_WINDOWS),
            rs,
            of,
            fr,
            mg,
            due,
            float(ball >= HIGH_THRESHOLD),
            float(ball % 2),
            ball / NUM_BALLS,
            t % 4,
            t % 7,
            sin(2 * pi * t / ROUND_CYCLE),
            cos(2 * pi * t / ROUND_CYCLE),
            prev_sum,
            prev_odd,
            prev_high,
            sum_z,
            affinity_norm,
        ],
        dtype=np.float32,
    )


def _state_at_t(
    t: int,
    multihots: np.ndarray,
    draws: list[Draw],
    co_matrix: np.ndarray,
) -> dict:
    """회차 t 시점의 컨텍스트 (draws[:t]만 보고 계산)."""
    history = multihots[:t]
    rounds_since = np.full(NUM_BALLS, t, dtype=np.int32)
    overall_freq = np.zeros(NUM_BALLS)
    mean_gap = np.full(NUM_BALLS, float(t))

    if t > 0:
        overall_freq = history.sum(axis=0) / t
        for ball_idx in range(NUM_BALLS):
            occ = np.flatnonzero(history[:, ball_idx])
            if occ.size:
                rounds_since[ball_idx] = t - 1 - int(occ[-1])
                # 평균 간격: 첫 등장부터 마지막 등장까지의 평균 갭
                if occ.size >= 2:
                    mean_gap[ball_idx] = float(np.mean(np.diff(occ)))
                else:
                    mean_gap[ball_idx] = float(t / max(occ.size, 1))

    recent_counts = {
        w: history[-w:].sum(axis=0) if t >= w else history.sum(axis=0)
        for w in RECENT_WINDOWS
    }

    if t == 0:
        prev_numbers = ()
        prev_sum = prev_odd = prev_high = 0
    else:
        prev_draw = draws[t - 1]
        prev_numbers = prev_draw.numbers
        prev_sum = sum(prev_numbers)
        prev_odd = sum(1 for n in prev_numbers if n % 2)
        prev_high = sum(1 for n in prev_numbers if n >= HIGH_THRESHOLD)

    # 최근 10회 합계 z-score 통계
    if t >= 1:
        last_n = min(t, 10)
        last_sums = np.array(
            [sum(draws[t - last_n + i].numbers) for i in range(last_n)],
            dtype=np.float32,
        )
        last10_sum_mean = float(last_sums.mean())
        last10_sum_std = float(last_sums.std()) if last_n > 1 else 1.0
    else:
        last10_sum_mean = 0.0
        last10_sum_std = 1.0

    return dict(
        t=t,
        history=history,
        co_matrix=co_matrix,
        prev_numbers=prev_numbers,
        prev_sum=prev_sum,
        prev_odd=prev_odd,
        prev_high=prev_high,
        last10_sum_mean=last10_sum_mean,
        last10_sum_std=last10_sum_std,
        rounds_since=rounds_since,
        overall_freq=overall_freq,
        mean_gap=mean_gap,
        recent_counts=recent_counts,
    )


def build_features(draws: list[Draw], warmup: int = 50) -> FeatureBundle:
    if len(draws) <= warmup:
        return FeatureBundle(
            X=np.zeros((0, NUM_FEATURES)),
            y=np.zeros(0, dtype=np.int8),
            rounds=np.zeros(0, dtype=np.int32),
        )

    multihots = _multihot_matrix(draws)

    # co_matrix를 점진적으로 누적 — 각 t에서 history[:t]까지의 페어 카운트
    co_matrix = np.zeros((NUM_BALLS, NUM_BALLS), dtype=np.float32)
    for t in range(warmup):
        nums = draws[t].numbers
        for i in nums:
            for j in nums:
                if i != j:
                    co_matrix[i - 1, j - 1] += 1

    rows: list[np.ndarray] = []
    labels: list[int] = []
    round_list: list[int] = []

    for t in range(warmup, len(draws)):
        ctx = _state_at_t(t, multihots, draws, co_matrix)
        for ball in range(1, NUM_BALLS + 1):
            row = _row_for_ball(ball, **ctx)
            rows.append(row)
            labels.append(int(multihots[t, ball - 1]))
            round_list.append(t + 1)
        # co_matrix를 다음 t를 위해 갱신 (회차 t의 결과를 누적에 더함)
        nums = draws[t].numbers
        for i in nums:
            for j in nums:
                if i != j:
                    co_matrix[i - 1, j - 1] += 1

    return FeatureBundle(
        X=np.array(rows, dtype=np.float32),
        y=np.array(labels, dtype=np.int8),
        rounds=np.array(round_list, dtype=np.int32),
    )


def features_for_next_round(draws: list[Draw]) -> np.ndarray:
    """draws 다음 회차 예측용 피처. shape (45, NUM_FEATURES)."""
    if not draws:
        return np.zeros((NUM_BALLS, NUM_FEATURES), dtype=np.float32)

    multihots = _multihot_matrix(draws)
    co_matrix = np.zeros((NUM_BALLS, NUM_BALLS), dtype=np.float32)
    for d in draws:
        for i in d.numbers:
            for j in d.numbers:
                if i != j:
                    co_matrix[i - 1, j - 1] += 1

    ctx = _state_at_t(len(draws), multihots, draws, co_matrix)
    rows = [_row_for_ball(ball, **ctx) for ball in range(1, NUM_BALLS + 1)]
    return np.array(rows, dtype=np.float32)
