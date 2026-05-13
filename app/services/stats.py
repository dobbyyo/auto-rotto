"""번호별 통계 — 익스플로러 페이지용.

각 번호 1~45에 대해:
    - total_count: 누적 출현 횟수
    - last_round: 마지막 등장 회차
    - rounds_since: 마지막 등장 후 경과
    - mean_gap: 평균 등장 간격 (회차)
    - top_partners: 가장 자주 같이 나온 번호 5개 + 횟수
    - rolling_freq: 회차 N마다의 누적 등장 비율 (스파크라인용, 다운샘플링)
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from app.services.data import LOTTO_PICK, LOTTO_RANGE, Draw

NUM_BALLS = len(LOTTO_RANGE)
EXPECTED_FREQ = LOTTO_PICK / NUM_BALLS  # ≈ 0.1333
SPARKLINE_POINTS = 60  # 다운샘플링 포인트 수


@dataclass(frozen=True, slots=True)
class BallStats:
    ball: int
    total_count: int
    overall_freq: float  # total_count / n_draws
    freq_ratio: float    # overall_freq / EXPECTED_FREQ
    last_round: int | None
    rounds_since: int | None
    mean_gap: float | None
    top_partners: list[tuple[int, int]]  # (partner_number, co_count)
    rolling_freq: list[float]  # 길이 SPARKLINE_POINTS


def _compute_for_ball(
    ball: int,
    multihots: np.ndarray,
    co_matrix: np.ndarray,
    rounds: list[int],
) -> BallStats:
    idx = ball - 1
    total = int(multihots[:, idx].sum())
    n_draws = multihots.shape[0]
    occurrences = np.flatnonzero(multihots[:, idx])

    if total == 0:
        last_round = None
        rounds_since = None
        mean_gap = None
    else:
        last_t = int(occurrences[-1])
        last_round = rounds[last_t]
        rounds_since = n_draws - 1 - last_t
        if total >= 2:
            mean_gap = float(np.mean(np.diff(occurrences)))
        else:
            mean_gap = float(n_draws)

    # Top 5 partners
    partners = list(enumerate(co_matrix[idx]))
    partners.sort(key=lambda p: -p[1])
    top_partners = [(i + 1, int(c)) for i, c in partners[:5] if i + 1 != ball and c > 0]

    # Rolling cumulative frequency, downsampled
    cum = np.cumsum(multihots[:, idx])
    denominators = np.arange(1, n_draws + 1)
    rolling = cum / denominators  # length n_draws
    if n_draws > SPARKLINE_POINTS:
        idxs = np.linspace(0, n_draws - 1, SPARKLINE_POINTS).astype(int)
        rolling_pts = rolling[idxs]
    else:
        rolling_pts = rolling
    rolling_freq = [round(float(v), 5) for v in rolling_pts]

    overall = total / n_draws if n_draws else 0.0
    return BallStats(
        ball=ball,
        total_count=total,
        overall_freq=overall,
        freq_ratio=overall / EXPECTED_FREQ if EXPECTED_FREQ > 0 else 0.0,
        last_round=last_round,
        rounds_since=rounds_since,
        mean_gap=mean_gap,
        top_partners=top_partners,
        rolling_freq=rolling_freq,
    )


def compute_all_stats(draws: list[Draw]) -> list[BallStats]:
    """1~45 모든 번호에 대해 BallStats 리스트 반환."""
    if not draws:
        return []

    multihots = np.zeros((len(draws), NUM_BALLS), dtype=np.int8)
    co_matrix = np.zeros((NUM_BALLS, NUM_BALLS), dtype=np.int32)
    for t, d in enumerate(draws):
        for n in d.numbers:
            multihots[t, n - 1] = 1
        for i, j in combinations(d.numbers, 2):
            co_matrix[i - 1, j - 1] += 1
            co_matrix[j - 1, i - 1] += 1

    rounds = [d.round for d in draws]
    return [_compute_for_ball(b, multihots, co_matrix, rounds) for b in range(1, NUM_BALLS + 1)]


def stats_to_dict(stats: list[BallStats]) -> list[dict]:
    """JSON-serializable. 페이지 client-side에서 사용."""
    return [
        {
            "ball": s.ball,
            "total_count": s.total_count,
            "overall_freq": round(s.overall_freq, 5),
            "freq_ratio": round(s.freq_ratio, 4),
            "last_round": s.last_round,
            "rounds_since": s.rounds_since,
            "mean_gap": round(s.mean_gap, 2) if s.mean_gap is not None else None,
            "top_partners": s.top_partners,
            "rolling_freq": s.rolling_freq,
        }
        for s in stats
    ]
