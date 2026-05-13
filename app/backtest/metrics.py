"""백테스팅 메트릭.

로또 등수:
    1등: 6개 일치
    2등: 5개 일치 + 보너스
    3등: 5개 일치
    4등: 4개 일치
    5등: 3개 일치
    꽝: 그 외
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chisquare

from app.services.data import LOTTO_PICK, Draw


@dataclass(frozen=True, slots=True)
class MatchResult:
    matched: int  # 본번호 일치 개수 (0~6)
    bonus_matched: bool
    rank: int | None  # 1~5등, 꽝이면 None


def match_set(picked: tuple[int, ...], actual: Draw) -> MatchResult:
    actual_set = set(actual.numbers)
    picked_set = set(picked)
    matched = len(actual_set & picked_set)
    bonus_matched = actual.bonus in picked_set
    rank: int | None
    if matched == 6:
        rank = 1
    elif matched == 5 and bonus_matched:
        rank = 2
    elif matched == 5:
        rank = 3
    elif matched == 4:
        rank = 4
    elif matched == 3:
        rank = 5
    else:
        rank = None
    return MatchResult(matched=matched, bonus_matched=bonus_matched, rank=rank)


@dataclass(frozen=True, slots=True)
class ModelMetrics:
    name: str
    n_predictions: int  # 총 추천 세트 수
    matched_counts: dict[int, int]  # 본번호 일치 개수별 분포
    rank_counts: dict[int, int]  # 등수별 (1~5)
    any_rank: int  # 등에 든 추천 수 (꽝 아닌)
    avg_matched: float

    @property
    def hit_rate(self) -> float:
        return self.any_rank / self.n_predictions if self.n_predictions else 0.0

    def to_row(self) -> dict[str, str | int | float]:
        return {
            "model": self.name,
            "predictions": self.n_predictions,
            "rank_1": self.rank_counts.get(1, 0),
            "rank_2": self.rank_counts.get(2, 0),
            "rank_3": self.rank_counts.get(3, 0),
            "rank_4": self.rank_counts.get(4, 0),
            "rank_5": self.rank_counts.get(5, 0),
            "any_rank": self.any_rank,
            "hit_rate": round(self.hit_rate, 6),
            "avg_matched": round(self.avg_matched, 4),
        }


def aggregate(name: str, matches: list[MatchResult]) -> ModelMetrics:
    matched_counts = {i: 0 for i in range(LOTTO_PICK + 1)}
    rank_counts = {i: 0 for i in range(1, 6)}
    for m in matches:
        matched_counts[m.matched] += 1
        if m.rank is not None:
            rank_counts[m.rank] += 1
    avg_matched = float(np.mean([m.matched for m in matches])) if matches else 0.0
    any_rank = sum(rank_counts.values())
    return ModelMetrics(
        name=name,
        n_predictions=len(matches),
        matched_counts=matched_counts,
        rank_counts=rank_counts,
        any_rank=any_rank,
        avg_matched=avg_matched,
    )


def chi_square_vs_uniform(matches: list[MatchResult]) -> tuple[float, float]:
    """본번호 일치 개수 분포가 균등 무작위 기댓값과 다른지 검정.

    null hypothesis: 분포가 hypergeometric(45, 6, 6)을 따름 (= 균등 무작위 추천기).
    Returns: (chi_square_statistic, p_value).
    p_value가 작으면 무작위와 통계적으로 다름. 보통은 ≥ 0.05로 '차이 없음'.
    """
    from math import comb

    if not matches:
        return float("nan"), float("nan")

    n = len(matches)
    # P(matched = k) = C(6,k) * C(39, 6-k) / C(45, 6)
    total = comb(45, 6)
    expected_probs = np.array(
        [comb(6, k) * comb(39, 6 - k) / total for k in range(7)]
    )
    expected_counts = expected_probs * n

    observed = np.zeros(7, dtype=float)
    for m in matches:
        observed[m.matched] += 1

    # chi-square 검정은 기댓값 ≥ 5 권장. 작은 빈은 합쳐서 처리.
    obs_pooled = []
    exp_pooled = []
    buf_obs, buf_exp = 0.0, 0.0
    for o, e in zip(observed, expected_counts, strict=True):
        buf_obs += o
        buf_exp += e
        if buf_exp >= 5:
            obs_pooled.append(buf_obs)
            exp_pooled.append(buf_exp)
            buf_obs, buf_exp = 0.0, 0.0
    if buf_exp > 0 and obs_pooled:
        # 잔여를 마지막 빈에 합침
        obs_pooled[-1] += buf_obs
        exp_pooled[-1] += buf_exp

    if len(obs_pooled) < 2:
        return float("nan"), float("nan")

    obs_arr = np.array(obs_pooled)
    exp_arr = np.array(exp_pooled)
    # 합이 미세하게 안 맞을 수 있으니 정규화
    exp_arr = exp_arr * obs_arr.sum() / exp_arr.sum()
    chi2, p = chisquare(obs_arr, exp_arr)
    return float(chi2), float(p)
