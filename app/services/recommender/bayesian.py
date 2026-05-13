"""Dirichlet-Multinomial Bayesian 추천기.

번호별 출현 확률 분포에 Dirichlet 사전분포 부여:
    α_i = 1 (균등 사전)
    α_i ← α_i + count_i  (관측으로 갱신)

predict_proba는 사후분포의 평균 (α_i / Σα).
sample_set은 사후분포에서 한 번 샘플링한 확률 벡터로 비복원 추출 →
다른 모델보다 더 다양한 5세트가 나오는 효과.

신뢰구간(`credible_interval`)은 Beta 마진(α_i, Σα - α_i) 분위수.
이 모델의 가치는 '학습해도 균등에서 못 벗어남'을 불확실성으로 정직하게
보여주는 것.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import beta as beta_dist

from app.services.data import LOTTO_PICK, Draw

from .base import NUM_BALLS, Recommender


class BayesianRecommender(Recommender):
    name = "bayesian"

    def __init__(self, prior: float = 1.0) -> None:
        self.prior = prior
        self._alpha: np.ndarray | None = None

    def fit(self, draws: list[Draw]) -> None:
        alpha = np.full(NUM_BALLS, self.prior, dtype=float)
        for d in draws:
            for n in d.numbers:
                alpha[n - 1] += 1
        self._alpha = alpha

    def predict_proba(self) -> np.ndarray:
        if self._alpha is None:
            raise RuntimeError("fit() 호출 후 predict_proba 가능")
        return self._alpha / self._alpha.sum()

    def sample_set(
        self,
        k: int = LOTTO_PICK,
        rng: np.random.Generator | None = None,
    ) -> tuple[int, ...]:
        if self._alpha is None:
            raise RuntimeError("fit() 호출 후 sample_set 가능")
        if rng is None:
            rng = np.random.default_rng()
        sampled_probs = rng.dirichlet(self._alpha)
        balls = np.arange(1, NUM_BALLS + 1)
        picked = rng.choice(balls, size=k, replace=False, p=sampled_probs)
        return tuple(sorted(int(n) for n in picked))

    def credible_interval(self, level: float = 0.95) -> np.ndarray:
        """각 번호의 marginal credible interval (Beta dist 기반).

        Returns:
            shape (45, 2). [:, 0] = lower, [:, 1] = upper.
        """
        if self._alpha is None:
            raise RuntimeError("fit() 호출 후 사용 가능")
        total = self._alpha.sum()
        a = self._alpha
        b = total - a
        lo = (1 - level) / 2
        hi = 1 - lo
        out = np.zeros((NUM_BALLS, 2))
        out[:, 0] = beta_dist.ppf(lo, a, b)
        out[:, 1] = beta_dist.ppf(hi, a, b)
        return out
