"""균등 무작위 추천기.

베이스라인 — 다른 모델은 이것보다 통계적으로 우월해야 의미가 있음.
"""

from __future__ import annotations

import numpy as np

from app.services.data import Draw

from .base import NUM_BALLS, Recommender


class RandomRecommender(Recommender):
    name = "random"

    def fit(self, draws: list[Draw]) -> None:
        # 학습할 게 없음
        pass

    def predict_proba(self) -> np.ndarray:
        return np.full(NUM_BALLS, 1.0 / NUM_BALLS)
