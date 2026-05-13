"""LightGBM 기반 추천기.

XGBoost와 동일 피처/타겟. 알고리즘이 다른 클래식 ML로 비교 가치.
LightGBM은 leaf-wise 성장으로 빠르고 높은 차원에서 강함.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np

from app.services.data import Draw
from app.services.features import (
    NUM_BALLS,
    build_features,
    features_for_next_round,
)

from .base import Recommender


class LightGBMRecommender(Recommender):
    name = "lightgbm"

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 4,
        num_leaves: int = 15,
        learning_rate: float = 0.05,
        warmup: int = 50,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate
        self.warmup = warmup
        self._model: lgb.LGBMClassifier | None = None
        self._draws: list[Draw] = []

    def fit(self, draws: list[Draw]) -> None:
        self._draws = list(draws)
        if len(draws) <= self.warmup + 5:
            self._model = None
            return

        bundle = build_features(draws, warmup=self.warmup)
        if bundle.X.shape[0] == 0:
            self._model = None
            return

        model = lgb.LGBMClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            num_leaves=self.num_leaves,
            learning_rate=self.learning_rate,
            objective="binary",
            verbosity=-1,
            n_jobs=-1,
        )
        model.fit(bundle.X, bundle.y)
        self._model = model

    def predict_proba(self) -> np.ndarray:
        if self._model is None:
            return np.full(NUM_BALLS, 1.0 / NUM_BALLS)
        X = features_for_next_round(self._draws)
        raw = self._model.predict_proba(X)[:, 1]
        raw = np.maximum(raw, 1e-6)
        return raw / raw.sum()
