"""다층 퍼셉트론(MLP) 기반 추천기 — scikit-learn.

XGBoost/LightGBM과 동일 피처/타겟. 비선형 함수 근사 가능한 신경망으로
ML이 정말로 데이터에 신호가 없음을 다른 가설 클래스로 한 번 더 확인.
"""

from __future__ import annotations

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from app.services.data import Draw
from app.services.features import (
    NUM_BALLS,
    build_features,
    features_for_next_round,
)

from .base import Recommender


class MLPRecommender(Recommender):
    name = "mlp"

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (32, 16),
        max_iter: int = 100,
        warmup: int = 50,
        seed: int = 0,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.max_iter = max_iter
        self.warmup = warmup
        self.seed = seed
        self._model: MLPClassifier | None = None
        self._scaler: StandardScaler | None = None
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

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(bundle.X)
        model = MLPClassifier(
            hidden_layer_sizes=self.hidden_layer_sizes,
            max_iter=self.max_iter,
            random_state=self.seed,
            early_stopping=True,
            validation_fraction=0.1,
        )
        model.fit(X_scaled, bundle.y)
        self._model = model
        self._scaler = scaler

    def predict_proba(self) -> np.ndarray:
        if self._model is None or self._scaler is None:
            return np.full(NUM_BALLS, 1.0 / NUM_BALLS)
        X = features_for_next_round(self._draws)
        X_scaled = self._scaler.transform(X)
        raw = self._model.predict_proba(X_scaled)[:, 1]
        raw = np.maximum(raw, 1e-6)
        return raw / raw.sum()
