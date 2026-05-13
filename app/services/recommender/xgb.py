"""XGBoost 기반 추천기.

각 (회차, 번호=1..45) 조합을 1개 샘플로, '다음 회차에 등장' 여부를 이진 분류.
피처: 최근 N회 출현 횟수, 마지막 등장 후 경과, 회차 모듈로, 직전 회차 통계 등.

학습 후 다음 회차에 대해서는 45개 번호의 등장 확률을 예측 → 정규화하여
predict_proba 반환.

데이터가 본질적으로 i.i.d.라면 이 모델도 균등에 수렴하겠지만, 피처 엔지니어링이
어떤 미세한 신호라도 잡아내는지 확인하는 게 가치.
"""

from __future__ import annotations

import numpy as np
import xgboost as xgb

from app.services.data import Draw
from app.services.features import (
    NUM_BALLS,
    NUM_FEATURES,
    build_features,
    features_for_next_round,
)

from .base import Recommender


class XGBoostRecommender(Recommender):
    name = "xgboost"

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        warmup: int = 50,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.warmup = warmup
        self._model: xgb.XGBClassifier | None = None
        self._draws: list[Draw] = []

    def fit(self, draws: list[Draw]) -> None:
        self._draws = list(draws)
        if len(draws) <= self.warmup + 5:
            # 데이터 부족: 모델 없이 균등 fallback
            self._model = None
            return

        bundle = build_features(draws, warmup=self.warmup)
        if bundle.X.shape[0] == 0:
            self._model = None
            return

        # 양성 클래스 비율 = 6/45 ≈ 0.133. scale_pos_weight는 1 그대로 둠
        # (확률 보정만 필요하므로 굳이 가중치 안 줘도 OK).
        model = xgb.XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            verbosity=0,
            n_jobs=-1,
        )
        model.fit(bundle.X, bundle.y)
        self._model = model

    def predict_proba(self) -> np.ndarray:
        if self._model is None:
            return np.full(NUM_BALLS, 1.0 / NUM_BALLS)
        X = features_for_next_round(self._draws)
        # XGBClassifier.predict_proba → shape (45, 2), [:, 1] = P(등장)
        raw = self._model.predict_proba(X)[:, 1]
        # 음수 / 0 처리 후 정규화
        raw = np.maximum(raw, 1e-6)
        return raw / raw.sum()

    def feature_importance(self) -> dict[str, float] | None:
        """학습된 피처별 importance. 없으면 None."""
        if self._model is None:
            return None
        from app.services.features import FEATURE_NAMES

        booster = self._model.get_booster()
        score = booster.get_score(importance_type="gain")
        # XGBoost는 f0, f1, ... 형식으로 키를 줌
        named = {}
        for k, v in score.items():
            idx = int(k.lstrip("f"))
            if idx < NUM_FEATURES:
                named[FEATURE_NAMES[idx]] = float(v)
        return named
