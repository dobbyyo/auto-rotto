"""Recommender 공통 인터페이스.

모든 추천 모델은 다음 계약을 따른다:

    1. fit(draws): 과거 회차로 학습. 호출 가능 횟수 무관 (idempotent하게 작성).
    2. predict_proba(): 1~45 각 번호의 출현 확률, shape (45,), sum=1.
    3. sample_set(k): 비복원 가중 샘플링으로 k개 번호 정렬해 반환.

인터페이스가 통일되면:
    - Ensemble은 predict_proba 가중평균
    - 백테스팅 / 평가는 sample_set 호출 한 줄로 끝
    - 새 모델 추가 = 클래스 하나 더
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from app.services.data import LOTTO_PICK, LOTTO_RANGE, Draw

NUM_BALLS = len(LOTTO_RANGE)  # 45


class Recommender(ABC):
    """모든 모델의 베이스 클래스."""

    name: str

    @abstractmethod
    def fit(self, draws: list[Draw]) -> None:
        """과거 회차로 학습."""

    @abstractmethod
    def predict_proba(self) -> np.ndarray:
        """shape (45,), sum=1. index i는 번호 (i+1)의 확률."""

    def sample_set(
        self,
        k: int = LOTTO_PICK,
        rng: np.random.Generator | None = None,
    ) -> tuple[int, ...]:
        """비복원 가중 샘플링으로 k개 번호 정렬해 반환.

        predict_proba가 정상 분포라는 전제에서 동작 — 별도 검증은 하지 않음.
        다양한 모델이 같은 샘플링 로직을 공유하도록 베이스에서 구현.
        """
        if rng is None:
            rng = np.random.default_rng()
        probs = self.predict_proba()
        balls = np.arange(1, NUM_BALLS + 1)
        picked = rng.choice(balls, size=k, replace=False, p=probs)
        return tuple(sorted(int(n) for n in picked))
