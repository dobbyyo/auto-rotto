"""ML 기반 추천 모델만 노출.

- BayesianRecommender: Dirichlet-Multinomial (확률적 학습)
- XGBoostRecommender: 그래디언트 부스팅 (피처 엔지니어링 + 진짜 ML)
- RandomRecommender: 균등 무작위 (백테스팅 비교용 베이스라인 전용)
"""

from .base import NUM_BALLS, Recommender
from .bayesian import BayesianRecommender
from .lgbm import LightGBMRecommender
from .mlp import MLPRecommender
from .random import RandomRecommender
from .xgb import XGBoostRecommender

__all__ = [
    "NUM_BALLS",
    "BayesianRecommender",
    "LightGBMRecommender",
    "MLPRecommender",
    "RandomRecommender",
    "Recommender",
    "XGBoostRecommender",
]


def diversify(
    candidates: list[tuple[int, ...]],
    k: int,
    min_jaccard_distance: float = 0.5,
) -> list[tuple[int, ...]]:
    """후보 세트 중 서로 자카드 거리 이상 떨어진 k개를 그리디 선택.

    추천 5세트가 거의 같지 않게 하기 위한 유틸. 모델 클래스가 아니므로
    여기 둠.
    """
    selected: list[tuple[int, ...]] = []
    selected_sets: list[set[int]] = []
    for c in candidates:
        cs = set(c)
        if all(_jaccard_distance(cs, s) >= min_jaccard_distance for s in selected_sets):
            selected.append(c)
            selected_sets.append(cs)
            if len(selected) >= k:
                break
    return selected


def _jaccard_distance(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 0.0
    return 1 - len(a & b) / len(a | b)
