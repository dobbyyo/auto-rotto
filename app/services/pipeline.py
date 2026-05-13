"""파이프라인 — 데이터 로드 → 모델 학습 → 추천 생성.

웹 라우트와 스케줄러가 공유하는 핵심 함수들.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.services.data import Draw, load_draws
from app.services.recommender import (
    BayesianRecommender,
    LightGBMRecommender,
    MLPRecommender,
    RandomRecommender,
    Recommender,
    XGBoostRecommender,
    diversify,
)
from app.services.state import Recommendation, WeeklyState, now_iso, save_state
from app.services.tracking import record_picks

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CSV = ROOT / "data" / "lotto.csv"


def build_recommendation_models(*, with_xgboost: bool = True) -> list[Recommender]:
    """사용자에게 추천을 생성할 모델.

    30시드 백테스팅에서 평균 적중률 1위 = MLP (2.40%). 단일 모델로 5세트만 노출.
    `with_xgboost`는 historical compatibility용 — 무시됨.
    """
    return [MLPRecommender(warmup=50)]


def build_backtest_models(
    *,
    with_xgboost: bool = True,
    with_lightgbm: bool = True,
    with_mlp: bool = True,  # 사용자 추천에 쓰는 모델이라 항상 비교 포함
    with_bayesian: bool = True,
) -> list[Recommender]:
    """백테스팅 비교용 — Random 베이스라인 + 다양한 ML 알고리즘 비교.

    추천 페이지엔 MLP 하나만 노출하지만, 리더보드에서는 다양한 모델과 비교해
    'MLP가 정말 1위인가'를 시각화한다.
    """
    models: list[Recommender] = [RandomRecommender()]
    if with_bayesian:
        models.append(BayesianRecommender())
    if with_mlp:
        models.append(MLPRecommender(warmup=50))
    if with_xgboost:
        models.append(XGBoostRecommender(n_estimators=100, max_depth=4, warmup=50))
    if with_lightgbm:
        models.append(LightGBMRecommender(n_estimators=100, max_depth=4, warmup=50))
    return models


def generate_recommendations(
    draws: list[Draw],
    sets_per_model: int = 5,
    seed: int = 0,
    with_xgboost: bool = True,
) -> WeeklyState:
    """ML 모델 학습 후 다음 회차용 5세트씩 생성."""
    if not draws:
        raise ValueError("draws가 비어있음")

    rng = np.random.default_rng(seed)
    target_round = draws[-1].round + 1

    models = build_recommendation_models(with_xgboost=with_xgboost)
    for r in models:
        r.fit(draws)

    state = WeeklyState(target_round=target_round, generated_at=now_iso())

    for r in models:
        candidates: list[tuple[int, ...]] = [r.sample_set(rng=rng) for _ in range(sets_per_model * 5)]
        picked = diversify(candidates, k=sets_per_model, min_jaccard_distance=0.4)
        if len(picked) < sets_per_model:
            for c in candidates:
                if c not in picked:
                    picked.append(c)
                    if len(picked) == sets_per_model:
                        break

        state.recommendations[r.name] = [
            Recommendation(
                target_round=target_round,
                model_name=r.name,
                set_index=i,
                numbers=picked[i],
                created_at=state.generated_at,
            )
            for i in range(min(sets_per_model, len(picked)))
        ]
        # 누적 기록에 'pending' 으로 저장 — 추첨 후 weekly job이 검증
        record_picks(
            target_round=target_round,
            model=r.name,
            sets=[rec.numbers for rec in state.recommendations[r.name]],
            created_at=state.generated_at,
        )

    return state


def refresh_weekly_state(csv_path: Path = DEFAULT_CSV, **kwargs) -> WeeklyState:
    draws = load_draws(csv_path)
    state = generate_recommendations(draws, **kwargs)
    save_state(state)
    return state
