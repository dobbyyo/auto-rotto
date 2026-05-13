"""모든 추천기에 공통 적용되는 계약 테스트.

새 모델 추가 시 _make_recommenders에만 추가하면 된다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.services.data import Draw, load_draws
from app.services.recommender import (
    NUM_BALLS,
    BayesianRecommender,
    RandomRecommender,
    Recommender,
    XGBoostRecommender,
    diversify,
)


def _real_draws() -> list[Draw]:
    csv = Path(__file__).parent.parent / "data" / "lotto.csv"
    if not csv.exists():
        pytest.skip("data/lotto.csv 없음")
    return load_draws(csv)


def _make_recommenders() -> list[Recommender]:
    return [
        RandomRecommender(),
        BayesianRecommender(),
        # XGBoost는 학습이 무거워서 작은 설정으로
        XGBoostRecommender(n_estimators=50, max_depth=3, warmup=50),
    ]


@pytest.mark.parametrize("rec", _make_recommenders(), ids=lambda r: r.name)
def test_proba_shape_sum_positive(rec: Recommender) -> None:
    rec.fit(_real_draws())
    p = rec.predict_proba()
    assert p.shape == (NUM_BALLS,)
    assert np.isclose(p.sum(), 1.0), f"{rec.name}: sum={p.sum()}"
    assert (p > 0).all(), f"{rec.name}: 일부 확률이 0 이하"


@pytest.mark.parametrize("rec", _make_recommenders(), ids=lambda r: r.name)
def test_sample_set_six_unique_in_range(rec: Recommender) -> None:
    rec.fit(_real_draws())
    rng = np.random.default_rng(42)
    s = rec.sample_set(k=6, rng=rng)
    assert len(s) == 6
    assert len(set(s)) == 6
    assert list(s) == sorted(s)
    assert all(1 <= n <= 45 for n in s)


@pytest.mark.parametrize("rec", _make_recommenders(), ids=lambda r: r.name)
def test_sample_set_reproducible(rec: Recommender) -> None:
    rec.fit(_real_draws())
    s1 = rec.sample_set(rng=np.random.default_rng(7))
    s2 = rec.sample_set(rng=np.random.default_rng(7))
    assert s1 == s2, f"{rec.name}: 같은 시드인데 다름"


def test_bayesian_credible_interval() -> None:
    rec = BayesianRecommender()
    rec.fit(_real_draws())
    ci = rec.credible_interval(level=0.95)
    assert ci.shape == (NUM_BALLS, 2)
    assert (ci[:, 0] < ci[:, 1]).all()
    assert (ci >= 0).all() and (ci <= 1).all()
    mean = rec.predict_proba()
    assert (ci[:, 0] <= mean).all() and (mean <= ci[:, 1]).all()


def test_bayesian_sample_set_varies() -> None:
    """Bayesian은 매 호출 사후분포에서 새로 샘플링 → 다양성 큼."""
    draws = _real_draws()
    rec = BayesianRecommender()
    rec.fit(draws)
    rng = np.random.default_rng(0)
    samples = {rec.sample_set(rng=rng) for _ in range(20)}
    assert len(samples) >= 15


def test_empty_draws_does_not_crash() -> None:
    """빈 데이터로 fit해도 죽지 않아야 (백테스팅 워밍업에서 발생)."""
    for rec in _make_recommenders():
        rec.fit([])
        p = rec.predict_proba()
        assert p.shape == (NUM_BALLS,)
        assert np.isclose(p.sum(), 1.0)


def test_xgboost_feature_importance() -> None:
    rec = XGBoostRecommender(n_estimators=50, max_depth=3)
    rec.fit(_real_draws())
    imp = rec.feature_importance()
    assert imp is not None
    assert len(imp) > 0
    assert all(v > 0 for v in imp.values())


def test_diversify_picks_different_sets() -> None:
    cands = [
        (1, 2, 3, 4, 5, 6),
        (1, 2, 3, 4, 5, 7),  # 거의 같음
        (10, 20, 30, 40, 41, 42),  # 매우 다름
        (15, 25, 35, 45, 11, 22),
    ]
    picked = diversify(cands, k=3, min_jaccard_distance=0.6)
    assert len(picked) == 3
    assert len(set(picked)) == 3
