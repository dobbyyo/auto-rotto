from datetime import date

import pytest

from app.backtest.metrics import (
    aggregate,
    chi_square_vs_uniform,
    match_set,
)
from app.backtest.runner import BacktestConfig, run_backtest
from app.services.data import Draw
from app.services.recommender import (
    BayesianRecommender,
    RandomRecommender,
)


def _draw(rd: int, nums: tuple[int, int, int, int, int, int], bonus: int) -> Draw:
    return Draw(round=rd, drawn_at=date(2002, 1, 1), numbers=nums, bonus=bonus)


def test_match_set_first_place() -> None:
    actual = _draw(1, (1, 2, 3, 4, 5, 6), 7)
    r = match_set((1, 2, 3, 4, 5, 6), actual)
    assert r.matched == 6
    assert r.rank == 1


def test_match_set_second_place_with_bonus() -> None:
    actual = _draw(1, (1, 2, 3, 4, 5, 6), 7)
    r = match_set((1, 2, 3, 4, 5, 7), actual)
    assert r.matched == 5
    assert r.bonus_matched is True
    assert r.rank == 2


def test_match_set_third_place() -> None:
    actual = _draw(1, (1, 2, 3, 4, 5, 6), 7)
    r = match_set((1, 2, 3, 4, 5, 8), actual)
    assert r.matched == 5
    assert r.bonus_matched is False
    assert r.rank == 3


def test_match_set_no_rank() -> None:
    actual = _draw(1, (1, 2, 3, 4, 5, 6), 7)
    r = match_set((10, 20, 30, 40, 41, 42), actual)
    assert r.matched == 0
    assert r.rank is None


def test_aggregate_counts() -> None:
    actual = _draw(1, (1, 2, 3, 4, 5, 6), 7)
    matches = [
        match_set((1, 2, 3, 4, 5, 6), actual),  # 1등
        match_set((1, 2, 3, 4, 5, 7), actual),  # 2등 (보너스)
        match_set((1, 2, 3, 4, 5, 8), actual),  # 3등
        match_set((1, 2, 3, 8, 9, 10), actual),  # 5등
        match_set((10, 20, 30, 40, 41, 42), actual),  # 꽝
    ]
    m = aggregate("test", matches)
    assert m.n_predictions == 5
    assert m.rank_counts[1] == 1
    assert m.rank_counts[2] == 1
    assert m.rank_counts[3] == 1
    assert m.rank_counts[5] == 1
    assert m.any_rank == 4


def test_chi_square_uniform_random_passes() -> None:
    """무작위 추천기로 충분히 많이 시뮬하면 카이제곱 p > 0.05여야 (균등 가정 통과)."""
    import numpy as np

    rng = np.random.default_rng(0)
    actual = _draw(1, (1, 2, 3, 4, 5, 6), 7)
    matches = []
    for _ in range(2000):
        picked = tuple(sorted(rng.choice(np.arange(1, 46), size=6, replace=False).tolist()))
        matches.append(match_set(picked, actual))
    chi2, p = chi_square_vs_uniform(matches)
    # 무작위가 무작위 가설을 통과하는 게 정상. p < 0.001이면 뭔가 잘못됨.
    assert p > 0.001


def test_run_backtest_smoke() -> None:
    """짧은 데이터셋으로 백테스팅이 끝까지 돌아가는지만 확인."""
    import random

    rng = random.Random(0)

    def random_draw(rd: int) -> Draw:
        nums = tuple(sorted(rng.sample(range(1, 46), 6)))
        bonus = rng.choice([n for n in range(1, 46) if n not in nums])
        return Draw(round=rd, drawn_at=date(2002, 1, 1), numbers=nums, bonus=bonus)  # type: ignore[arg-type]

    draws = [random_draw(i) for i in range(1, 121)]  # 120 draws
    cfg = BacktestConfig(warmup=100, sets_per_round=2, refit_every=10, seed=1)
    result = run_backtest(
        draws, [RandomRecommender(), BayesianRecommender()], config=cfg
    )
    assert "random" in result.per_model_metrics
    assert "bayesian" in result.per_model_metrics
    # 120 draws, warmup=100 → 20회차 평가 × 2 sets = 40 predictions
    assert result.per_model_metrics["random"].n_predictions == 40
    assert result.per_model_metrics["bayesian"].n_predictions == 40


def test_run_backtest_warmup_validation() -> None:
    draws = [
        Draw(round=i, drawn_at=date(2002, 1, 1), numbers=(1, 2, 3, 4, 5, 6), bonus=7)
        for i in range(1, 11)
    ]
    cfg = BacktestConfig(warmup=100)
    with pytest.raises(ValueError, match="warmup"):
        run_backtest(draws, [RandomRecommender()], config=cfg)
