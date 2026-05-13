from collections import Counter

import numpy as np
import pytest

from app.services.recommender import NUM_BALLS, RandomRecommender


def test_proba_uniform_and_normalized() -> None:
    r = RandomRecommender()
    r.fit([])
    p = r.predict_proba()
    assert p.shape == (NUM_BALLS,)
    assert np.isclose(p.sum(), 1.0)
    assert np.allclose(p, 1.0 / NUM_BALLS)


def test_sample_set_returns_six_unique_sorted() -> None:
    r = RandomRecommender()
    r.fit([])
    rng = np.random.default_rng(42)
    s = r.sample_set(k=6, rng=rng)
    assert len(s) == 6
    assert len(set(s)) == 6  # unique
    assert list(s) == sorted(s)
    assert all(1 <= n <= 45 for n in s)


def test_sample_set_reproducible_with_seed() -> None:
    r = RandomRecommender()
    r.fit([])
    s1 = r.sample_set(rng=np.random.default_rng(123))
    s2 = r.sample_set(rng=np.random.default_rng(123))
    assert s1 == s2


def test_sample_distribution_roughly_uniform() -> None:
    """충분히 많이 샘플링하면 각 번호가 거의 균등하게 등장."""
    r = RandomRecommender()
    r.fit([])
    rng = np.random.default_rng(0)
    counts: Counter[int] = Counter()
    n_trials = 5000
    for _ in range(n_trials):
        for n in r.sample_set(rng=rng):
            counts[n] += 1
    expected = n_trials * 6 / NUM_BALLS  # 666.67
    for n in range(1, 46):
        # ±15% 허용. 균등이면 거의 확실히 안에 들어옴
        assert 0.85 * expected < counts[n] < 1.15 * expected, (
            f"번호 {n}: {counts[n]} (기대 {expected:.0f})"
        )
