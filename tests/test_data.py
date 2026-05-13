from datetime import date
from pathlib import Path

import pytest

from app.services.data import LOTTO_PICK, Draw, load_draws


def test_draw_valid() -> None:
    d = Draw(round=1, drawn_at=date(2002, 12, 7), numbers=(10, 23, 29, 33, 37, 40), bonus=16)
    assert d.numbers == (10, 23, 29, 33, 37, 40)
    assert d.bonus == 16


def test_draw_unsorted_rejected() -> None:
    with pytest.raises(ValueError, match="정렬"):
        Draw(round=1, drawn_at=date(2002, 12, 7), numbers=(40, 23, 29, 33, 37, 10), bonus=16)


def test_draw_out_of_range_rejected() -> None:
    with pytest.raises(ValueError, match="번호 범위"):
        Draw(round=1, drawn_at=date(2002, 12, 7), numbers=(10, 23, 29, 33, 37, 46), bonus=16)


def test_draw_bonus_collision_rejected() -> None:
    with pytest.raises(ValueError, match="겹침"):
        Draw(round=1, drawn_at=date(2002, 12, 7), numbers=(10, 23, 29, 33, 37, 40), bonus=10)


def test_load_draws_real_csv() -> None:
    csv_path = Path(__file__).parent.parent / "data" / "lotto.csv"
    if not csv_path.exists():
        pytest.skip("data/lotto.csv 없음 (fetch_lotto.py 실행 필요)")
    draws = load_draws(csv_path)
    assert len(draws) >= 1000
    assert draws[0].round == 1
    assert draws[0].drawn_at == date(2002, 12, 7)
    assert draws[0].numbers == (10, 23, 29, 33, 37, 40)
    assert draws[0].bonus == 16
    # 모든 draw의 길이/범위 검증
    for d in draws:
        assert len(d.numbers) == LOTTO_PICK
        assert all(1 <= n <= 45 for n in d.numbers)
    # 회차 단조 증가 + 빠진 회차 없음
    rounds = [d.round for d in draws]
    assert rounds == list(range(1, len(draws) + 1))
