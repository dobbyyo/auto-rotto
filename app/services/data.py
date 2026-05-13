"""로또 데이터 로딩 유틸.

CSV 형식 (`data/lotto.csv`):
    round, drawn_at, n1..n6, bonus
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path

LOTTO_RANGE = range(1, 46)  # 1..45
LOTTO_PICK = 6
HIGH_THRESHOLD = 23  # 1~22=저, 23~45=고


@dataclass(frozen=True, slots=True)
class Draw:
    round: int
    drawn_at: date
    numbers: tuple[int, int, int, int, int, int]  # sorted
    bonus: int

    def __post_init__(self) -> None:
        if len(self.numbers) != LOTTO_PICK:
            raise ValueError(f"6개 번호 필요, 받은 것: {self.numbers}")
        if list(self.numbers) != sorted(self.numbers):
            raise ValueError(f"번호는 정렬되어야 함: {self.numbers}")
        if not all(n in LOTTO_RANGE for n in self.numbers):
            raise ValueError(f"번호 범위 1~45: {self.numbers}")
        if self.bonus not in LOTTO_RANGE:
            raise ValueError(f"보너스 범위 1~45: {self.bonus}")
        if self.bonus in self.numbers:
            raise ValueError(f"보너스가 본번호와 겹침: {self.bonus} in {self.numbers}")


def load_draws(csv_path: Path) -> list[Draw]:
    """CSV에서 Draw 리스트 로드. 회차 오름차순."""
    draws: list[Draw] = []
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            nums = tuple(int(row[f"n{i}"]) for i in range(1, 7))
            draws.append(
                Draw(
                    round=int(row["round"]),
                    drawn_at=date.fromisoformat(row["drawn_at"]),
                    numbers=nums,  # type: ignore[arg-type]
                    bonus=int(row["bonus"]),
                )
            )
    draws.sort(key=lambda d: d.round)
    return draws
