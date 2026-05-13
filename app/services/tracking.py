"""추천 이력 추적.

흐름:
    1. pipeline.generate_recommendations() 가 추천 5세트를 만들면 자동으로
       record_picks() 가 호출되어 history.json에 'pending' 상태로 저장됨.
    2. 매주 weekly job이 fetch_latest_data() 로 새 회차를 가져온 뒤,
       verify_pending(draws) 로 미검증 추천에 등수를 매김.
    3. /history 페이지가 누적 통계를 보여줌.

저장 형식 (data/history.json):
    {
      "picks": [
        {
          "target_round": 1223,
          "model": "mlp",
          "set_index": 0,
          "numbers": [1, 2, 13, 30, 38, 42],
          "created_at": "2026-05-09T...",
          "verified": false,
          "result": null
        },
        ...
      ]
    }
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.services.data import Draw

ROOT = Path(__file__).resolve().parent.parent.parent
HISTORY_PATH = ROOT / "data" / "history.json"

# 등수별 평균 상금 (원). 1·2등은 회차마다 변동이 커서 대표값.
PRIZE_KRW = {
    1: 2_000_000_000,  # 평균 약 20억
    2: 60_000_000,     # 평균 약 6천만
    3: 1_500_000,      # 평균 약 150만
    4: 50_000,         # 고정 5만
    5: 5_000,          # 고정 5천
}


@dataclass(slots=True)
class PickResult:
    actual_numbers: list[int]
    actual_bonus: int
    matched: int
    bonus_matched: bool
    rank: int | None  # 1~5, 꽝이면 None
    prize_krw: int    # 꽝이면 0

    @classmethod
    def score(cls, picked: list[int] | tuple[int, ...], draw: Draw) -> "PickResult":
        actual = set(draw.numbers)
        my = set(picked)
        matched = len(actual & my)
        bonus_matched = draw.bonus in my
        rank: int | None
        if matched == 6:
            rank = 1
        elif matched == 5 and bonus_matched:
            rank = 2
        elif matched == 5:
            rank = 3
        elif matched == 4:
            rank = 4
        elif matched == 3:
            rank = 5
        else:
            rank = None
        prize = PRIZE_KRW.get(rank, 0) if rank else 0
        return cls(
            actual_numbers=list(draw.numbers),
            actual_bonus=draw.bonus,
            matched=matched,
            bonus_matched=bonus_matched,
            rank=rank,
            prize_krw=prize,
        )


@dataclass(slots=True)
class TrackedPick:
    target_round: int
    model: str
    set_index: int
    numbers: list[int]
    created_at: str
    verified: bool = False
    result: PickResult | None = None

    def to_dict(self) -> dict[str, Any]:
        d = {
            "target_round": self.target_round,
            "model": self.model,
            "set_index": self.set_index,
            "numbers": list(self.numbers),
            "created_at": self.created_at,
            "verified": self.verified,
            "result": asdict(self.result) if self.result else None,
        }
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TrackedPick":
        result = None
        if d.get("result"):
            r = d["result"]
            result = PickResult(
                actual_numbers=list(r["actual_numbers"]),
                actual_bonus=r["actual_bonus"],
                matched=r["matched"],
                bonus_matched=r["bonus_matched"],
                rank=r.get("rank"),
                prize_krw=r.get("prize_krw", 0),
            )
        return cls(
            target_round=d["target_round"],
            model=d["model"],
            set_index=d["set_index"],
            numbers=list(d["numbers"]),
            created_at=d["created_at"],
            verified=d.get("verified", False),
            result=result,
        )


@dataclass(slots=True)
class History:
    picks: list[TrackedPick] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"picks": [p.to_dict() for p in self.picks]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "History":
        return cls(picks=[TrackedPick.from_dict(p) for p in d.get("picks", [])])


def load_history(path: Path = HISTORY_PATH) -> History:
    if not path.exists():
        return History()
    try:
        return History.from_dict(json.loads(path.read_text()))
    except (json.JSONDecodeError, KeyError):
        return History()


def save_history(history: History, path: Path = HISTORY_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history.to_dict(), ensure_ascii=False, indent=2))


def record_picks(
    target_round: int,
    model: str,
    sets: list[list[int] | tuple[int, ...]],
    created_at: str,
    path: Path = HISTORY_PATH,
) -> None:
    """동일 (model, target_round) 조합이 이미 있으면 갱신, 없으면 추가."""
    history = load_history(path)
    # 기존 (model, target_round) 모두 제거 (재생성 시 깔끔하게)
    history.picks = [
        p for p in history.picks
        if not (p.model == model and p.target_round == target_round and not p.verified)
    ]
    for i, nums in enumerate(sets):
        history.picks.append(
            TrackedPick(
                target_round=target_round,
                model=model,
                set_index=i,
                numbers=list(nums),
                created_at=created_at,
            )
        )
    save_history(history, path)


def verify_pending(draws: list[Draw], path: Path = HISTORY_PATH) -> int:
    """미검증 추천 중, 해당 회차가 draws에 있으면 결과 채움. 갱신된 픽 수 반환."""
    by_round = {d.round: d for d in draws}
    history = load_history(path)
    updated = 0
    for p in history.picks:
        if p.verified:
            continue
        d = by_round.get(p.target_round)
        if d is None:
            continue
        p.result = PickResult.score(p.numbers, d)
        p.verified = True
        updated += 1
    if updated:
        save_history(history, path)
    return updated


@dataclass(slots=True)
class HistoryStats:
    total_picks: int
    verified_picks: int
    pending_picks: int
    rank_counts: dict[int, int]
    total_prize_krw: int
    rounds_tracked: int


def compute_stats(history: History) -> HistoryStats:
    verified = [p for p in history.picks if p.verified and p.result]
    rank_counts = {i: 0 for i in range(1, 6)}
    total_prize = 0
    for p in verified:
        if p.result and p.result.rank is not None:
            rank_counts[p.result.rank] += 1
            total_prize += p.result.prize_krw
    rounds = {p.target_round for p in verified}
    return HistoryStats(
        total_picks=len(history.picks),
        verified_picks=len(verified),
        pending_picks=len(history.picks) - len(verified),
        rank_counts=rank_counts,
        total_prize_krw=total_prize,
        rounds_tracked=len(rounds),
    )
