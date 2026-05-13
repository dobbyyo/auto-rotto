"""앱 상태 관리 — 현재 주간 추천, 백테스팅 캐시, 매칭 결과.

Postgres 도입 전까지 JSON 파일로 단순 영속화. 키는 '주차 (target_round)'.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
STATE_PATH = ROOT / "data" / "state.json"
BACKTEST_CACHE_PATH = ROOT / "data" / "backtest_cache.json"


@dataclass(slots=True)
class Recommendation:
    target_round: int
    model_name: str
    set_index: int
    numbers: tuple[int, ...]
    created_at: str  # ISO


@dataclass(slots=True)
class WeeklyState:
    target_round: int
    generated_at: str
    recommendations: dict[str, list[Recommendation]] = field(default_factory=dict)  # model -> sets

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_round": self.target_round,
            "generated_at": self.generated_at,
            "recommendations": {
                m: [asdict(r) | {"numbers": list(r.numbers)} for r in recs]
                for m, recs in self.recommendations.items()
            },
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "WeeklyState":
        recs = {
            m: [
                Recommendation(
                    target_round=r["target_round"],
                    model_name=r["model_name"],
                    set_index=r["set_index"],
                    numbers=tuple(r["numbers"]),
                    created_at=r["created_at"],
                )
                for r in lst
            ]
            for m, lst in d.get("recommendations", {}).items()
        }
        return cls(
            target_round=d["target_round"],
            generated_at=d["generated_at"],
            recommendations=recs,
        )


def save_state(state: WeeklyState, path: Path = STATE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state.to_dict(), ensure_ascii=False, indent=2))


def load_state(path: Path = STATE_PATH) -> WeeklyState | None:
    if not path.exists():
        return None
    try:
        return WeeklyState.from_dict(json.loads(path.read_text()))
    except (json.JSONDecodeError, KeyError):
        return None


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def save_backtest_cache(payload: dict[str, Any], path: Path = BACKTEST_CACHE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))


def load_backtest_cache(path: Path = BACKTEST_CACHE_PATH) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
