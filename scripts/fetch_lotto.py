"""로또 6/45 회차별 당첨번호 수집.

데이터 소스: https://smok95.github.io/lotto/results/all.json
- 1회차부터 최신회차까지 한 번의 요청으로 전체 수집
- GitHub Pages 호스팅 → 빠르고 안정적
- 동행복권 공식 API는 비-한국 IP에서 차단되어 사용 불가

사용법:
    python scripts/fetch_lotto.py                  # 전체 수집 → data/lotto.csv
    python scripts/fetch_lotto.py --output foo.csv
    python scripts/fetch_lotto.py --force          # 기존 CSV 덮어쓰기

JSON 스키마 (소스):
    {
      "draw_no": 1222,
      "numbers": [4, 11, 17, 22, 32, 41],
      "bonus_no": 34,
      "date": "2026-05-02T00:00:00Z",
      "divisions": [...],
      ...
    }
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import httpx

ALL_URL = "https://smok95.github.io/lotto/results/all.json"
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "data" / "lotto.csv"
CSV_FIELDS = ["round", "drawn_at", "n1", "n2", "n3", "n4", "n5", "n6", "bonus"]


def fetch_all() -> list[dict]:
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        resp = client.get(ALL_URL)
        resp.raise_for_status()
        return resp.json()


def to_row(record: dict) -> dict:
    nums = sorted(record["numbers"])
    if len(nums) != 6:
        raise ValueError(f"회차 {record.get('draw_no')}: 번호 6개 아님 ({nums})")
    return {
        "round": record["draw_no"],
        "drawn_at": record["date"][:10],  # ISO → YYYY-MM-DD
        "n1": nums[0], "n2": nums[1], "n3": nums[2],
        "n4": nums[3], "n5": nums[4], "n6": nums[5],
        "bonus": record["bonus_no"],
    }


def load_existing_rounds(path: Path) -> set[int]:
    if not path.exists():
        return set()
    with path.open() as f:
        return {int(row["round"]) for row in csv.DictReader(f)}


def write_rows(path: Path, rows: list[dict], append: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    write_header = not (append and path.exists())
    with path.open(mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true", help="기존 CSV 무시하고 덮어쓰기")
    args = parser.parse_args()

    print(f"수집 중: {ALL_URL}", file=sys.stderr)
    records = fetch_all()
    print(f"총 {len(records)}회차 수신", file=sys.stderr)

    existing = set() if args.force else load_existing_rounds(args.output)
    if existing:
        print(f"기존 CSV: {len(existing)}회차 적재됨, 신규만 추가", file=sys.stderr)

    new_rows = [to_row(r) for r in records if r["draw_no"] not in existing]
    if not new_rows:
        print("새 회차 없음.", file=sys.stderr)
        return 0

    new_rows.sort(key=lambda r: r["round"])
    append = bool(existing) and not args.force
    write_rows(args.output, new_rows, append=append)

    first, last = new_rows[0]["round"], new_rows[-1]["round"]
    print(f"{len(new_rows)}회차 추가 ({first} ~ {last}) → {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
