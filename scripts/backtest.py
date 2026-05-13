"""백테스팅 실행 스크립트.

전체 회차에 대해 워크-포워드 시뮬레이션 → 모델별 비교 표 출력.

사용법:
    python scripts/backtest.py
    python scripts/backtest.py --warmup 200 --refit-every 50 --skip-xgboost
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

# Project root in sys.path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.backtest.runner import BacktestConfig, format_report, run_backtest  # noqa: E402
from app.services.data import load_draws  # noqa: E402
from app.services.pipeline import build_backtest_models  # noqa: E402
from app.services.state import BACKTEST_CACHE_PATH, save_backtest_cache  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "lotto.csv")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--refit-every", type=int, default=50)
    parser.add_argument("--sets", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-xgboost", action="store_true", help="XGBoost 빼고 빠르게")
    parser.add_argument("--limit", type=int, default=None, help="최근 N회차만 사용")
    parser.add_argument(
        "--save-cache",
        action="store_true",
        help=f"리더보드 페이지용 JSON 캐시 저장 ({BACKTEST_CACHE_PATH})",
    )
    args = parser.parse_args()

    draws = load_draws(args.csv)
    if args.limit:
        draws = draws[-args.limit :]
    print(f"draws: {len(draws)}회차 ({draws[0].round} ~ {draws[-1].round})", file=sys.stderr)

    recommenders = build_backtest_models(with_xgboost=not args.skip_xgboost)

    cfg = BacktestConfig(
        warmup=args.warmup,
        sets_per_round=args.sets,
        refit_every=args.refit_every,
        seed=args.seed,
    )

    t0 = perf_counter()
    result = run_backtest(draws, recommenders, cfg)
    elapsed = perf_counter() - t0
    print(f"백테스팅 완료: {elapsed:.1f}s", file=sys.stderr)
    print()
    print(format_report(result))

    if args.save_cache:
        rows = []
        for name, m in result.per_model_metrics.items():
            chi2, p = result.chi_square[name]
            rows.append(
                {
                    "model": name,
                    "predictions": m.n_predictions,
                    "rank_1": m.rank_counts.get(1, 0),
                    "rank_2": m.rank_counts.get(2, 0),
                    "rank_3": m.rank_counts.get(3, 0),
                    "rank_4": m.rank_counts.get(4, 0),
                    "rank_5": m.rank_counts.get(5, 0),
                    "any_rank": m.any_rank,
                    "hit_rate": m.hit_rate,
                    "avg_matched": m.avg_matched,
                    "chi2": None if chi2 != chi2 else chi2,  # NaN guard
                    "p_value": None if p != p else p,
                }
            )
        payload = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "draws_count": len(draws),
            "config": {
                "warmup": cfg.warmup,
                "refit_every": cfg.refit_every,
                "sets_per_round": cfg.sets_per_round,
                "seed": cfg.seed,
            },
            "rows": rows,
        }
        save_backtest_cache(payload)
        print(f"캐시 저장: {BACKTEST_CACHE_PATH}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
