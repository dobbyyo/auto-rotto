"""멀티 시드 백테스트 — 시드 변동성으로 '차이가 노이즈인지' 진단.

같은 모델·데이터·설정으로 시드만 바꿔 N회 돌리고 적중률 분포를 비교.

해석:
    - Random이 시드마다 들쭉날쭉 + ML도 들쭉날쭉 + 평균이 비슷 → 차이는 노이즈
    - Random은 일관, ML은 일관되게 더 낮음 → 진짜 학습이 깨진 것
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.backtest.runner import BacktestConfig, run_backtest  # noqa: E402
from app.services.data import load_draws  # noqa: E402
from app.services.pipeline import build_backtest_models  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--refit-every", type=int, default=100)
    parser.add_argument("--sets", type=int, default=5)
    parser.add_argument("--skip-xgboost", action="store_true")
    parser.add_argument("--skip-lightgbm", action="store_true")
    parser.add_argument("--with-mlp", action="store_true")
    args = parser.parse_args()

    draws = load_draws(ROOT / "data" / "lotto.csv")

    results: dict[str, list[float]] = {}
    rank_counts: dict[str, list[dict[int, int]]] = {}

    print(f"draws: {len(draws)}회차, seeds: {args.seeds}", file=sys.stderr)

    t0 = perf_counter()
    for seed in args.seeds:
        recs = build_backtest_models(
            with_xgboost=not args.skip_xgboost,
            with_lightgbm=not args.skip_lightgbm,
            with_mlp=args.with_mlp,
        )
        cfg = BacktestConfig(
            warmup=args.warmup,
            sets_per_round=args.sets,
            refit_every=args.refit_every,
            seed=seed,
        )
        result = run_backtest(draws, recs, cfg)
        for name, m in result.per_model_metrics.items():
            results.setdefault(name, []).append(m.hit_rate)
            rank_counts.setdefault(name, []).append(dict(m.rank_counts))
        print(f"  seed={seed}: 완료", file=sys.stderr)
    print(f"총 소요: {perf_counter() - t0:.1f}s", file=sys.stderr)
    print()

    # 표 출력
    print(f"{'model':<15} | {'mean':>7} | {'std':>6} | {'min':>6} | {'max':>6} | per-seed hit_rates")
    print("-" * 100)
    for name, hits in results.items():
        mean = statistics.mean(hits)
        std = statistics.stdev(hits) if len(hits) > 1 else 0
        rates_str = " ".join(f"{h:.4f}" for h in hits)
        print(
            f"{name:<15} | {mean:.4f} | {std:.4f} | {min(hits):.4f} | {max(hits):.4f} | {rates_str}"
        )

    # 모델별 1/2/3등 합산
    print()
    print(f"{'model':<15} | {'1등':>4} | {'2등':>4} | {'3등':>4} | {'4등':>4} | {'5등':>4}  (시드 합산)")
    print("-" * 80)
    for name, rcs in rank_counts.items():
        totals = {r: sum(rc.get(r, 0) for rc in rcs) for r in range(1, 6)}
        print(
            f"{name:<15} | {totals[1]:>4} | {totals[2]:>4} | {totals[3]:>4} | {totals[4]:>4} | {totals[5]:>4}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
