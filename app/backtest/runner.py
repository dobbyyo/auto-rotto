"""워크-포워드 백테스팅 러너.

각 회차 t에 대해:
    1. draws[:t]로 모든 모델을 fit
    2. 각 모델이 5세트 추천
    3. 실제 draws[t]와 비교해 매칭 결과 기록

비용 절감을 위해 'refit_every' 옵션 — N회차마다만 재학습.
무거운 모델(XGBoost) 백테스팅 시 권장.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.services.data import Draw
from app.services.recommender import Recommender

from .metrics import MatchResult, ModelMetrics, aggregate, chi_square_vs_uniform, match_set


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    warmup: int = 100  # 워밍업: warmup 회차까지는 학습만, 평가 안 함
    sets_per_round: int = 5  # 회차당 추천 세트 수
    refit_every: int = 1  # N회차마다 재학습 (1=매 회차)
    seed: int = 42


@dataclass(frozen=True, slots=True)
class BacktestResult:
    config: BacktestConfig
    per_model_matches: dict[str, list[MatchResult]]
    per_model_metrics: dict[str, ModelMetrics]
    chi_square: dict[str, tuple[float, float]]  # name -> (stat, p)


def run_backtest(
    draws: list[Draw],
    recommenders: list[Recommender],
    config: BacktestConfig | None = None,
) -> BacktestResult:
    cfg = config or BacktestConfig()
    if len(draws) <= cfg.warmup:
        raise ValueError(f"draws({len(draws)}) <= warmup({cfg.warmup})")

    rng = np.random.default_rng(cfg.seed)
    matches: dict[str, list[MatchResult]] = {r.name: [] for r in recommenders}

    last_fit_t = -1
    for t in range(cfg.warmup, len(draws)):
        # 재학습 결정
        if last_fit_t < 0 or (t - last_fit_t) >= cfg.refit_every:
            train = draws[:t]
            for r in recommenders:
                r.fit(train)
            last_fit_t = t

        actual = draws[t]
        for r in recommenders:
            for _ in range(cfg.sets_per_round):
                picked = r.sample_set(rng=rng)
                matches[r.name].append(match_set(picked, actual))

    metrics = {name: aggregate(name, ms) for name, ms in matches.items()}
    chi = {name: chi_square_vs_uniform(ms) for name, ms in matches.items()}
    return BacktestResult(
        config=cfg,
        per_model_matches=matches,
        per_model_metrics=metrics,
        chi_square=chi,
    )


def format_report(result: BacktestResult) -> str:
    """모델 비교 표를 텍스트로."""
    lines: list[str] = []
    lines.append(
        f"백테스팅: warmup={result.config.warmup}, sets/round={result.config.sets_per_round}, "
        f"refit_every={result.config.refit_every}"
    )
    lines.append("")
    headers = (
        "model",
        "preds",
        "1등",
        "2등",
        "3등",
        "4등",
        "5등",
        "any",
        "hit_rate",
        "avg_match",
        "χ² vs unif",
        "p-value",
    )
    widths = [
        max(len(h), 18 if h == "model" else len(h) + 2)
        for h in headers
    ]
    lines.append(" | ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True)))
    lines.append("-+-".join("-" * w for w in widths))

    for name, m in result.per_model_metrics.items():
        chi2, p = result.chi_square[name]
        row = (
            name,
            str(m.n_predictions),
            str(m.rank_counts.get(1, 0)),
            str(m.rank_counts.get(2, 0)),
            str(m.rank_counts.get(3, 0)),
            str(m.rank_counts.get(4, 0)),
            str(m.rank_counts.get(5, 0)),
            str(m.any_rank),
            f"{m.hit_rate:.4f}",
            f"{m.avg_matched:.4f}",
            f"{chi2:.2f}" if not np.isnan(chi2) else "—",
            f"{p:.3f}" if not np.isnan(p) else "—",
        )
        lines.append(" | ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)))

    return "\n".join(lines)
