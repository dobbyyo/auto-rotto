"""문제 변형 실험 (D): 6개 번호 직접 예측이 아니라,
    회차의 '요약 통계'를 예측해본다.

타겟 후보:
    1) sum (회차 6번호의 합계) — 회귀 (sklearn에서 예측)
    2) odd_count (홀수 개수) — 분류
    3) high_count (23 이상 개수) — 분류

비교 베이스라인:
    - sum: 평균값 예측 (constant)
    - odd_count: 다수 클래스 예측

ML이 이 변형 문제도 못 푸는지 확인하면 "데이터에 신호 정말 없음"이라는 결론이 강화된다.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.services.data import HIGH_THRESHOLD, load_draws  # noqa: E402


def main() -> int:
    draws = load_draws(ROOT / "data" / "lotto.csv")

    # 회차별 요약
    sums = np.array([sum(d.numbers) for d in draws], dtype=np.int32)
    odds = np.array([sum(1 for n in d.numbers if n % 2) for d in draws], dtype=np.int32)
    highs = np.array([sum(1 for n in d.numbers if n >= HIGH_THRESHOLD) for d in draws], dtype=np.int32)

    # 피처: 직전 N회의 sum/odd/high 평균과 z-score
    N = 10
    n_total = len(draws)
    if n_total <= N:
        print("데이터 부족", file=sys.stderr)
        return 1

    # 각 t (>= N)에 대한 피처와 라벨
    X = []
    y_sum = []
    y_odd = []
    y_high = []
    for t in range(N, n_total):
        prev_sums = sums[t - N : t]
        prev_odds = odds[t - N : t]
        prev_highs = highs[t - N : t]
        feat = [
            prev_sums.mean(),
            prev_sums.std(),
            prev_odds.mean(),
            prev_odds.std(),
            prev_highs.mean(),
            prev_highs.std(),
            sums[t - 1],
            odds[t - 1],
            highs[t - 1],
            t % 4,
            t % 7,
            t % 13,
        ]
        X.append(feat)
        y_sum.append(sums[t])
        y_odd.append(odds[t])
        y_high.append(highs[t])

    X = np.array(X, dtype=np.float32)
    y_sum = np.array(y_sum)
    y_odd = np.array(y_odd)
    y_high = np.array(y_high)

    # 80% / 20% 시간순 분할 (랜덤 셔플 안 함)
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]

    print(f"학습 {split}회차 / 테스트 {len(X) - split}회차")
    print()

    # ===== 1) sum 예측 (회귀) =====
    y_train, y_test = y_sum[:split], y_sum[split:]
    baseline_pred = np.full_like(y_test, y_train.mean(), dtype=np.float64)
    baseline_mae = mean_absolute_error(y_test, baseline_pred)

    model = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=0)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    ml_mae = mean_absolute_error(y_test, pred)

    improvement = (baseline_mae - ml_mae) / baseline_mae * 100
    print(f"[sum 예측 - 회귀]")
    print(f"  Baseline (평균 예측) MAE: {baseline_mae:.2f}")
    print(f"  GradientBoosting   MAE: {ml_mae:.2f}")
    print(f"  개선: {improvement:+.2f}%")
    print()

    # ===== 2) odd_count 예측 (분류, 0~6) =====
    y_train, y_test = y_odd[:split], y_odd[split:]
    majority = np.bincount(y_train).argmax()
    baseline_acc = (y_test == majority).mean()

    model = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=0)
    model.fit(X_train, y_train)
    ml_acc = accuracy_score(y_test, model.predict(X_test))

    print(f"[odd_count 예측 - 분류]")
    print(f"  Baseline (다수 클래스={majority}) Acc: {baseline_acc:.4f}")
    print(f"  GradientBoosting              Acc: {ml_acc:.4f}")
    print(f"  개선: {(ml_acc - baseline_acc) * 100:+.2f}%p")
    print()

    # ===== 3) high_count 예측 (분류) =====
    y_train, y_test = y_high[:split], y_high[split:]
    majority = np.bincount(y_train).argmax()
    baseline_acc = (y_test == majority).mean()

    model = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=0)
    model.fit(X_train, y_train)
    ml_acc = accuracy_score(y_test, model.predict(X_test))

    print(f"[high_count 예측 - 분류]")
    print(f"  Baseline (다수 클래스={majority}) Acc: {baseline_acc:.4f}")
    print(f"  GradientBoosting              Acc: {ml_acc:.4f}")
    print(f"  개선: {(ml_acc - baseline_acc) * 100:+.2f}%p")
    print()

    print("→ ML이 baseline보다 의미 있게 낫지 않으면 회차의 요약 통계도 예측 불가 = 신호 없음 확정.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
