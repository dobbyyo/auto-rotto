# ADR-002: 모델 라인업 축소 — ML만 남김

**Status:** Accepted
**Date:** 2026-05-08
**Supersedes:** ADR-001

## Context

ADR-001에서 6모델 라인업으로 결정했지만, 실제 구현 후 사용자 피드백에서 모호함이 드러남:

> "이게 다 ML로 학습한 건가? Random/Frequency/CoOccurrence는 그냥 카운트 아닌가?"

맞는 지적. 6모델 중 진짜로 데이터에서 파라미터를 학습하는 건 **XGBoost 하나**, Bayesian은 약한 의미로 학습이라 부를 수 있음. 나머지는:

- **Frequency** = 히스토그램 정규화 (학습 X)
- **CoOccurrence** = 페어 카운트 + PMI 수식 (학습 X)
- **Constraint** = 다른 모델 결과 필터 (학습 X)
- **Ensemble** = 다른 모델 가중평균 (학습 X)
- **Random** = 균등 분포 상수 (학습 X)

이 차이를 사용자 화면에 한꺼번에 노출하면 "ML 추천 5세트"라는 메시지와 어긋남.

## Decision

**사용자 추천 페이지에는 XGBoost + Bayesian만**. 백테스팅 비교에는 Random을 베이스라인으로 추가.

추천 모델: **2개**
- `XGBoostRecommender` — 진짜 ML
- `BayesianRecommender` — 확률적 학습

백테스팅 전용:
- `RandomRecommender` — 균등 무작위 베이스라인 (통계 검정 기준)

## 제거된 모델

- `FrequencyRecommender`, `CoOccurrenceRecommender`, `ConstraintRecommender`, `EnsembleRecommender` — 코드 + 테스트 + 문서에서 삭제

## Consequences

### 좋아지는 것
- 추천 페이지가 단순해짐 — "내 5개"만 보고 싶은 사용자에 적합
- "ML로 학습한 추천"이라는 메시지와 코드가 일치
- 코드/테스트 수가 줄어 유지보수 부담 감소
- 백테스팅이 "ML(2) vs 무작위(1)" 깔끔한 3-way 비교

### 나빠지는 것
- 비교 풍부도 감소 (이전엔 6-way 비교 그래프 가능했음)
- 향후 "통계 모델도 같이 비교하고 싶다" 요구 시 코드 복원 필요 (git history에서 가져오면 됨)

### 백테스팅 결과 (재실행 후)

| 모델 | 적중률 | p-value (균등 가설) | 1/2/3등 |
|---|---|---|---|
| Random | 2.58% | 0.77 | 0/0/0 |
| Bayesian | 2.27% | 0.78 | 0/0/**1** |
| XGBoost | 2.35% | 0.92 | 0/0/0 |

**Bayesian이 1022회차 평가 중 3등 1번 등장** — 우연일 가능성 매우 큼 (5110 추천 중 1번). 다른 시드로 재실행하면 사라질 가능성 높음.

세 모델 모두 χ² p-value ≥ 0.5 → **균등 무작위 가설 통과** = "ML도 무작위와 통계적으로 다르지 않다"는 프로젝트의 정직한 결론 그대로.
