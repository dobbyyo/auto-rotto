# Roadmap

체크하면서 진행. 각 단계 끝날 때 동작 확인하고 다음으로.

## Phase 1 — 데이터 기반

- [x] **1.1** 로또 데이터 수집 스크립트 (`scripts/fetch_lotto.py`)
  - 데이터 소스: `smok95.github.io/lotto/results/all.json` (1회차~최신)
  - 동행복권 직접 API는 비-한국 IP 차단으로 우회 (memory 참조)
  - 1222회차 백필 완료 → `data/lotto.csv`
- [~] **1.2** 연금복권 수집 — **v2로 이동**. 깃 데이터셋 없고 namu.wiki/lottorich 모두 JS 렌더, dhlottery는 IP 차단. 인터페이스가 게임 무관이라 데이터만 확보되면 즉시 합류 가능. v1은 로또 단독.
- [ ] **1.3** SQLAlchemy 모델 + Alembic 초기 마이그레이션
- [ ] **1.4** CSV → DB 적재 스크립트 (`scripts/backfill.py`)

## Phase 2 — 추천기 인터페이스 + 베이스라인

- [x] **2.1** `Recommender` 프로토콜 정의 (`app/services/recommender/base.py`) + `Draw` 데이터클래스 (`app/services/data.py`)
- [x] **2.2** `RandomRecommender` (베이스라인)
- [x] **2.3** 단위 테스트 (9개 통과 — 확률 합 = 1, 비복원 보장, 재현성, 분포 균등)

## Phase 3 — 통계 모델 3종 (ADR-002로 제거)

- [~] 3.1~3.3: 구현했으나 ADR-002에서 제거 — "ML 추천"이라는 사용자 메시지와 어긋나서. Frequency/CoOccurrence/Constraint는 git 이력에 보존.
- [x] **3.4** 분포 히트맵 — Phase 8 `/distribution` 페이지로 구현됨

## Phase 4 — 클래식 ML

- [x] **4.1** 피처 엔지니어링 (`app/services/features.py`)
- [x] **4.2** `XGBoostRecommender` — 번호별 이진 분류
- [x] **4.3** Feature importance 메서드 (시각화는 Phase 8)
- [~] **4.4** 하이퍼파라미터 튜닝 — v1 기본 설정으로 충분, 모델 간 차이가 데이터 본질적으로 작음

## Phase 5 — Bayesian

- [x] **5.1** `BayesianRecommender` — Dirichlet-Multinomial 직접 구현
- [x] **5.2** 신뢰구간 메서드 (`credible_interval`, Beta marginal)

## Phase 6 — 백테스팅 (프로젝트 핵심) ✅

- [x] **6.1** 워크-포워드 러너 (`app/backtest/runner.py`)
- [x] **6.2** 메트릭 (등수 분포, 적중률, hypergeometric 카이제곱)
- [x] **6.3** 모델 비교 리포트 (`scripts/backtest.py`)
- [ ] **6.4** 백테스트 결과 DB 저장 — Phase 9에서 (스케줄러 통합 시)

### 첫 백테스팅 결과 (2026-05-08)

전체 1222회차, warmup=200, refit_every=100, 5세트/회차 → 1022회차 평가 × 5 = **5110 추천**

| 모델 | 적중률 | p-value (균등 가설) |
|---|---|---|
| Random | 2.45% | 0.43 |
| Frequency | 1.86% | 0.17 |
| CoOccurrence | 2.76% | 0.22 |
| Bayesian | 2.39% | 0.42 |
| Constraint+Freq | 2.33% | 0.37 |
| XGBoost | 1.98% | 0.10 |

**1/2/3등은 모든 모델 0개**. 4/5등만 통계적으로 무작위와 거의 차이 없음. → **로또 = 진짜 랜덤** 데이터로 입증.

## Phase 7 — 다양성 (Ensemble은 ADR-002로 제거) ✅

- [~] 7.1 `EnsembleRecommender` — ADR-002에서 제거. ML 모델 2개를 묶을 때만 의미가 있는데, 둘 다 학습 결과를 보여주는 게 더 정직함.
- [x] **7.2** `diversify` — 자카드 거리 기반 그리디 MMR (`recommender/__init__.py`)
- [~] **7.3** `Checker` — 백테스팅 메트릭이 동일 역할.

## Phase 8 — 웹 ✅

- [x] **8.1** FastAPI 부트스트랩 (`app/main.py`) + lifespan으로 초기화/스케줄러 통합
- [x] **8.2** 라우트: `/`, `/leaderboard`, `/distribution`, `/healthz`, `POST /admin/refresh`
- [x] **8.3** Jinja2 템플릿 4종 + GitHub 다크 테마 CSS
- [~] **8.4** Plotly 차트 — v1은 CSS 히트맵, Plotly는 v2 후보

## Phase 9 — 자동화 ✅

- [x] **9.1** APScheduler 통합 (`app/jobs/weekly.py`) — `Asia/Seoul` cron
- [x] **9.2** 주간 작업: 토 23:30 KST → fetch_lotto.py 실행 → 모델 재학습 → 다음 회차 추천 생성
- [~] **9.3** 실패 알림 — 표준 logging.exception로 로그만. v1은 충분.

## Phase 10 — 배포 (설정 완료, 실제 배포는 GitHub push 후) ⏳

- [x] **10.1** `requirements.txt`, `railway.toml`, `Procfile`, `runtime.txt`
- [~] **10.2** Postgres — v1은 JSON 파일 영속화로 대체. v2에서 Postgres 도입.
- [ ] **10.3** GitHub 저장소 생성 + Railway 자동 배포 (사용자 액션)
- [ ] **10.4** 프로덕션 백필 — lifespan에서 자동 처리 (CSV 없으면 1회차부터 fetch)

## Phase 11 — 다듬기

- [ ] **11.1** 에러 처리 / 로깅 정리
- [ ] **11.2** README 업데이트 (스크린샷 포함)
- [ ] **11.3** 라이브 데모 URL 공개

## v2 후보

- [ ] **연금복권 720+ 합류** (데이터 소스 재조사 필요)
- [ ] Transformer 모델 추가
- [ ] 모바일 친화 UI
- [ ] 베이지안 온라인 업데이트
- [ ] 다국어 (영문 README)
