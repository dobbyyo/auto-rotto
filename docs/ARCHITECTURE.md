# Architecture

## 시스템 구성도

```
                       ┌────────────────┐
                       │   동행복권 API │
                       └────────┬───────┘
                                │ 주 1회 크롤
                                ▼
                       ┌────────────────────┐
                       │  Railway           │
                       │  ┌──────────────┐  │
       ┌─── HTTP ─────►│  │   FastAPI    │  │
       │               │  └──────┬───────┘  │
       │               │         │          │
       │               │  ┌──────▼───────┐  │
       │               │  │ APScheduler  │  │  ← weekly job
       │               │  └──────┬───────┘  │
       │               │         │          │
       │               │  ┌──────▼───────┐  │      ┌──────────┐
       │               │  │   Pipeline   │  ├─────►│ Postgres │
       │               │  │ fit/predict  │  │      └──────────┘
       │               │  │   /verify    │  │
       │               │  └──────────────┘  │
       │               └────────────────────┘
   ┌───▼───┐
   │ User  │
   └───────┘
```

## 컴포넌트

### 1. 크롤러 (`app/services/crawler.py`)

- 로또: `https://smok95.github.io/lotto/results/all.json` (전체 회차 한 번에) / `latest.json` (최신만)
  - 동행복권 공식 API는 비-한국 IP에서 차단되어 우회로 사용. Railway 한국 가용성 확인 후 직접 호출 검토 가능
- 연금복권: 데이터 소스 별도 조사 필요 (TODO)
- 회차 단위 idempotent — 이미 있으면 skip
- 실패 시 재시도 (3회 백오프)

### 2. 추천 파이프라인 (`app/services/recommender.py`)

모든 모델이 공통 인터페이스 구현:

```python
class Recommender(Protocol):
    name: str

    def fit(self, draws: list[Draw]) -> None: ...

    def predict_proba(self) -> np.ndarray:
        """shape (45,), sum=1"""
        ...

    def sample_set(self, k: int = 6, rng: np.random.Generator | None = None) -> list[int]:
        """비복원 가중 샘플링"""
        ...
```

이 인터페이스 통일의 효과:
- **Ensemble**: 각 모델 `predict_proba` 가중합
- **평가**: 모델별 동일 코드로 비교
- **확장**: 새 모델 추가 = 클래스 하나 더

### 3. 검증기 (`app/services/checker.py`)

- 추첨 후 새 회차 가져오면, 그 회차 시점에 추천한 5세트와 매칭
- 등수 계산 (로또: 6개 일치 = 1등, 5+보너스 = 2등 ...)
- `results` 테이블에 누적

### 4. 백테스팅 (`app/backtest/runner.py`)

**워크-포워드 시뮬레이션** — 프로젝트의 핵심:

```
for n in range(N_WARMUP, N_LATEST):
    train_draws = draws[:n]
    actual = draws[n]
    for model in models:
        model.fit(train_draws)
        recs = [model.sample_set() for _ in range(5)]
        record_match(model, n, recs, actual)
```

이렇게 하면 모든 회차에 대해 "그 시점에 추천했다면" 결과를 시뮬레이션 가능. 모델별 누적 성능 곡선이 나옴.

### 5. 스케줄러 (`app/jobs/weekly.py`)

APScheduler로 FastAPI startup 시점에 등록:

| 작업 | 주기 |
|---|---|
| 새 회차 크롤 + 검증 | 토요일 23:00 (로또 추첨 후) |
| 모든 모델 재학습 + 다음주 추천 5세트 생성 | 일요일 00:00 |
| (월~금) 변경 없음 |

### 6. 웹 (`app/routes/`, `app/templates/`)

페이지 구성:
- `/` — 이번주 추천 5세트 (모델별 1세트씩)
- `/leaderboard` — 모델별 누적 성능 표 + 차트
- `/history` — 과거 추천 vs 실제 비교
- `/distribution` — 각 모델의 번호별 확률 히트맵
- `/lotto`, `/pension` — 종목별 별도 페이지

## 데이터베이스 스키마

```sql
-- 게임 종류
CREATE TYPE game_type AS ENUM ('lotto', 'pension');

-- 실제 당첨 회차
CREATE TABLE draws (
    id BIGSERIAL PRIMARY KEY,
    game game_type NOT NULL,
    round INT NOT NULL,
    drawn_at DATE NOT NULL,
    numbers INT[] NOT NULL,           -- 로또: 6개. 연금: [조, 자릿수1..6]
    bonus INT,                         -- 로또 보너스
    UNIQUE (game, round)
);

-- 모델 추천 기록
CREATE TABLE recommendations (
    id BIGSERIAL PRIMARY KEY,
    game game_type NOT NULL,
    target_round INT NOT NULL,         -- 어느 회차를 위한 추천인지
    model_name TEXT NOT NULL,
    set_index SMALLINT NOT NULL,       -- 0..4 (5세트)
    numbers INT[] NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- 추천 vs 실제 매칭
CREATE TABLE results (
    id BIGSERIAL PRIMARY KEY,
    recommendation_id BIGINT REFERENCES recommendations(id),
    matched_count INT NOT NULL,
    rank INT,                          -- 1=1등, NULL=꽝
    bonus_matched BOOLEAN
);

-- 모델 버전 (재학습 추적)
CREATE TABLE model_versions (
    id BIGSERIAL PRIMARY KEY,
    model_name TEXT NOT NULL,
    trained_through_round INT NOT NULL,
    artifact_path TEXT,
    metrics JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
```

## 추천 다양성 보장

5세트가 너무 비슷하면 재미 없음. **세트 간 자카드 거리 최소값 제약**을 추천 단계에 적용.

```python
def diversify(candidates: list[set[int]], k=5, min_dist=0.5) -> list[set[int]]:
    # greedy MMR 스타일
```

## 모델 버전 관리

```
data/models/
├── v1_2026-05-08_xgboost.pkl
├── v1_2026-05-08_bayesian.json
└── manifest.json   # 어느 회차까지 학습했는지
```

매주 재학습마다 새 버전 저장. `model_versions` 테이블과 매핑.

## 비기능 요구사항

| 항목 | 목표 |
|---|---|
| 페이지 응답 | < 500ms (DB 조회 위주, 추론 캐싱) |
| 주간 재학습 | < 5분 (Railway 함수 제한 여유) |
| 메모리 | < 512MB (Railway 무료 티어) |
| 가용성 | 99% (사이드 프로젝트 수준) |
| 데이터 보관 | 영구 (Postgres 백업은 추후) |

## 보안 / 운영

- 환경변수: `DATABASE_URL`, `APP_ENV`
- 시크릿 없음 (공개 데이터, 인증 없음)
- 로그: stdout (Railway 자동 수집)
- 모니터링: Railway 기본 대시보드 (v1엔 추가 도구 미적용)

## v1 범위 / v2+ 보류

### v1
- 6개 모델 중 Random + Frequency + Co-occurrence + Constraint + XGBoost + Bayesian
- 백테스팅 + 리더보드
- 주간 자동 추천 + 검증
- 단일 페이지 웹 UI

### v2 이후
- Transformer 추가
- 추천 다양성 알고리즘 고도화
- 실시간 베이지안 온라인 업데이트
- 모바일 친화 UI / PWA
- 사용자 즐겨찾기 (계정 시스템 도입 시)
