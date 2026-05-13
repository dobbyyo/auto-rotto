# roto

로또 / 연금복권 통계 기반 추천 + 백테스팅 + 결과 추적 사이드 프로젝트.

> **Disclaimer**: 로또 추첨은 i.i.d. 랜덤이라 어떤 모델도 균등 무작위보다 통계적으로 우월할 수 없습니다. 이 프로젝트는 그 사실을 데이터로 증명하면서 다양한 모델을 비교하는 학습 / 재미 목적입니다.

## 무엇을 하는가

- 로또 6/45 1회차부터 최신까지 당첨번호 수집 (smok95.github.io 사용)
- 6개의 모델로 매주 5세트씩 번호 추천
- 추첨 후 자동으로 결과를 가져와 모델별 성능 누적
- 웹에서 추천 / 결과 / 모델 리더보드 조회

> **v1 범위**: 로또 6/45 단독. 연금복권 720+는 데이터 소스 확보 후 v2에 합류 예정.

## 모델 라인업 (v1)

추천 페이지에는 **진짜 ML 모델 두 개만** 노출.

| 모델 | 분류 | 역할 |
|---|---|---|
| **XGBoost** | ML (그래디언트 부스팅) | 14개 피처로 번호별 등장 확률 예측 |
| **Bayesian** | 확률적 학습 (Dirichlet) | 사후분포 샘플링, 불확실성 정량화 |
| Random | (백테스팅 베이스라인 전용) | 균등 무작위 — "ML이 무작위보다 나은가" 비교 기준 |

자세한 선택 근거 + 빠진 모델들(Frequency, CoOccurrence, Constraint, Ensemble) 이력은 [docs/ADR-001-model-selection.md](docs/ADR-001-model-selection.md).

## 기술 스택

- Python 3.11
- FastAPI + Jinja2
- SQLAlchemy 2.0 + Alembic + Postgres
- scikit-learn, xgboost, numpy, scipy
- APScheduler (인-프로세스 주간 작업)
- Plotly (시각화)
- Railway 배포 (GitHub Auto Deploy)

전체 구성은 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## 프로젝트 구조

```
roto/
├── app/
│   ├── main.py              # FastAPI 엔트리
│   ├── routes/              # HTTP 라우트
│   ├── services/            # 크롤러, 추천기, 검증기
│   ├── models/              # SQLAlchemy 모델
│   ├── jobs/                # 주간 스케줄 작업
│   ├── backtest/            # 워크-포워드 백테스팅
│   └── templates/           # Jinja2
├── scripts/                 # 일회성 스크립트 (백필 등)
├── docs/                    # ADR, 아키텍처, 로드맵
├── tests/
└── data/                    # 로컬 캐시 (gitignored)
```

## 진행 상황

[docs/ROADMAP.md](docs/ROADMAP.md) 참고.

## 로컬 실행

```bash
# 1) 의존성 (Python 3.13)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2) 로또 데이터 백필 (smok95.github.io에서 1회차~최신 한 번에)
python scripts/fetch_lotto.py

# 3) 백테스팅 1회 + 리더보드 캐시 생성
python scripts/backtest.py --warmup 200 --refit-every 100 --save-cache

# 4) 서버 실행
uvicorn app.main:app --reload
# → http://127.0.0.1:8000
```

페이지:
- `/` — 다음 회차 추천 (모델별 5세트, 다양성 적용된 ensemble 포함)
- `/leaderboard` — 백테스팅 성능 표 (등수 분포 + χ² p-value)
- `/distribution` — 모델별 1~45 확률 히트맵
- `/healthz` — 헬스체크 (Railway용)
- `POST /admin/refresh` — 추천 수동 재생성

## 테스트

```bash
python -m pytest tests/ -v   # 48개 테스트
```

## Railway 배포

```bash
# GitHub 저장소 생성 후
railway login
railway link        # 또는 railway init
railway up
```

`railway.toml`에 빌드/스타트/헬스체크 설정. `lifespan`이 첫 부팅 시 CSV 자동 백필.
