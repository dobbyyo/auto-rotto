"""FastAPI 엔트리포인트.

라우트:
    GET  /              - 메인 페이지: 추천 5세트 + 1~45 인터랙티브 히트맵
    GET  /leaderboard   - 백테스팅 결과 + 차트
    GET  /api/stats     - 번호별 통계 JSON (메인 페이지 클라이언트가 사용)
    POST /admin/refresh - 추천 재생성 (수동 트리거)
    GET  /healthz       - 헬스체크
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.jobs.weekly import make_scheduler
from app.services.pipeline import refresh_weekly_state
from app.services.state import load_backtest_cache, load_state

ROOT = Path(__file__).resolve().parent
TEMPLATES = Jinja2Templates(directory=str(ROOT / "templates"))
STATIC_DIR = ROOT / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """앱 시작 시:
    1. 데이터 CSV 없으면 1회차부터 백필 (Railway는 디스크 ephemeral)
    2. 상태 없으면 추천 1회 생성
    3. 주간 스케줄러 기동
    """
    from app.jobs.weekly import fetch_latest_data
    from app.services.pipeline import DEFAULT_CSV

    if not DEFAULT_CSV.exists():
        print("data/lotto.csv 없음 → 백필 중...")
        try:
            fetch_latest_data()
        except Exception as e:
            print(f"백필 실패: {e}")

    # 부팅마다 미검증 추천 점수 매김 (CSV에 새 회차 있을 수 있음)
    try:
        from app.jobs.weekly import verify_recent_picks
        verify_recent_picks()
    except Exception as e:
        print(f"부팅 시 검증 실패: {e}")

    if load_state() is None:
        try:
            refresh_weekly_state()
        except Exception as e:
            print(f"초기 상태 생성 실패: {e}")

    scheduler = make_scheduler()
    scheduler.start()
    try:
        yield
    finally:
        scheduler.shutdown(wait=False)


app = FastAPI(title="roto", lifespan=lifespan)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _load_stats_payload() -> dict:
    """번호별 통계 페이로드 — index, /api/stats 공통."""
    from app.services.data import load_draws
    from app.services.pipeline import DEFAULT_CSV
    from app.services.stats import compute_all_stats, stats_to_dict

    if not DEFAULT_CSV.exists():
        return {"error": "no_data"}
    draws = load_draws(DEFAULT_CSV)
    stats = compute_all_stats(draws)
    return {
        "n_draws": len(draws),
        "first_round": draws[0].round if draws else None,
        "last_round": draws[-1].round if draws else None,
        "balls": stats_to_dict(stats),
    }


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    state = load_state()
    if state is None:
        return TEMPLATES.TemplateResponse(
            request, "empty.html", {"message": "추천이 아직 없습니다. /admin/refresh 호출 후 새로고침."}
        )
    payload = _load_stats_payload()
    return TEMPLATES.TemplateResponse(
        request,
        "index.html",
        {"state": state.to_dict(), "stats": payload},
    )


@app.get("/api/stats")
def api_stats():
    return JSONResponse(_load_stats_payload())


@app.get("/history", response_class=HTMLResponse)
def history(request: Request):
    from app.services.tracking import compute_stats, load_history

    h = load_history()
    stats = compute_stats(h)
    # 최신 회차부터 정렬
    picks_sorted = sorted(h.picks, key=lambda p: (-p.target_round, p.set_index))
    return TEMPLATES.TemplateResponse(
        request,
        "history.html",
        {
            "stats": stats,
            "picks": [p.to_dict() for p in picks_sorted],
        },
    )


@app.get("/leaderboard", response_class=HTMLResponse)
def leaderboard(request: Request):
    cache = load_backtest_cache()
    if cache is None:
        return TEMPLATES.TemplateResponse(
            request,
            "empty.html",
            {"message": "백테스팅 결과 없음. `python scripts/backtest.py --save-cache` 실행 필요."},
        )
    return TEMPLATES.TemplateResponse(request, "leaderboard.html", {"cache": cache})


@app.post("/admin/refresh")
def admin_refresh():
    """추천 재생성 (수동 트리거)."""
    state = refresh_weekly_state()
    return JSONResponse(
        {
            "ok": True,
            "target_round": state.target_round,
            "generated_at": state.generated_at,
            "models": list(state.recommendations.keys()),
        }
    )


@app.get("/healthz")
def healthz():
    return {"status": "ok"}
