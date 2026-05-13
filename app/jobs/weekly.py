"""주간 자동 작업.

스케줄:
    토요일 23:30 KST — 새 회차 데이터 수집 → 미검증 추천 검증 → 다음주 추천 재생성

로또 추첨은 토요일 20:35 발표 → 30분 여유 두고 실행.
APScheduler를 FastAPI 안에서 lifespan과 함께 띄움.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from app.services.data import load_draws
from app.services.pipeline import DEFAULT_CSV, refresh_weekly_state
from app.services.tracking import verify_pending

ROOT = Path(__file__).resolve().parent.parent.parent
log = logging.getLogger("roto.jobs")


def fetch_latest_data() -> None:
    """fetch_lotto.py를 서브프로세스로 실행해 CSV 갱신."""
    script = ROOT / "scripts" / "fetch_lotto.py"
    log.info("로또 데이터 수집 시작")
    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0:
        log.info("로또 데이터 수집 완료: %s", result.stderr.strip().splitlines()[-1] if result.stderr else "")
    else:
        log.error("로또 데이터 수집 실패 (rc=%d): %s", result.returncode, result.stderr)


def verify_recent_picks() -> int:
    """CSV에 새로 들어온 회차로 미검증 추천을 검증. 갱신 건수 반환."""
    if not DEFAULT_CSV.exists():
        return 0
    draws = load_draws(DEFAULT_CSV)
    n = verify_pending(draws)
    if n:
        log.info("추천 검증 완료: %d건", n)
    return n


def weekly_job() -> None:
    """매주 실행: 데이터 수집 → 미검증 추천 점수 매김 → 다음주 추천 생성."""
    try:
        fetch_latest_data()
    except Exception:
        log.exception("데이터 수집 중 예외")

    try:
        verify_recent_picks()
    except Exception:
        log.exception("추천 검증 중 예외")

    try:
        state = refresh_weekly_state()
        log.info(
            "주간 추천 재생성 완료: %d회차, 모델 %s",
            state.target_round,
            list(state.recommendations.keys()),
        )
    except Exception:
        log.exception("주간 추천 재생성 실패")


def make_scheduler() -> AsyncIOScheduler:
    sched = AsyncIOScheduler(timezone="Asia/Seoul")
    sched.add_job(
        weekly_job,
        CronTrigger(day_of_week="sat", hour=23, minute=30),
        id="weekly",
        replace_existing=True,
        misfire_grace_time=3600,
    )
    return sched
