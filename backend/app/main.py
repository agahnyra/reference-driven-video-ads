from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.ai_routes import router as ai_router
from app.api.audio_routes import router as audio_router
from app.api.core_routes import router as core_router
from app.api.creative_review_routes import router as creative_review_router
from app.api.evaluation_routes import router as evaluation_router
from app.api.media_routes import router as media_router
from app.api.planning_routes import router as planning_router
from app.api.reference_routes import router as reference_router
from app.api.visual_routes import router as visual_router


@asynccontextmanager
async def lifespan(_: FastAPI):
    from app.bootstrap import ensure_admin

    try:
        ensure_admin()
    except Exception as e:  # DB may not be migrated yet in some test setups
        print(f"[bootstrap] skipped: {e}")
    yield


app = FastAPI(title="MIS492 Video Content Automation", version="0.1.0", lifespan=lifespan)
app.include_router(core_router)
app.include_router(ai_router)
app.include_router(media_router)
app.include_router(planning_router)
app.include_router(audio_router)
app.include_router(reference_router)
app.include_router(evaluation_router)
app.include_router(visual_router)
app.include_router(creative_review_router)
