import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.api.router import api_router
from app.scheduler.jobs import start_scheduler
from app.agents.checkpointing import (checkpointer_kind,
                                      close_checkpointer,
                                      init_checkpointer)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize the background APScheduler loop concurrently on HTTP startup
    start_scheduler()
    # The graph's checkpointer owns a psycopg pool, so it is opened here and
    # closed on the way out. It must be ready before the first request: the
    # compiled graph caches whichever checkpointer it was built with.
    await init_checkpointer()
    logger.info("Graph checkpointing: %s", checkpointer_kind())
    try:
        yield
    finally:
        await close_checkpointer()

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Production-grade Action-based AI Healthcare Assistant Backend",
    lifespan=lifespan
)

# Rate limiting. The handler is registered for slowapi's own exception so a
# tripped limit returns 429 with a Retry-After instead of a 500.
from slowapi.errors import RateLimitExceeded
from app.core.rate_limit import limiter, rate_limit_handler

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, rate_limit_handler)


def _checked_origins() -> list[str]:
    """ALLOWED_ORIGINS, refusing the combination that silently breaks login.

    `allow_credentials=True` with `allow_origins=["*"]` is not a permissive
    setting, it is a broken one: the CORS spec forbids returning
    `Access-Control-Allow-Origin: *` on a credentialed request, so Starlette
    omits the header and *every* logged-in cross-origin call fails. The
    symptom is an opaque browser error with a healthy-looking server, which
    is a bad afternoon to hand someone. Fail at startup and say why.
    """
    origins = [o.strip() for o in settings.ALLOWED_ORIGINS if o and o.strip()]

    if "*" in origins:
        raise RuntimeError(
            "ALLOWED_ORIGINS contains '*', which cannot be combined with "
            "credentialed requests - the browser rejects the response and "
            "every authenticated call fails. List the frontend origins "
            "explicitly, e.g. https://careai.vercel.app"
        )
    if not origins:
        raise RuntimeError(
            "ALLOWED_ORIGINS is empty, so no browser origin can call this "
            "API. Set it to the frontend's origin."
        )
    if settings.ENVIRONMENT == "production":
        insecure = [o for o in origins if o.startswith("http://")]
        if insecure:
            # Not fatal: a plain-HTTP origin is legitimate in a private
            # network. But with a Secure cookie it cannot work, so it is
            # worth a line in the logs rather than silence.
            logger.warning(
                "ALLOWED_ORIGINS has plain-HTTP origin(s) in production: %s. "
                "The auth cookie is Secure, so these cannot authenticate.",
                insecure)
    return origins


# CORS setup for frontend integrations
app.add_middleware(
    CORSMiddleware,
    allow_origins=_checked_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Accept", "Authorization"],
)

app.include_router(api_router, prefix=settings.API_V1_STR)

# ── Real-time WebSocket routes (no /api/v1 prefix — direct WS path) ──
from app.realtime.websocket import router as ws_router
app.include_router(ws_router)

@app.get("/")
async def root():
    return {"message": "Welcome to CareAI Action-Agent API"}

@app.get("/health")
async def health_check():
    return {"status": "healthy"}
