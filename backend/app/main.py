"""FastAPI application.

    cd backend
    ../.venv/Scripts/python -m uvicorn app.main:app --reload --port 8000

`create_app()` takes optional overrides so tests can inject fake models/embeddings.
"""
from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI

from .api.routes import router
from .config import Settings, get_settings
from .db import Database, get_db
from .services.chats import ChatService
from .services.evals import EvalService
from .services.models import ModelRegistry

log = logging.getLogger("chainrsum")


def _idle_sweeper(svc: ChatService, stop: threading.Event, every_s: float = 60.0) -> None:
    """Live: write chats to memory after `live_idle_minutes` of inactivity."""
    while not stop.wait(every_s):
        try:
            svc.sweep_idle()
        except Exception:  # noqa: BLE001 - keep sweeping
            log.exception("idle sweep failed")


def create_app(settings: Settings | None = None, db: Database | None = None,
               registry: ModelRegistry | None = None, embedder_factory=None,
               inline_writes: bool = False, sweep: bool = True) -> FastAPI:
    settings = settings or get_settings()
    db = db or get_db()
    registry = registry or ModelRegistry(settings, db)
    if embedder_factory is None:
        from .llm.factory import make_embedder

        def embedder_factory():
            return make_embedder(settings=settings, db=db)

    chats = ChatService(settings, db, registry, embedder_factory, inline_writes=inline_writes)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        stop = threading.Event()
        if sweep:
            threading.Thread(target=_idle_sweeper, args=(chats, stop), daemon=True).start()
        yield
        stop.set()

    app = FastAPI(title="ChainRsum", version="0.4.0", lifespan=lifespan)
    app.state.settings, app.state.db, app.state.registry, app.state.chats = settings, db, registry, chats
    app.state.evals = EvalService(settings, registry, lambda: chats.embedder)
    app.include_router(router)
    return app


def __getattr__(name: str):
    # `uvicorn app.main:app` builds the real app lazily, so importing this module
    # in tests does not touch the default database or provider keys.
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
