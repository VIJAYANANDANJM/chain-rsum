"""Shared API helpers: service access, current user, SSE encoding, error mapping."""
from __future__ import annotations

import json
from typing import Iterator

from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse

from ..services import auth as auth_svc
from ..services.chats import BadRequest, ChatService, NotFound

COOKIE = "chainrsum_session"


def services(request: Request) -> ChatService:
    return request.app.state.chats


def current_user(request: Request) -> dict:
    user = auth_svc.user_for_token(request.app.state.db, request.cookies.get(COOKIE))
    if user is None:
        raise HTTPException(status_code=401, detail="Not logged in")
    return user


def sse(events: Iterator[dict]) -> StreamingResponse:
    """Encode {"event", "data"} dicts as Server-Sent Events."""
    def gen():
        try:
            for ev in events:
                yield f"event: {ev['event']}\ndata: {json.dumps(ev['data'], default=str)}\n\n"
        except (NotFound, BadRequest) as e:
            yield f"event: error\ndata: {json.dumps({'message': str(e)})}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def guard(fn, *a, **kw):
    """Call a service method, mapping service errors to HTTP errors."""
    try:
        return fn(*a, **kw)
    except NotFound as e:
        raise HTTPException(status_code=404, detail=str(e)) from None
    except BadRequest as e:
        raise HTTPException(status_code=400, detail=str(e)) from None


def stream(fn, *a, **kw) -> StreamingResponse:
    """Start a streaming service call; errors raised before the first event become
    normal HTTP errors (so the client gets a clean 400/404)."""
    it = guard(fn, *a, **kw)
    try:
        first = guard(next, it)
    except StopIteration:
        return sse(iter(()))

    def chained():
        yield first
        yield from it

    return sse(chained())
