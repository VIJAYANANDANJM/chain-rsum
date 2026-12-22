"""HTTP API (plan §3.2). All routes are under /api; the frontend proxies /api."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from ..presets import list_presets
from ..services import auth as auth_svc
from .deps import COOKIE, current_user, guard, services, stream

router = APIRouter(prefix="/api")


# ------------------------------------------------------------------ models
class Credentials(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class NewChat(BaseModel):
    mode: Literal["live", "lab"] = "live"
    profile_id: str | None = None


class Rename(BaseModel):
    title: str = Field(min_length=1, max_length=120)


class SendMessage(BaseModel):
    content: str = Field(min_length=1, max_length=20000)
    provider: str | None = None
    model: str | None = None
    engine: str | None = None          # Lab: rsum | chainrsum | chainrsum:V4 | compare
    compare: list[str] | None = None   # Lab compare engines (default rsum + chainrsum)
    replay: bool = False               # Lab "Cached replay": answer only from the response cache


class EndSession(BaseModel):
    replay: bool = False


class NewProfile(BaseModel):
    name: str = Field(default="Sandbox", max_length=60)


class EvalParams(BaseModel):
    dataset: Literal["probes", "locomo", "msc", "carecall"]
    engines: list[str] = Field(min_length=1, max_length=12)
    n: int = Field(default=5, ge=1, le=1000)
    max_items: int = Field(default=0, ge=0, le=10000)
    categories: list[str] | None = None
    style: Literal["paper", "chat"] = "paper"
    reviewed_only: bool = False
    provider: str | None = None
    model: str | None = None
    quota_wait_hours: float = Field(default=1.0, ge=0, le=24)


class PresetLoad(BaseModel):
    provider: str | None = None
    model: str | None = None
    replay: bool = False


class ImportLiveChats(BaseModel):
    chat_ids: list[int] | None = None
    profile_id: str | None = None
    name: str | None = Field(default=None, max_length=60)
    provider: str | None = None
    model: str | None = None


# -------------------------------------------------------------------- auth
def _login_response(request: Request, response: Response, user: dict) -> dict:
    s = request.app.state.settings
    token = auth_svc.create_token(request.app.state.db, user["id"], s.session_days)
    response.set_cookie(COOKIE, token, httponly=True, samesite="lax", secure=s.cookie_secure,
                        max_age=s.session_days * 86400, path="/")
    return user


@router.post("/auth/register")
def register(body: Credentials, request: Request, response: Response):
    if not request.app.state.settings.allow_registration:
        raise HTTPException(403, "Registration is disabled")
    try:
        user = auth_svc.register(request.app.state.db, body.username, body.password)
    except auth_svc.AuthError as e:
        raise HTTPException(400, str(e)) from None
    return _login_response(request, response, user)


@router.post("/auth/login")
def login(body: Credentials, request: Request, response: Response):
    try:
        user = auth_svc.authenticate(request.app.state.db, body.username, body.password)
    except auth_svc.AuthError as e:
        raise HTTPException(401, str(e)) from None
    return _login_response(request, response, user)


@router.post("/auth/logout")
def logout(request: Request, response: Response):
    auth_svc.revoke_token(request.app.state.db, request.cookies.get(COOKIE))
    response.delete_cookie(COOKIE, path="/")
    return {"ok": True}


@router.get("/auth/me")
def me(request: Request):
    """Current user, or null when logged out (a normal state, not an error)."""
    return auth_svc.user_for_token(request.app.state.db, request.cookies.get(COOKIE))


# ------------------------------------------------------------------ models
@router.get("/models")
def models(request: Request, user: dict = Depends(current_user)):
    return request.app.state.registry.catalogue()


# ------------------------------------------------------------------- chats
@router.get("/chats")
def list_chats(mode: Literal["live", "lab"] = "live", profile_id: str | None = None,
               q: str | None = None, user: dict = Depends(current_user), svc=Depends(services)):
    return svc.list_chats(user, mode, profile_id, q)


@router.post("/chats")
def create_chat(body: NewChat, user: dict = Depends(current_user), svc=Depends(services)):
    return guard(svc.create_chat, user, body.mode, body.profile_id)


@router.post("/chats/{chat_id}/open")
def open_chat(chat_id: int, user: dict = Depends(current_user), svc=Depends(services)):
    return guard(svc.open_chat, user, chat_id)


@router.patch("/chats/{chat_id}")
def rename_chat(chat_id: int, body: Rename, user: dict = Depends(current_user),
                svc=Depends(services)):
    return guard(svc.rename_chat, user, chat_id, body.title)


@router.delete("/chats/{chat_id}")
def delete_chat(chat_id: int, user: dict = Depends(current_user), svc=Depends(services)):
    guard(svc.delete_chat, user, chat_id)
    return {"ok": True}


@router.get("/chats/{chat_id}/messages")
def chat_messages(chat_id: int, user: dict = Depends(current_user), svc=Depends(services)):
    return guard(svc.messages, user, chat_id)


@router.post("/chats/{chat_id}/messages")
def send_message(chat_id: int, body: SendMessage, user: dict = Depends(current_user),
                 svc=Depends(services)):
    return stream(svc.send, user, chat_id, body.content, body.provider, body.model,
                  body.engine, body.compare, body.replay)


@router.post("/chats/{chat_id}/end")
def end_session(chat_id: int, body: EndSession | None = None, user: dict = Depends(current_user),
                svc=Depends(services)):
    """Lab: End session. Live: 'Save to memory now'. Streams the write trace."""
    return stream(svc.end_session, user, chat_id, (body or EndSession()).replay)


# ---------------------------------------------------------------- profiles
@router.get("/lab/profiles")
def lab_profiles(user: dict = Depends(current_user), svc=Depends(services)):
    return svc.lab_profiles(user)


@router.post("/lab/profiles")
def create_profile(body: NewProfile, user: dict = Depends(current_user), svc=Depends(services)):
    return svc.create_lab_profile(user, body.name)


@router.delete("/lab/profiles/{profile_id}")
def delete_profile(profile_id: str, user: dict = Depends(current_user), svc=Depends(services)):
    guard(svc.delete_lab_profile, user, profile_id)
    return {"ok": True}


@router.get("/lab/presets")
def presets(user: dict = Depends(current_user)):
    return list_presets()


@router.post("/lab/presets/{preset_id}/load")
def load_preset(preset_id: str, body: PresetLoad, user: dict = Depends(current_user),
                svc=Depends(services)):
    return stream(svc.load_preset, user, preset_id, body.provider, body.model, body.replay)


@router.post("/lab/import-live")
def import_live_chats(body: ImportLiveChats, user: dict = Depends(current_user),
                      svc=Depends(services)):
    return stream(svc.import_live_to_lab, user, body.chat_ids, body.profile_id,
                  body.name, body.provider, body.model)


# ------------------------------------------------------------------ memory
@router.get("/memory")
def memory(profile_id: str | None = None, user: dict = Depends(current_user),
           svc=Depends(services)):
    return guard(svc.memory, user, profile_id)


@router.delete("/memory")
def delete_memory(profile_id: str | None = None, user: dict = Depends(current_user),
                  svc=Depends(services)):
    guard(svc.delete_memory, user, profile_id)
    return {"ok": True}


@router.get("/write-logs")
def write_logs(profile_id: str | None = None, limit: int = 20, user: dict = Depends(current_user),
               svc=Depends(services)):
    """Recent memory writes with their full trace (Inspector 'Write trace')."""
    return guard(svc.write_logs, user, profile_id, limit)


@router.get("/stats")
def stats(profile_id: str | None = None, user: dict = Depends(current_user), svc=Depends(services)):
    """Per-engine efficiency for a profile (Inspector 'Stats')."""
    return guard(svc.stats, user, profile_id)


@router.get("/export")
def export(user: dict = Depends(current_user), svc=Depends(services)):
    return svc.export(user)


# -------------------------------------------------------------------- eval
def _ev(request: Request):
    return request.app.state.evals


def _eval_guard(fn, *a):
    from ..services.evals import EvalError
    try:
        return fn(*a)
    except EvalError as e:
        raise HTTPException(400, str(e)) from None
    except LookupError as e:
        raise HTTPException(404, str(e)) from None
    except ValueError as e:
        raise HTTPException(400, str(e)) from None


@router.get("/eval/options")
def eval_options(request: Request, user: dict = Depends(current_user)):
    return _ev(request).options()


@router.post("/eval/estimate")
def eval_estimate(body: EvalParams, request: Request, user: dict = Depends(current_user)):
    """Rough calls/tokens and days of free-tier quota. No API calls."""
    return _eval_guard(_ev(request).estimate, body.model_dump())


@router.get("/eval/runs")
def eval_runs(request: Request, user: dict = Depends(current_user)):
    return _ev(request).list()


@router.post("/eval/runs")
def eval_start(body: EvalParams, request: Request, user: dict = Depends(current_user)):
    return _eval_guard(_ev(request).start, body.model_dump())


@router.get("/eval/runs/{run_id}")
def eval_get(run_id: str, request: Request, user: dict = Depends(current_user)):
    return _eval_guard(_ev(request).get, run_id)


@router.post("/eval/runs/{run_id}/stop")
def eval_stop(run_id: str, request: Request, user: dict = Depends(current_user)):
    _eval_guard(_ev(request).stop, run_id)
    return {"ok": True}


@router.get("/eval/runs/{run_id}/predictions.csv")
def eval_csv(run_id: str, request: Request, user: dict = Depends(current_user)):
    from fastapi.responses import Response as Raw
    text = _eval_guard(_ev(request).csv, run_id)
    return Raw(text, media_type="text/csv",
               headers={"Content-Disposition": f'attachment; filename="{run_id}-predictions.csv"'})


@router.get("/eval/local-judge")
def local_judge_status(request: Request, user: dict = Depends(current_user)):
    return _ev(request).local_judge_status()


@router.post("/eval/local-judge/distill")
def distill_local_judge(request: Request, use_embed: bool = False, user: dict = Depends(current_user)):
    return _eval_guard(_ev(request).distill_local_judge, use_embed)


@router.get("/health")
def health():
    return {"ok": True}
