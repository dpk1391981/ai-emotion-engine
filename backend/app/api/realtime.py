"""Short-lived keys for the browser's Realtime (speech-to-speech) connection."""

from fastapi import APIRouter, HTTPException, Request

from app.conversation.realtime import RealtimeUnavailable
from app.emotion.bond import FRIEND, make_bond

router = APIRouter(prefix="/api", tags=["realtime"])


@router.post("/realtime/session")
async def realtime_session(request: Request) -> dict:
    # Only the dashboard may ask (browsers always send Origin; the CORS list is the same
    # allow-list the WebSocket uses). Tools without an Origin (curl on this computer) are fine.
    origin = request.headers.get("origin")
    if origin is not None and origin not in request.app.state.settings.allowed_origins:
        raise HTTPException(status_code=403, detail="origin not allowed")
    mic = None
    bond = FRIEND
    try:  # {"mic": "near_field" | "far_field", "bond": {role, ai_name, user_name, user_age, user_gender}}
        body = await request.json()
        if isinstance(body, dict):
            mic = body.get("mic")
            b = body.get("bond")
            if isinstance(b, dict):
                age = b.get("user_age")
                bond = make_bond(str(b.get("role", "")), str(b.get("ai_name", "") or ""),
                                 str(b.get("user_name", "") or ""),
                                 age if isinstance(age, int) else None,
                                 str(b.get("user_gender", "") or ""))
    except Exception:  # noqa: BLE001 - no body: the default
        mic = None
    try:
        return await request.app.state.realtime.mint(mic, bond)
    except RealtimeUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
