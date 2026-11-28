from fastapi import APIRouter, Request

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health")
async def health(request: Request) -> dict[str, object]:
    settings = request.app.state.settings
    llm = request.app.state.llm
    stt = request.app.state.stt
    return {
        "status": "ok",
        "version": settings.version,
        "active_sessions": request.app.state.sessions.active,
        "conversation": {
            "llm": llm.name,
            "llm_model": llm.model,
            "stt": stt.name,
            "stt_model": stt.model,
            "stt_ready": stt.ready,
            "llm_reachable": getattr(llm, "reachable", True),
        },
        "face_emotion": {
            "cnn": request.app.state.cnn.name,
            "available": request.app.state.cnn.available,
        },
    }
