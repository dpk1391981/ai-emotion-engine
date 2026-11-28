"""Serves synthesised voice clips. Clips are immutable and addressed by content hash."""

import re

from fastapi import APIRouter, HTTPException, Request, Response

router = APIRouter(prefix="/api", tags=["voice"])

_CLIP_ID = re.compile(r"[0-9a-f]{16}")


@router.get("/tts/{clip_id}.wav")
async def get_clip(clip_id: str, request: Request) -> Response:
    if not _CLIP_ID.fullmatch(clip_id):
        raise HTTPException(status_code=404)
    clip = request.app.state.tts.get(clip_id)
    if clip is None:
        raise HTTPException(status_code=404)
    return Response(
        clip.wav,
        media_type="audio/wav",
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )
