import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture
def settings() -> Settings:
    return Settings(
        env="test",
        log_level="WARNING",
        ws_rate_limit_per_sec=1000,
        ws_rate_limit_burst=1000,
        state_file="",
        tts_provider="none",  # no subprocesses unless a test asks for a voice explicitly
        llm_provider="offline",
        stt_provider="none",
        memory_file="",
    )


@pytest.fixture
def client(settings: Settings) -> TestClient:
    with TestClient(create_app(settings)) as c:
        yield c


def face_frame(seq: int = 0, **overrides) -> dict:
    frame = {
        "type": "face.features",
        "seq": seq,
        "ts": 0,
        "present": True,
        "bbox": {"x": 0.35, "y": 0.25, "w": 0.3, "h": 0.4},
        "head_pose": {"yaw": 2.0, "pitch": -3.0, "roll": 1.0},
        "blendshapes": {"mouthSmileLeft": 0.6, "mouthSmileRight": 0.58},
        "inference_ms": 12.0,
        "fps": 30.0,
    }
    frame.update(overrides)
    return frame


def recv(ws, type_: str, limit: int = 100) -> dict:
    """Receives messages until one of `type_` arrives, skipping periodic ai.state pushes."""
    for _ in range(limit):
        msg = ws.receive_json()
        if msg["type"] == type_:
            return msg
    raise AssertionError(f"no {type_} message received")
