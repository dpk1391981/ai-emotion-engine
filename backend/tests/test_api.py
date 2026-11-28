import time

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.config import Settings
from app.main import create_app

from .conftest import face_frame, recv


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_hello_ping_and_face_roundtrip(client):
    with client.websocket_connect("/ws/session") as ws:
        ws.send_json({"type": "hello", "client": "pytest"})
        welcome = recv(ws, "welcome")
        assert welcome["type"] == "welcome" and welcome["session_id"]

        ws.send_json({"type": "ping", "t": 123.0})
        pong = recv(ws, "pong")
        assert pong["type"] == "pong" and pong["t"] == 123.0

        ws.send_json(face_frame(seq=1, ts=time.time() * 1000))
        status = recv(ws, "perception.vision")
        assert status["type"] == "perception.vision"
        assert status["seq"] == 1
        assert status["face_present"] is True
        assert status["quality"] > 0.9
        assert "transit_ms" in status
        assert set(status["expression"]["scores"]) >= {"smiling", "sad", "frowning"}


def test_ai_state_is_pushed_and_calibrate_acknowledged(client):
    with client.websocket_connect("/ws/session") as ws:
        state = recv(ws, "ai.state")
        assert set(state["emotions"]) == {
            "happiness", "sadness", "curiosity", "surprise", "excitement", "calmness", "empathy"
        }
        assert {"mouth_curve", "eye_open", "brow_tilt", "color"} <= set(state["face"])
        ws.send_json({"type": "calibrate"})
        assert recv(ws, "timeline.event")["label"] == "calibrated"


def test_invalid_message_returns_error_and_keeps_session(client):
    with client.websocket_connect("/ws/session") as ws:
        ws.send_text("{not json")
        assert recv(ws, "error")["code"] == "invalid_message"
        ws.send_json(face_frame(blendshapes={"x": 3.0}))  # out of range
        assert recv(ws, "error")["code"] == "invalid_message"
        ws.send_json({"type": "ping", "t": 1})
        assert recv(ws, "pong")["type"] == "pong"


def test_stale_frames_are_ignored(client):
    with client.websocket_connect("/ws/session") as ws:
        ws.send_json(face_frame(seq=5))
        assert recv(ws, "perception.vision")["seq"] == 5
        ws.send_json(face_frame(seq=4))  # stale: no reply
        ws.send_json({"type": "ping", "t": 9})
        assert recv(ws, "pong")["type"] == "pong"


def test_oversized_message_rejected(client, settings):
    with client.websocket_connect("/ws/session") as ws:
        ws.send_text("x" * (settings.ws_max_message_bytes + 1))
        assert recv(ws, "error")["code"] == "too_large"


def test_rate_limit():
    settings = Settings(
        env="test", log_level="WARNING", ws_rate_limit_per_sec=1, ws_rate_limit_burst=2,
        state_file="",
        tts_provider="none",
    )
    with TestClient(create_app(settings)) as c, c.websocket_connect("/ws/session") as ws:
        for i in range(3):
            ws.send_json({"type": "ping", "t": i})
        assert recv(ws, "pong")["type"] == "pong"
        assert recv(ws, "pong")["type"] == "pong"
        assert recv(ws, "error")["code"] == "rate_limited"


def test_foreign_origin_rejected(client):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            "/ws/session", headers={"origin": "https://evil.example"}
        ) as ws:
            ws.receive_json()


def test_allowed_origin_accepted(client):
    with client.websocket_connect(
        "/ws/session", headers={"origin": "http://localhost:3000"}
    ) as ws:
        ws.send_json({"type": "ping", "t": 1})
        assert recv(ws, "pong")["type"] == "pong"
