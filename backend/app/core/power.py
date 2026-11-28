"""Is this computer on battery saver? (Linux; elsewhere: unknown.)

Measured on the user's laptop (4-core i5, integrated GPU): on battery at 16-20 % with the
power-saver profile, the CPU ran at 0.4-1.4 GHz; face tracking fell from ~15 to 3-8 fps, the
emotion CNN took 95-124 ms instead of 47, and local speech-to-text took up to 9 s per
sentence. No dedicated GPU is needed, but plugging in (or a Balanced profile) is.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

_SUPPLY = Path("/sys/class/power_supply")
_PROFILE = Path("/sys/firmware/acpi/platform_profile")
_cache: tuple[float, dict] | None = None
CACHE_S = 30.0


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _profile() -> str | None:
    p = _read(_PROFILE)
    if p:
        return p
    exe = shutil.which("powerprofilesctl")
    if exe:
        try:
            out = subprocess.run([exe, "get"], capture_output=True, text=True, timeout=1.0)
            return out.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            return None
    return None


def power_state() -> dict:
    """{"on_battery": bool | None, "battery": percent | None, "saver": bool | None}."""
    global _cache
    now = time.monotonic()
    if _cache and now - _cache[0] < CACHE_S:
        return _cache[1]
    on_ac = None
    battery = None
    if _SUPPLY.is_dir():
        for dev in _SUPPLY.iterdir():
            kind = _read(dev / "type")
            if kind == "Mains" and (v := _read(dev / "online")) is not None:
                on_ac = on_ac or v == "1"
            elif kind == "Battery" and (c := _read(dev / "capacity")) and c.isdigit():
                battery = int(c)
    profile = _profile()
    state = {
        "on_battery": None if on_ac is None or battery is None else not on_ac,
        "battery": battery,
        "saver": None if profile is None else profile in ("power-saver", "low-power", "quiet"),
    }
    _cache = (now, state)
    return state


def describe(state: dict) -> str:
    """For the session log: "battery 16% saver", "plugged in"…"""
    if state.get("on_battery") is None:
        return "unknown"
    parts = [f"battery {state['battery']}%" if state["on_battery"] else "plugged in"]
    if state.get("saver"):
        parts.append("saver")
    return " ".join(parts)
