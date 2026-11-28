"""What the AI human can do on request: body movements and acted facial expressions.

The user asks in any words or language ("dance karo", "turn around", "smile for me"): in a
Realtime call the voice model calls its `perform` tool, in typed chat the language model names
it in its appraisal line. The names below are the whole vocabulary; anything else is ignored.
"""

from __future__ import annotations

# Names the model may use -> the avatar's body action (poses.ts).
ACTIONS: dict[str, str] = {
    "dance": "dance", "spin": "spin", "wave": "wave", "namaste": "namaste", "bow": "bow",
    "salute": "salute", "flex": "flex", "clap": "clap", "thumbs_up": "thumbs_up",
    "celebrate": "celebrate", "shrug": "shrug", "think": "think", "laugh": "laugh",
    "nod": "nod", "head_shake": "head_shake", "hug": "open_arms", "hand_on_heart": "comfort",
    "handshake": "handshake", "flying_kiss": "flying_kiss",
}

# Facial expressions he can act for a few seconds when asked ("make a sad face"). Acting, not
# his feelings: the emotion engine's state is untouched (his own mood stays his own). "angry"
# is a playful, exaggerated pout, never real anger.
EXPRESSIONS: dict[str, dict[str, float]] = {
    "smile": {"mouth_curve": 0.85, "eye_squint": 0.6, "cheek_glow": 0.4},
    "laugh": {"mouth_curve": 0.9, "laugh": 1.0, "eye_squint": 0.75, "cheek_glow": 0.5},
    "sad": {"brow_tilt": 0.95, "mouth_curve": -0.75, "eye_open": -0.12, "head_tilt": 6.0},
    "surprised": {"brow_raise": 0.95, "eye_open": 0.4, "mouth_open": 0.5, "mouth_curve": -0.15},
    "shy": {"mouth_curve": 0.45, "cheek_glow": 0.8, "eye_squint": 0.3, "head_tilt": 9.0},
    "proud": {"mouth_curve": 0.6, "brow_raise": 0.15, "eye_squint": 0.25, "head_tilt": -3.0},
    "thinking": {"brow_raise": -0.1, "mouth_curve": -0.05, "head_tilt": 7.0},
    "angry": {"brow_tilt": -0.75, "mouth_curve": -0.35, "eye_squint": 0.35},
    "love": {"mouth_curve": 0.7, "cheek_glow": 0.9, "eye_squint": 0.45, "head_tilt": 6.0},
}
EXPRESSION_S = 3.5  # how long an acted expression is held

# How a performance colours his own feelings (dancing is fun), and what the dashboard says.
IMPULSES: dict[str, dict[str, float]] = {
    "dance": {"happiness": 0.35, "excitement": 0.45},
    "spin": {"happiness": 0.2, "excitement": 0.3},
    "flex": {"happiness": 0.2, "excitement": 0.3},
    "celebrate": {"happiness": 0.3, "excitement": 0.4},
    "laugh": {"happiness": 0.35, "excitement": 0.2},
    "bow": {"calmness": 0.2, "empathy": 0.1},
    "namaste": {"happiness": 0.2, "calmness": 0.15, "empathy": 0.1},
    "hug": {"empathy": 0.3, "happiness": 0.2},
    "flying_kiss": {"happiness": 0.3, "empathy": 0.2},
}
REASONS: dict[str, str] = {
    "dance": "You asked me to dance, so here's my bhangra!",
    "spin": "You asked me to turn around.",
    "flex": "Showing off my muscles, as you asked!",
    "bow": "A respectful bow, as you asked.",
    "salute": "A salute, as you asked.",
}


def tool_definition() -> dict:
    """The Realtime voice's `perform` tool (OpenAI function calling)."""
    return {
        "type": "function",
        "name": "perform",
        "description": (
            "Move your body or make a face on the video call. Use it whenever the user asks you to "
            "do something physical (dance, move, wave or say hello with your hand, namaste, bow, "
            "salute, turn around, show your muscles, clap, thumbs up, a hug, a flying kiss...) or to make a face "
            "(smile, laugh, look sad, surprised, shy, proud, angry for fun...), in any language "
            "(\"naacho\", \"dance karo\", \"ghoom jao\", \"smile karo\"). You may also use it on your "
            "own when it fits (wave when you greet them, namaste when they greet you in Hindi). "
            "Always say something fitting while you do it."),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": sorted(ACTIONS),
                           "description": "A body movement (\"move\" or \"dance\" means dance)."},
                "expression": {"type": "string", "enum": sorted(EXPRESSIONS),
                               "description": "A facial expression to act for a few seconds."},
            },
            "additionalProperties": False,
        },
    }
