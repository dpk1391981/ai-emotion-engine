"""Everything the AI can currently say, so the voice can be synthesised ahead of time."""

from app.conversation.checkins import EXPRESSION_RULES, LOOK_AWAY, QUIET, VOICE_RULES
from app.emotion.engine import GESTURE_RESPONSES, GREETING


def all_phrases() -> list[str]:
    phrases = [GREETING]
    for resp in GESTURE_RESPONSES.values():
        phrases.extend(resp["say"] or [])
    for rule in [*EXPRESSION_RULES.values(), *VOICE_RULES.values(), LOOK_AWAY, QUIET]:
        phrases.extend(rule.phrases)
    return list(dict.fromkeys(phrases))
