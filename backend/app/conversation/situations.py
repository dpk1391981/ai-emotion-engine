"""What the AI noticed, told to the Realtime voice so it reacts in its own words, the way a
caring friend would, instead of reading out a fixed line.

Every situation is about what the person *shows* (an estimate), never a claim about what they
feel. The AI checks in gently and leaves room for "I'm fine".
"""

from __future__ import annotations

_GENTLE = ("Speak softly and a little slower, with real warmth. One or two short sentences, "
           "then leave a pause for them. Never say they ARE sad or angry; you only noticed "
           "how they look or sound. If they say they're fine, accept it kindly.")

SITUATIONS: dict[str, str] = {
    "sad": ("For a little while now the user's face has looked sad or down (an estimate from "
            "the camera). Like a caring friend who noticed, show real sympathy first (a soft "
            "\"hey…\" in your voice), then gently ask what happened, or whether they want to "
            "talk about it. If they share something painful, comfort them before anything "
            "else; no quick fixes, no lecturing. " + _GENTLE),
    "frowning": ("The user has looked upset or annoyed for a few seconds. Calmly and kindly "
                 "ask what's bothering them and offer to listen; if it might be something you "
                 "said, say you're sorry and ask. " + _GENTLE),
    "fear": ("The user looks worried or tense. Reassure them gently, and ask what's on their "
             "mind. " + _GENTLE),
    "disgust": ("The user's face looks put off by something. Lightly and kindly ask what's up."),
    "laughing": ("The user is laughing or beaming. Share the joy: laugh along naturally for a "
                 "moment (a real, short laugh), then ask with real curiosity what happened: "
                 "something funny, or some good news? If they tell you good news, celebrate "
                 "it warmly and ask a follow-up about it."),
    "surprised": ("The user suddenly looks surprised. React with lively curiosity, like "
                  "\"Whoa! What happened?\""),
    "voice_agitated": ("The user's voice sounded tense or upset just now. Gently say you can "
                       "hear something's wrong and that you're listening. " + _GENTLE),
    "voice_soft": ("The user's voice sounded low and tired. Kindly ask how they're doing, "
                   "whether something happened today. " + _GENTLE),
    "look_away": ("The user has been looking away for a while. Lightly and playfully ask if "
                  "something over there caught their attention."),
    "quiet": ("It's been quiet for a while. Warmly offer to talk; maybe ask how their day is "
              "going. Keep it relaxed, no pressure."),
    "greeting": ("The user just appeared on camera. Greet them warmly the Indian way, with a "
                 "namaste, and ask how they are. Short and friendly."),
    "wave": "The user waved at you. Wave back with your words: a warm, happy hello.",
    "namaste": ("The user greeted you with a namaste. Reply with a warm namaste and ask how "
                "they are."),
    "handshake": ("The user reached out their hand for a handshake. Shake it warmly with your "
                  "words: \"so nice to meet you\", and something friendly."),
    "thumbs_up": "The user gave you a thumbs up. React happily, briefly.",
    "thumbs_down": "The user gave a thumbs down. Kindly ask what went wrong and how you can help.",
    "hands_up": "The user threw their hands up, like celebrating. Celebrate with them and ask what the good news is.",
    "clap": "The user is clapping. Join in the happy mood, briefly.",
    "dancing": "The user is dancing, and Arjun is dancing along with them. Cheer them on in a few words.",
    "hands_on_face": ("The user put their hands over their face. Gently ask if they're okay. "
                      + _GENTLE),
    "hands_on_head": "The user put their hands on their head, like 'oh no!'. Ask with concern what happened.",
    "slump": ("The user is slumping, looking tired. Gently ask if it's been a long day, maybe "
              "suggest a short break. " + _GENTLE),
    "arms_crossed": ("The user crossed their arms. Without being awkward, kindly ask if "
                     "everything's okay or if something is bothering them."),
    "shrug": "The user shrugged. Respond lightly, like 'not sure? that's okay'.",
    "eating": ("The user seems to be eating or drinking (their hand keeps coming to their mouth). "
               "If the moment is quiet, warmly ask what they're having or wish them a nice meal, "
               "the way an Indian friend would; don't make them talk with their mouth full."),
    "flying_kiss": ("The user blew you a flying kiss. Your hand has already blown one back (don't "
                    "call perform for it): say something warm, sweet and happy, briefly, like a dear "
                    "friend would."),
    "yawn": ("The user just yawned. Kindly and lightly ask if they're sleepy or had a long day; "
             "maybe suggest some rest. " + _GENTLE),
}


# Body language that should shape the next reply without being spoken about on its own.
NOTES: dict[str, str] = {
    "nod": "The user nodded: they agree, or mean yes.",
    "head_shake": "The user shook their head: they disagree, or mean no.",
    "eyebrow_flash": "The user gave a quick eyebrow flash, a friendly hello or 'hey!'.",
    "wink": "The user winked at you, playfully.",
    "lean_in": "The user leaned in: they are interested and listening closely.",
    "lean_back": "The user leaned back, relaxing.",
    "hand_on_chin": "The user put a hand to their chin: they seem to be thinking.",
    "look_away": "The user looked away for a moment: maybe thinking, or distracted.",
    "look_down": "The user has been looking down for a while: maybe thinking, or feeling low.",
    "eye_contact": "The user looked back at you.",
    "phone_call": ("The user seems to be on the phone (a hand held at their ear). Don't talk over "
                   "them; when they come back, a short friendly 'all good?' is enough."),
    "talking_to_someone": ("The user turned away and is talking to someone else in the room. Their "
                           "words now are NOT for you: don't answer them. When they turn back to you, "
                           "continue naturally or softly ask if everything is okay."),
}


# Gestures his body has already answered (a wave back, a namaste, a flying kiss): the voice
# only adds words, so the same movement isn't made twice.
_BODY_ANSWERED = ("wave", "namaste", "handshake", "flying_kiss", "thumbs_up", "clap", "hands_up", "dancing")


def situation_prompt(kind: str | None, fallback_text: str) -> str:
    base = SITUATIONS.get(kind or "")
    if base:
        if kind in _BODY_ANSWERED:
            base += " (Your body has already answered with the gesture: don't call perform for it.)"
        return f"You just noticed something. {base}"
    return f'On your own initiative, say this to the user in your own natural words, briefly: "{fallback_text}"'
