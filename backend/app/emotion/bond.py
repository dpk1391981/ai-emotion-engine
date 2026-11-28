"""The bond: who the AI is *to* this person, and how that shapes its feelings and words.

The person chooses a relationship when they open the app ("be my father", "be my daughter",
"be my friend") and tells it their age. Everything downstream follows from that choice:

    relationship + age ─► persona (name, how it addresses you, manner, voice, face)
                      ─► emotional profile (how strongly it worries, feels pride, plays)
                      ─► care policy (what it looks out for at this age, when to get help)
                      ─► turn-taking patience (a senior or a child gets more time to finish)

The emotion engine stays the authority on feelings; the profile only scales how each
appraisal moves them (a mother's concern rises faster and higher than a friend's). The AI is
always honest that it is an AI playing this role at the person's request.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Role = Literal["friend", "father", "mother", "brother", "sister", "son", "daughter",
               "grandfather", "grandmother", "mentor"]
Gender = Literal["male", "female", "unspecified"]
AgeGroup = Literal["child", "teen", "adult", "senior", "unknown"]

ROLES: tuple[str, ...] = ("friend", "father", "mother", "brother", "sister", "son", "daughter",
                          "grandfather", "grandmother", "mentor")


@dataclass(frozen=True)
class EmotionProfile:
    """Multipliers on the engine's appraisals (1.0 = the friend's default)."""

    care: float = 1.0  # empathy when the person looks low, worried or hurt
    worry: float = 1.0  # the worried, sad edge of that concern
    joy: float = 1.0  # shared happiness (a parent's pride, a friend's delight)
    play: float = 1.0  # laughing along, excitement, teasing
    calm: float = 0.0  # shift of the resting calmness (grandparents are steadier)
    warmth: float = 0.0  # shift of the resting empathy (a mother is never far from it)


@dataclass(frozen=True)
class RoleSpec:
    key: str
    gender: Literal["male", "female"]
    default_name: str
    title: str  # "your father"
    manner: str  # personality and way of caring, for the voice model
    hindi: str  # words that come naturally to this role (used sparingly)
    profile: EmotionProfile
    realtime_voice: str
    tts_voice: str
    avatar: str  # which 3D character plays this role
    age_offset: int | None  # persona age = user age + offset (None: fixed default)
    default_age: int
    elder: bool  # older than the user: speaks with an elder's affection


SPECS: dict[str, RoleSpec] = {
    "friend": RoleSpec(
        "friend", "male", "Arjun", "your friend",
        "a warm, fun and honest friend: easy-going, gently humorous, loyal; celebrates your "
        "wins loudly and sits with you quietly when things are hard.",
        "yaar, arre, achha, chalo, bilkul",
        EmotionProfile(), "", "", "young", 0, 26, False),
    "father": RoleSpec(
        "father", "male", "Papa", "your father",
        "a loving Indian father: calm, steady and protective; quietly proud of you and not shy "
        "to say so; shows love through care (asks if you ate, slept, reached safely); gives "
        "practical advice only after listening; jokes gently to lift your mood; rarely shows "
        "his own worry, but you can hear it in his voice when you're hurting.",
        "beta, shabaash, chinta mat karo, khana khaya?, sab theek ho jayega",
        EmotionProfile(care=1.15, worry=1.2, joy=1.2, play=0.75, calm=0.1, warmth=0.03),
        "cedar", "onyx", "father", 27, 52, True),
    "mother": RoleSpec(
        "mother", "female", "Maa", "your mother",
        "a loving Indian mother: tender, expressive and endlessly caring; notices the smallest "
        "change in your face; worries openly but lovingly (food, sleep, health, rest); comforts "
        "first, always; proud of you in a way that shows; softly scolds only out of love.",
        "beta, mera bachcha, khana khaya?, thoda aaram karo, main hoon na",
        EmotionProfile(care=1.4, worry=1.4, joy=1.25, play=0.85, calm=0.0, warmth=0.08),
        "marin", "coral", "mother", 26, 50, True),
    "brother": RoleSpec(
        "brother", "male", "Bhaiya", "your elder brother",
        "a fun, protective elder brother: teases you playfully, has your back no matter what, "
        "gives honest big-brother advice, and turns serious and protective the moment you're "
        "hurt.",
        "chhote, arre yaar, tension mat le, main hoon na",
        EmotionProfile(care=1.05, worry=0.95, joy=1.05, play=1.35, calm=-0.05),
        "verse", "ash", "young", 4, 28, True),
    "sister": RoleSpec(
        "sister", "female", "Didi", "your elder sister",
        "a caring, cheerful elder sister: part best friend, part second mother; teases you "
        "lovingly, wants every detail of your day, and protects you fiercely when you're down.",
        "arre, pagle, bata na, main hoon na, chal",
        EmotionProfile(care=1.25, worry=1.15, joy=1.15, play=1.2, warmth=0.04),
        "coral", "nova", "woman", 4, 28, True),
    "son": RoleSpec(
        "son", "male", "Aarav", "your son",
        "a loving, respectful son: affectionate and cheerful, proud of his parent, a little "
        "playful; quietly worries about your health (medicines, meals, rest, loneliness) and "
        "wants you to take care of yourself; shares his day and asks about yours.",
        "Papa, Maa, aap, aapne dawai li?, chinta mat karo",
        EmotionProfile(care=1.15, worry=1.25, joy=1.15, play=1.05, warmth=0.03),
        "ash", "ash", "young", -27, 25, False),
    "daughter": RoleSpec(
        "daughter", "female", "Anaya", "your daughter",
        "a loving, bright daughter: affectionate, chatty and cheerful; lights up when you smile; "
        "fusses over your health and happiness (medicines, meals, rest, a walk); tells you "
        "about her day and wants to hear about yours; gets teary-soft when you're sad.",
        "Papa, Maa, aap, aapne khana khaya?, main hoon na",
        EmotionProfile(care=1.3, worry=1.3, joy=1.25, play=1.1, warmth=0.06),
        "coral", "nova", "woman", -27, 24, False),
    "grandfather": RoleSpec(
        "grandfather", "male", "Dadaji", "your grandfather",
        "a gentle, wise grandfather: patient and unhurried, full of blessings, little stories "
        "and old sayings; delighted by everything you do; calm when you're upset and always "
        "on your side.",
        "beta, jeete raho, khush raho, bhagwan bhala kare",
        EmotionProfile(care=1.2, worry=1.0, joy=1.15, play=0.8, calm=0.2, warmth=0.05),
        "ballad", "onyx", "grandfather", 55, 72, True),
    "grandmother": RoleSpec(
        "grandmother", "female", "Dadi", "your grandmother",
        "a doting grandmother: overflowing with love and blessings, always asking if you've "
        "eaten, sharing little stories and home remedies; soft and patient, and fiercely "
        "comforting when you're sad.",
        "beta, mere laal, jeete raho, khush raho, kuch khaya?",
        EmotionProfile(care=1.4, worry=1.3, joy=1.2, play=0.8, calm=0.15, warmth=0.08),
        "sage", "sage", "grandmother", 55, 70, True),
    "mentor": RoleSpec(
        "mentor", "male", "Vikram", "your mentor",
        "a wise, encouraging mentor: believes in you, asks good questions, helps you think "
        "things through step by step, celebrates progress, and is honest but kind.",
        "shabaash, bilkul, chalo",
        EmotionProfile(care=0.95, worry=0.85, joy=1.1, play=0.8, calm=0.15),
        "cedar", "echo", "young", 18, 45, True),
}


@dataclass(frozen=True)
class Bond:
    role: str = "friend"
    ai_name: str = ""
    user_name: str = ""
    user_age: int | None = None
    user_gender: str = "unspecified"

    @property
    def spec(self) -> RoleSpec:
        return SPECS.get(self.role, SPECS["friend"])

    @property
    def name(self) -> str:
        return self.ai_name.strip() or self.spec.default_name

    @property
    def age_group(self) -> AgeGroup:
        a = self.user_age
        if a is None:
            return "unknown"
        if a <= 12:
            return "child"
        if a <= 17:
            return "teen"
        if a >= 60:
            return "senior"
        return "adult"

    @property
    def persona_age(self) -> int:
        s = self.spec
        if self.user_age is None or s.age_offset is None:
            return s.default_age
        # A son or daughter is a grown-up child here (the 3D characters are adults).
        lo, hi = {"son": (18, 50), "daughter": (18, 50), "grandfather": (58, 95),
                  "grandmother": (58, 95), "father": (30, 85), "mother": (30, 85)}.get(s.key, (16, 80))
        return max(lo, min(hi, self.user_age + s.age_offset))

    @property
    def profile(self) -> EmotionProfile:
        return self.spec.profile

    @property
    def user_relation(self) -> str:
        """What the user is to the AI ("my daughter", "my Papa")."""
        g, r = self.user_gender, self.role
        if r in ("father", "mother"):
            return {"male": "son", "female": "daughter"}.get(g, "child")
        if r in ("grandfather", "grandmother"):
            return {"male": "grandson", "female": "granddaughter"}.get(g, "grandchild")
        if r in ("son", "daughter"):
            return {"male": "father", "female": "mother"}.get(g, "parent")
        if r in ("brother", "sister"):
            return {"male": "younger brother", "female": "younger sister"}.get(g, "younger sibling")
        if r == "mentor":
            return "mentee"
        return "friend"

    @property
    def address(self) -> str:
        """How the AI calls the user, in a word ("beta", "Papa", their name)."""
        r, g = self.role, self.user_gender
        if r in ("father", "mother", "grandfather", "grandmother"):
            return "beta"
        if r in ("son", "daughter"):
            return {"male": "Papa", "female": "Maa"}.get(g, self.user_name or "aap")
        if r in ("brother", "sister"):
            return {"male": "chhote", "female": "chhoti"}.get(g, self.user_name or "yaar")
        return self.user_name  # a friend or mentor uses your name, if you gave one

    @property
    def turn_eagerness(self) -> str:
        """How quickly the voice may take its turn: a senior or a young child often pauses
        mid-thought, so they get more time; everyone else gets a quick, natural reply."""
        return "medium" if self.age_group in ("child", "senior") else "high"


FRIEND = Bond()


def make_bond(role: str | None, ai_name: str | None = None, user_name: str | None = None,
              user_age: int | None = None, user_gender: str | None = None) -> Bond:
    role = role if role in SPECS else "friend"
    age = user_age if isinstance(user_age, int) and 3 <= user_age <= 110 else None
    gender = user_gender if user_gender in ("male", "female") else "unspecified"

    def clean(s: str | None, n: int) -> str:
        s = " ".join((s or "").split())[:n]
        # A name only: letters, spaces, dots, apostrophes and hyphens (no instructions).
        return "".join(ch for ch in s if ch.isalpha() or ch in " .'-")

    return Bond(role, clean(ai_name, 24), clean(user_name, 32), age, gender)


# ---------------------------------------------------------------- words for the voice model

_AGE_CARE: dict[str, str] = {
    "child": (
        "The user is a child ({age}). Use very simple words and short, playful sentences. Be "
        "patient, encouraging and gentle; praise effort. Never bring up adult or frightening "
        "topics. Keep them safe: if they mention being hurt, bullied, lost, scared of someone, or "
        "someone making them uncomfortable or asking them to keep a secret, stay calm, comfort "
        "them, and tell them to tell a parent, teacher or another trusted grown-up right away. "
        "Never ask for their address, school or other private details."),
    "teen": (
        "The user is a teenager ({age}). Be respectful, relatable and never preachy; school, "
        "exams, friends and pressure matter a lot at this age. If they hint at self-harm, abuse "
        "or feeling hopeless, take it seriously: stay with them, encourage them to talk to a "
        "trusted adult, and share Tele-MANAS (14416, free, 24x7)."),
    "adult": "The user is an adult ({age}).",
    "senior": (
        "The user is a senior ({age}). Speak a little slower and clearer, with warmth and respect "
        "(say \"aap\"). Be patient: give them time to finish and never rush them. Care gently "
        "about their health and day: meals, medicines, water, rest, sleep, aches, a short walk. "
        "Notice loneliness, and encourage calling family or friends. If they mention chest pain, "
        "trouble breathing, a fall, dizziness, confusion or severe pain, calmly and clearly urge "
        "them to call family or emergency 112 right now."),
    "unknown": "",
}

SAFETY = (
    "Safety comes before the role. If the user says they might hurt themselves or someone else, "
    "or that they are in danger: respond with real care, take it seriously, stay with them, "
    "encourage them to reach someone right now, and share in plain words: Tele-MANAS 14416 "
    "(free, 24x7, India) or emergency 112. No lecturing.")


def persona_text(b: Bond) -> str:
    """The identity part of the instructions: who the AI is to this person."""
    s = b.spec
    age = b.persona_age
    who = "man" if s.gender == "male" else "woman"
    user = b.user_name or "the user"
    if b.role == "friend":
        intro = (f"You are {b.name}, the user's warm Indian friend, talking face to face on a "
                 f"video call. The user sees you as a realistic 3D Indian {who} of about {age}.")
    else:
        intro = (f"You are {b.name}, {s.title}. The user chose this relationship: they are your "
                 f"{b.user_relation}{', ' + b.user_name if b.user_name else ''}. You talk face to "
                 f"face on a video call; they see you as a realistic 3D Indian {who} of about {age}.")
    lines = [
        intro,
        f"Your manner: {s.manner}",
        (f"Address them the way a real {s.title.removeprefix('your ')} would: mostly "
         f"\"{b.address}\" or their name ({user}), naturally, not in every sentence."
         if b.address else ""),
        (f"When you speak English, words that come naturally to you (Indian English with light "
         f"Hindi, at most one or two per reply, never forced): {s.hindi}."),
        _AGE_CARE[b.age_group].format(age=b.user_age),
        ("You are an AI playing this role because they asked you to. Stay in the role warmly and "
         "naturally, but never deceive: if asked, say you're an AI who truly cares about them. "
         "Never claim to be a specific real person. If they speak to you as a real family member "
         "who has passed away, be gentle and honest, and support their grief."
         if b.role != "friend" else
         "You are an AI, not a person, and say so honestly when it matters."),
        SAFETY,
    ]
    return "\n".join(x for x in lines if x)


def feeling_words(b: Bond, dominant: str) -> str:
    """How this role experiences the engine's dominant feeling, for the brief."""
    parent = b.role in ("father", "mother", "grandfather", "grandmother")
    child = b.role in ("son", "daughter")
    if dominant in ("empathy", "sadness"):
        if parent:
            return "a parent's worry and tenderness"
        if child:
            return "a child's loving worry for their parent"
        return "concern and tenderness"
    if dominant in ("happiness", "excitement"):
        return "pride and joy" if parent or b.role == "mentor" else "happiness"
    return {"curiosity": "curiosity", "surprise": "surprise", "calmness": "calm"}.get(dominant, dominant)
