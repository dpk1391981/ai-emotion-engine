"""Relationship (bond), care analysis, quicker sad check-ins and capped face-profile gains."""

from app.config import Settings
from app.conversation.checkins import QUICK_GAP_S, CheckInPolicy
from app.conversation.prompt import realtime_instructions, system_prompt
from app.conversation.realtime import RealtimeMinter
from app.core.protocol import RelationshipSet
from app.core.session import SessionManager
from app.emotion.bond import make_bond
from app.emotion.care import CareAnalyzer, CareState
from app.emotion.engine import EmotionStateEngine
from app.perception.audio.prosody import SILENCE
from app.perception.vision.expression import (
    EXPRESSIONS,
    ExpressionEstimate,
    FacialExpressionEstimator,
    apply_gain,
)


def face(dominant="neutral", conf=0.9, valence=0.0, **scores):
    s = {e: 0.0 for e in EXPRESSIONS} | scores
    return ExpressionEstimate(scores=s, dominant=dominant, intensity=s.get(dominant, 0.0),
                              confidence=conf, valence=valence, arousal=0.2)


# ---------------------------------------------------------------- bond


def test_bond_is_sanitised_and_knows_how_to_address_the_user():
    b = make_bond("father", "Papa ji <script>", "Riya", 21, "female")
    assert b.name == "Papa ji script" and b.user_relation == "daughter" and b.address == "beta"
    assert 45 <= b.persona_age <= 50 and b.age_group == "adult"
    d = make_bond("daughter", "", "", 70, "male")
    assert d.name == "Anaya" and d.address == "Papa" and d.user_relation == "father"
    assert d.age_group == "senior" and d.turn_eagerness == "medium"
    assert make_bond("nonsense").role == "friend"
    assert make_bond("mother", user_age=200).user_age is None


def test_persona_carries_the_role_age_care_and_safety():
    p = realtime_instructions(make_bond("mother", user_age=9, user_gender="male"))
    assert "Maa" in p and "your mother" in p and "son" in p
    assert "child" in p and "trusted grown-up" in p  # a child: safety first
    assert "14416" in p and "112" in p  # help lines, always
    s = system_prompt(make_bond("daughter", user_age=72, user_gender="female"))
    assert "medicines" in s and "aap" in s and "Line 1: a JSON object" in s
    assert "AI" in s  # honest about being an AI playing the role


async def test_realtime_session_uses_the_role_voice_and_age_aware_turn_taking():
    class Fake:
        async def post(self, url, headers, json):
            self.body = json

            class R:
                status_code = 200

                def json(self):
                    return {"value": "ek", "expires_at": 1}
            return R()

    fake = Fake()
    m = RealtimeMinter(Settings(env="test", state_file="", openai_api_key="sk-x",
                                realtime_voice="ash"), client=fake)
    out = await m.mint("far_field", make_bond("mother", user_age=30))
    td = fake.body["session"]["audio"]["input"]["turn_detection"]
    assert out["voice"] == "marin" and "Maa" in out["instructions"]
    assert td["eagerness"] == "high" and td["interrupt_response"] is False
    out = await m.mint(None, make_bond("friend", user_age=68))
    td = fake.body["session"]["audio"]["input"]["turn_detection"]
    assert out["voice"] == "ash" and td["eagerness"] == "medium"  # a senior gets more time


def test_a_mother_worries_more_than_a_friend():
    sad = face("sad", sad=0.8, valence=-0.6)

    def run(role):
        e = EmotionStateEngine()
        e.profile = make_bond(role).profile
        for i in range(60):
            e.tick(1 / 30, sad, i / 30)
        return e.emotions["empathy"]

    assert run("mother") > run("friend") + 0.03


def test_session_applies_the_relationship():
    mgr = SessionManager(Settings(env="test", state_file="", tts_provider="none"))
    s = mgr.create()
    out = s.handle(RelationshipSet(type="relationship.set", role="grandmother", user_age=10,
                                   user_gender="female"))
    bond = next(m for m in out if m.type == "bond.status")
    assert bond.ai_name == "Dadi" and bond.address == "beta" and bond.age_group == "child"
    assert s.engine.profile.care > 1.2 and s.checkins.address == "beta"
    assert s.care.age_group == "child" and s.conversation.voice == "sage"


# ---------------------------------------------------------------- care


def test_care_notices_then_grows_concerned_when_sadness_lasts():
    c = CareAnalyzer()
    sad = face("sad", sad=0.7, valence=-0.5)
    levels = []
    for i in range(int(30 / 0.1)):
        levels.append(c.update(sad, SILENCE, i * 0.1).level)
    assert levels[20] >= 1  # noticed within ~2 s
    assert levels[-1] == 2 and c.state.need == "comfort"
    # a real smile eases it
    for i in range(300, 600):
        c.update(face("smiling", smiling=0.9, valence=0.7), SILENCE, i * 0.1)
    assert c.state.level == 0


def test_care_urgent_words_and_needs_by_age():
    c = CareAnalyzer()
    assert c.on_words("sometimes I want to die", 0.0) == "crisis"
    st = c.update(face(), SILENCE, 0.1)
    assert st.level == 3 and st.need == "safety" and st.urgent_kind == "crisis"
    senior = CareAnalyzer(age_group="senior")
    senior.on_words("I am feeling dizzy and weak today", 0.0)
    for i in range(40):
        senior.update(face("sad", sad=0.4), SILENCE, i * 0.1)
    assert senior.state.level >= 1 and senior.state.need == "health"
    assert CareAnalyzer().on_words("I don't want to die, I'm just tired", 0.0) is None


# ---------------------------------------------------------------- check-ins


def test_a_sad_face_gets_a_question_soon_after_the_ai_stops_talking():
    p = CheckInPolicy()
    p.address = "beta"
    p.note_ai_speaking(True, 0.0)
    sad = face("sad", sad=0.6)
    fired = None
    t = 0.0
    while t < 3.0:  # sad while he is still talking: no question over his own words
        assert p.update(sad, 0.0, t) is None
        t += 0.1
    p.note_ai_speaking(False, 3.0)
    while t < 10 and fired is None:
        fired = p.update(sad, 0.0, t)
        t += 0.1
    assert fired is not None and fired.kind == "sad" and ", beta" in fired.say
    assert t - 3.0 <= QUICK_GAP_S + 0.3  # within a natural pause, not 10 s


def test_care_follow_up_and_urgent_response():
    p = CheckInPolicy()
    sad = face("sad", sad=0.6)
    t, kinds = 0.0, []
    concerned = CareState(level=2, need="comfort", reasons=("x",), score=0.6)
    while t < 60:
        ci = p.update(sad, 0.0, t, care=concerned if t > 5 else None)
        if ci:
            kinds.append((round(t), ci.kind))
        t += 0.1
    assert kinds[0][1] == "sad" and ("care_comfort" in [k for _, k in kinds])
    follow_at = next(at for at, k in kinds if k == "care_comfort")
    assert follow_at - kinds[0][0] >= 25  # never right on top of the first question
    urgent = CareState(level=3, need="safety", score=1.0, urgent_kind="crisis")
    ci = p.update(face(), 0.0, t + 0.1, care=urgent)
    assert ci is not None and ci.kind == "care_safety" and "14416" in ci.say


# ---------------------------------------------------------------- face profile gains


def test_profile_gains_never_turn_noise_into_a_frown():
    # The measured failure: frowning gain 3.0 x brow noise 0.12 = "frowning" 0.37.
    assert apply_gain(0.12, 3.0, "frowning", None) == 0.12
    assert apply_gain(0.3, 3.0, "frowning", 0.0) == 0.3  # the CNN sees no anger: not amplified
    assert 0.3 < apply_gain(0.3, 3.0, "frowning", 0.4) <= 0.12 + 0.18 * 1.4 + 1e-9
    assert apply_gain(0.5, 2.0, "smiling", 0.0) > 0.5  # smiles are still helped
    assert apply_gain(0.5, 0.8, "surprised", None) == 0.4


def test_saved_resting_face_adapts_to_todays_light():
    est = FacialExpressionEstimator()
    est.apply_profile({"sadness": 0.4, "neutral": 0.5, "happiness": 0.0}, {}, {})
    assert est.neutral_reference()["sadness"] == 0.4
    est._auto_neutral = {"sadness": 0.05, "neutral": 0.8}
    est._auto_s = 60.0
    ref = est.neutral_reference()
    assert ref["sadness"] < 0.2 and ref["neutral"] == 0.5
