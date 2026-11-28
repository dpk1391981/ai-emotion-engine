"""Which language the user is speaking, so the AI answers in the same one.

    pure Hindi (Devanagari, or Hindi typed in Roman letters) ─► reply in Hindi, same script
    Hindi and English mixed (Hinglish)                       ─► reply in the same mix
    English                                                   ─► reply in English

Only the script and a list of common Hindi words are used: fast, offline, and good enough to
tell these three apart (the language model itself handles everything else).
"""

from __future__ import annotations

import re
from typing import Literal

Language = Literal["hindi", "hindi_roman", "hinglish", "english"]

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_LATIN = re.compile(r"[A-Za-z]")
_WORD = re.compile(r"[A-Za-z']+")
# Everyday Hindi words that are not English words (Roman spelling, as people type them).
ROMAN_HINDI = frozenset("""
hai hain hoon hun ho tha thi the nahi nahin nhi kya kyaa kaise kaisa kaisi kyun kyon kyu kab
kahan kaha kaun aap aapka aapki aapke tum tumhara tumhari tumhe tumko mera meri mere mujhe
mujhko hum hamara hamari humko tu tera teri tujhe yeh ye woh wo aur lekin magar bhi toh haan
haa haanji accha achha acha theek thik bahut bohot bahot raha rahi rahe gaya gayi gaye karo
karna karte karta karti kar kiya kiye bolo bolna batao bata suno sunao chalo chal yaar bhai
behen didi ji namaste namaskar shukriya dhanyavad dhanyawad kuch kuchh sab abhi phir fir
matlab samajh pata chahiye sakta sakti sakte wala wali wale apna apni apne bilkul zaroor
jaldi dost khana pyaar pyar dil khush udaas pareshan dukhi thoda zyada jyada ekdum mein
ko ka ki ke se par pe hoga hogi kal aaj subah shaam raat ghar kaam padhai beta beti
""".split())
# Common English words that are not also everyday Roman-Hindi words ("to", "so", "me", "do",
# "hi" and "in" are left out: "main to so gaya", "mujhe bhi do", "yeh hi hai").
_ENGLISH = frozenset("""
the a an is are was were am be been i you he she it we they my your our their him her us
them this that these those what how why when where who which and but or because if not no
yes does did have has had can could will would should just about with for of on at
from okay please thanks thank hello hey good bad really very much also too tired today
""".split())


def detect_language(text: str) -> Language | None:
    """The language of one message, or None when it is too short to tell."""
    dev = len(_DEVANAGARI.findall(text))
    lat = len(_LATIN.findall(text))
    if dev + lat < 3:
        return None
    if dev:
        # Hindi written in Devanagari, perhaps with an English word or two ("मेरा phone").
        return "hindi" if dev >= 0.6 * (dev + lat) else "hinglish"
    words = [w.lower() for w in _WORD.findall(text)]
    hindi = sum(w in ROMAN_HINDI for w in words)
    english = sum(w in _ENGLISH for w in words)
    if hindi >= 2 and english <= max(1, 0.1 * len(words)):
        return "hindi_roman"
    if hindi >= 1 and english >= 1 and hindi >= 0.25 * len(words):
        return "hinglish"
    if hindi >= 1 and english == 0 and len(words) <= 3:
        return "hindi_roman"  # "kaise ho", "haan ji"
    return "english"


_HINTS: dict[str, str] = {
    "hindi": ("The user is speaking pure Hindi: reply ONLY in natural, simple spoken Hindi "
              "(Devanagari script), with no English sentences."),
    "hindi_roman": ("The user is writing Hindi in Roman letters: reply ONLY in natural, simple "
                    "Hindi, written in Roman letters the same way, with no English sentences."),
    "hinglish": "The user is mixing Hindi and English: reply in the same Hinglish mix.",
}


def reply_hint(text: str) -> str | None:
    """A one-line instruction for the reply's language, or None for English."""
    lang = detect_language(text)
    return _HINTS.get(lang) if lang else None


def has_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI.search(text))
