"""Conversation manager: turns, timing and speech for one session.

    your words (audio ─► speech-to-text, or typed) ─► your turn
        ends after TURN_END_S of silence; never cut short while you talk
    ─► instant local appraisal ─► emotion engine reacts at once
    ─► language model, streaming:
         line 1  meaning appraisal ─► emotion engine (bounded; the engine decides)
         text    ─► sentences ─► voice clips ─► avatar speech + lip sync
    you start talking while it speaks ─► it stops (barge-in) and listens

The emotion engine stays the authority for the AI's emotions: this module only passes
it evidence about meaning, and passes the model a read-only view of the engine's state.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import deque
from collections.abc import Callable, Coroutine
from typing import Any

from app.conversation.appraisal import lexicon_appraisal, parse_appraisal, parse_perform
from app.conversation.language import reply_hint
from app.conversation.llm import LLMProvider, OfflineCompanion, ReplyRequest
from app.conversation.memory import ConversationMemory, MemoryRecord
from app.conversation.stt import STTProvider
from app.conversation.prompt import system_prompt
from app.core.protocol import AISpeech, AIStop, ConversationStatus, ConversationTurn
from app.emotion.bond import FRIEND, Bond
from app.emotion.engine import EmotionStateEngine
from app.expression.tts import TTSProvider, speaking_style

logger = logging.getLogger(__name__)

TURN_END_S = 0.9  # silence that ends your turn
SPEAK_AFTER_SILENCE_S = 0.5  # never start talking over you
BARGE_IN_S = 0.7  # (kept for reference) a short sound never interrupts on its own any more
# While the AI speaks, a sound only stops it once it is clearly a real sentence: either the
# words come back from speech-to-text, or someone keeps talking this long and loud.
BARGE_IN_HARD_S = 2.5
BARGE_IN_SNR_DB = 15.0  # ...clearly louder than any echo of its own voice
# Not a turn: laughter, "hmm", "okay" said while listening, and the phrases speech-to-text
# invents from noise. They never interrupt the AI or start a new reply.
_LAUGH = re.compile(r"^(?:h+[aeiou]+h*[\s,!.-]*){1,}$|^(?:hehe+|haha+|lol|lmao)[\s!.]*$", re.I)
BACKCHANNEL = {"hmm", "hm", "mm", "mhm", "uh", "um", "ah", "oh", "ok", "okay", "yeah", "yes",
               "yep", "right", "nice", "wow", "cool", "achha", "accha", "haan", "ha"}
NOISE_PHRASES = {"you", "thank you", "thanks", "thank you very much", "bye", "bye bye",
                 "thanks for watching", "thank you for watching", "so", "the", "i"}
HISTORY_MESSAGES = 24
# Heard a voice but no words: say so (quietly, on screen) instead of doing nothing.
NOT_HEARD_NOTICE = ("I heard you, but couldn't make out the words. "
                    "Please say it again, a little closer to the mic.")
NOT_HEARD_MIN_S = 1.0  # shorter sounds (a cough, a click) are ignored without a notice
USER_FLOOR_S = 1.2  # after you stop talking, the AI waits this long before speaking unprompted
# Sentences that queue up while speech-to-text is busy are transcribed together, in one pass
# (Whisper pads every call to a 30 s window, so three short sentences cost three full passes).
# Measured on a laptop on battery saver: 4-9 s per pass, so a 3-sentence backlog delayed the
# reply by up to 15 s.
MERGE_MAX_S = 25.0
MERGE_GAP_S = 0.3  # silence put between merged sentences
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+")
_UNSPEAKABLE = re.compile(r"[*_#`>\[\]{}|~]|[\U0001F000-\U0001FAFF☀-➿]")


def not_a_turn(text: str, confidence: float, while_replying: bool) -> bool:
    """True for laughter, noise and (while the AI talks) short listening sounds."""
    words = re.sub(r"[^\w\s']", " ", text.lower()).split()
    if not words:
        return True
    joined = " ".join(words)
    if _LAUGH.match(text.strip()) or all(re.fullmatch(r"(?:ha|he|hah|heh)+", w) for w in words):
        return True
    if joined in NOISE_PHRASES and confidence < 0.6:
        return True
    if while_replying and len(words) <= 2 and all(w in BACKCHANNEL for w in words):
        return True
    return False


def speakable(text: str) -> str:
    """Strips markdown and emoji so the voice reads only words."""
    return " ".join(_UNSPEAKABLE.sub("", text).split())


class ConversationManager:
    def __init__(
        self,
        *,
        llm: LLMProvider,
        stt: STTProvider,
        tts: TTSProvider,
        memory: ConversationMemory,
        engine: EmotionStateEngine,
        context_fn: Callable[[], dict],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.llm = llm
        self.stt = stt
        self.tts = tts
        self.memory = memory
        self.engine = engine
        self.context_fn = context_fn
        self.clock = clock
        self.fallback = OfflineCompanion()
        # Set by the gateway: how to send a message, and how to run a background task.
        self.emit: Callable[[Any], None] = lambda msg: None
        self.on_speech: Callable[[float], None] = lambda now: None
        # The AI's voice started/stopped (check-in timing), and what the user said (care).
        self.on_ai_speaking: Callable[[bool, float], None] = lambda speaking, now: None
        self.on_user_words: Callable[[str, float], None] = lambda text, now: None
        self.bond: Bond = FRIEND
        self._system: str | None = None  # the persona prompt (None: the default friend)
        self.voice: str | None = None  # the natural voice for this relationship
        self.voice_persona: str | None = None  # who is speaking, for the voice's manner
        self._tasks: set[asyncio.Task] = set()

        self.side_talk = False  # the user is talking to someone else (turned away): not a turn
        self.realtime_available = False  # set by the session manager (OpenAI key + enabled)
        self.realtime_live = False  # the browser's speech-to-speech call is connected
        self._rt_turn = 0
        self.listen = False  # consent to transcribe the user's speech
        self.remember = False  # consent to keep memory between sessions
        self.history: deque[tuple[str, str]] = deque(maxlen=HISTORY_MESSAGES)
        self.state = "idle"  # idle | listening | transcribing | thinking | speaking
        self.speech_style: str | None = None  # feeling of the sentence being spoken
        self.notice: str | None = None
        self._pending: list[str] = []
        self._transcribing = 0  # sentences waiting for, or in, speech-to-text
        self._audio_queue: deque[tuple[bytes, int]] = deque()
        self._stt_worker: asyncio.Task | None = None
        self._user_speaking = False
        self._silent_since = clock()
        self._heard_at: float | None = None  # when the user's voice was last heard
        self._reply_task: asyncio.Task | None = None
        self._reply_id = 0
        self._speaking_until = 0.0
        self._spoken: list[str] = []
        self._memory = MemoryRecord()
        # Counts for the session log (never the words themselves).
        self.stats = {"utterances": 0, "transcripts": 0, "replies": 0, "speech_ignored": 0}

    # ------------------------------------------------------------------ plumbing

    def spawn(self, coro: Coroutine[Any, Any, Any]) -> asyncio.Task:
        task = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def close(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.wait(self._tasks)
        if self.remember:
            await self._summarise_memory()

    def set_bond(self, bond: Bond) -> None:
        """Who the AI is to this person: its persona prompt and its voice follow."""
        self.bond = bond
        self._system = None if bond.role == "friend" and not bond.user_name and bond.user_age is None \
            else system_prompt(bond)
        self.voice = bond.spec.tts_voice or None
        sp = bond.spec
        self.voice_persona = (None if bond.role == "friend" else
                              f"{sp.title.replace('your ', 'a loving Indian ')} of about {bond.persona_age}, "
                              f"speaking to their {bond.user_relation}")

    def _set_state(self, state: str) -> None:
        if state != self.state:
            was_speaking = self.state == "speaking"
            self.state = state
            if was_speaking != (state == "speaking"):
                self.on_ai_speaking(state == "speaking", self.clock())
            self.emit(self.status())

    def _llm_unreachable(self) -> bool:
        return getattr(self.llm, "reachable", None) is False

    def status(self) -> ConversationStatus:
        offline = isinstance(self.llm, OfflineCompanion) or self._llm_unreachable()
        return ConversationStatus(
            state=self.state,
            listen=self.listen,
            remember=self.remember,
            llm=self.llm.name,
            llm_model=self.llm.model,
            offline=offline,
            stt=self.stt.name,
            stt_ready=self.stt.ready,
            notice=self.notice,
            realtime=self.realtime_available,
            realtime_live=self.realtime_live,
        )

    @property
    def face_mode(self) -> str:
        """What the face should look like: attentive, thinking or talking."""
        if self.state == "speaking":
            return "speaking"
        if self.state in ("thinking", "transcribing"):
            return "thinking"
        if self._user_speaking and self.listen:
            return "listening"
        return "idle"

    # ------------------------------------------------------------------ inputs

    def set_consent(self, listen: bool, remember: bool) -> None:
        if remember and not self.remember:
            self._memory = self.memory.load()
        if not remember:
            self._memory = MemoryRecord()
        if (listen, remember) != (self.listen, self.remember):
            logger.info("conversation consent", extra={"listen": listen, "remember": remember})
        self.listen, self.remember = listen, remember
        if listen and not self.stt.ready and self.stt.available:
            self.spawn(self._prepare_stt())
        self.emit(self.status())

    async def _prepare_stt(self) -> None:
        await self.stt.prepare()
        self.emit(self.status())

    async def forget(self) -> None:
        await self.memory.forget()
        self._memory = MemoryRecord()
        self.history.clear()
        self.notice = "Memory deleted."
        self.emit(self.status())

    def on_audio(self, pcm: bytes, sample_rate: int) -> None:
        if self.realtime_live:
            return  # the Realtime call hears you itself: never answer twice
        if self.side_talk:
            self.stats["speech_ignored"] += 1
            logger.info("speech ignored", extra={"reason": "talking to someone else"})
            return
        if not self.listen or not self.stt.available:
            self.stats["speech_ignored"] += 1
            if self.stats["speech_ignored"] == 1:
                logger.info("speech ignored", extra={
                    "reason": "Hear my words is off" if not self.listen else "no speech-to-text"})
            return
        self.stats["utterances"] += 1
        self._transcribing += 1
        if self.state in ("idle", "listening"):
            self._set_state("transcribing")
        self._audio_queue.append((pcm, sample_rate))
        if self._stt_worker is None or self._stt_worker.done():
            self._stt_worker = self.spawn(self._stt_loop())

    async def _stt_loop(self) -> None:
        """One sentence at a time, in order; whatever queued up meanwhile goes in one pass."""
        while self._audio_queue:
            pcm, rate = self._audio_queue.popleft()
            parts, total = [pcm], len(pcm) / 2 / rate
            while self._audio_queue and self._audio_queue[0][1] == rate:
                nxt = len(self._audio_queue[0][0]) / 2 / rate
                if total + MERGE_GAP_S + nxt > MERGE_MAX_S:
                    break
                parts.append(self._audio_queue.popleft()[0])
                total += MERGE_GAP_S + nxt
            gap = b"\x00\x00" * int(rate * MERGE_GAP_S)
            await self._transcribe(gap.join(parts), rate, len(parts))

    async def _transcribe(self, pcm: bytes, sample_rate: int, sentences: int = 1) -> None:
        audio_s = round(len(pcm) / 2 / max(1, sample_rate), 1)
        t0 = time.monotonic()
        try:
            t = await self.stt.transcribe(pcm, sample_rate)
        except Exception:  # noqa: BLE001
            logger.exception("transcription failed")
            t = None
        finally:
            self._transcribing -= sentences
        ms = round((time.monotonic() - t0) * 1000)
        replying = self.state == "speaking" or (
            self._reply_task is not None and not self._reply_task.done())
        if t and not_a_turn(t.text, t.confidence, replying):
            logger.info("not a turn: ignored", extra={"words": len(t.text.split()),
                                                       "while_replying": replying})
            t = None
            if self._transcribing == 0 and self.state == "transcribing":
                self._set_state("idle")
            return
        if not t:
            logger.info("no words recognised", extra={"audio_s": audio_s, "ms": ms})
            if audio_s >= NOT_HEARD_MIN_S and not self._pending and not replying:
                self.notice = NOT_HEARD_NOTICE
                self.emit(self.status())
        if t:
            self.stats["transcripts"] += 1
            logger.info("speech transcribed", extra={  # metadata only, never the words
                "audio_s": audio_s, "words": len(t.text.split()), "sentences": sentences,
                "confidence": round(t.confidence, 2), "ms": ms, "stt": self.stt.name})
            if self.notice == NOT_HEARD_NOTICE:
                self.notice = None
            if replying:  # real words while it talks: now it is a barge-in
                self.interrupt()
            self._pending.append(t.text)
            self.emit(ConversationTurn(role="user", text=t.text, final=False,
                                       confidence=round(t.confidence, 2)))
        if self._transcribing == 0 and self.state == "transcribing":
            self._set_state("idle")

    def on_text(self, text: str) -> None:
        """A typed message: answer right away (interrupting any reply in progress)."""
        text = " ".join(text.split())
        if not text:
            return
        if self._reply_task and not self._reply_task.done():
            self.interrupt()
        self.emit(ConversationTurn(role="user", text=text, final=False))
        self._pending = [text]
        self._start_reply()

    def on_voice(self, speaking: bool, speech_s: float, snr_db: float, ai_speaking: bool,
                 now: float) -> None:
        """Microphone voice activity, about 10 times a second."""
        if ai_speaking:
            # Our own voice may leak into the mic: only a clear, sustained voice counts,
            # and then it is a barge-in (the user wants to talk).
            if (self.state == "speaking" and speaking and speech_s >= BARGE_IN_HARD_S
                    and snr_db >= BARGE_IN_SNR_DB):
                self.interrupt()
            return
        self._user_speaking = speaking
        if speaking:
            self._silent_since = now
            self._heard_at = now
            if self.state == "speaking" and speech_s >= BARGE_IN_HARD_S:
                self.interrupt()

    def busy(self, now: float) -> bool:
        """Someone has the floor: you are talking (or just were), your words are being turned
        into a reply, or the AI is answering. Nothing unprompted may be said then: a greeting
        or a check-in would cut you off, and the mic ignores everything while the AI talks."""
        just_spoke = self._heard_at is not None and now - self._heard_at < USER_FLOOR_S
        return (self._user_speaking or just_spoke or bool(self._pending)
                or self._transcribing > 0 or self.state != "idle")

    def tick(self, now: float) -> None:
        """Called 30 times a second: ends turns and settles the speaking state."""
        reply_running = self._reply_task is not None and not self._reply_task.done()
        if (self._pending and not self._transcribing and not reply_running
                and not self._user_speaking and now - self._silent_since >= TURN_END_S):
            self._start_reply()
        if self.state == "speaking" and now >= self._speaking_until and not reply_running:
            self._set_state("idle")

    # ------------------------------------------------------------------ realtime voice

    def on_realtime_state(self, state: str) -> None:
        """The browser's speech-to-speech call: the face and turn-taking follow it."""
        was_live = self.realtime_live
        self.realtime_live = state != "off"
        now = self.clock()
        if self.realtime_live and not was_live:
            # One voice only: from the moment a call starts, the classic pipeline stops (any
            # reply in progress is cut, and what it was about to answer is dropped).
            self._pending = []
            if self._reply_task and not self._reply_task.done():
                self.interrupt()
        if state == "connecting":
            self._set_state("idle")
        elif state == "listening":
            self._user_speaking, self._heard_at = True, now
            self._set_state("listening")
        elif state == "thinking":
            self._user_speaking = False
            self.engine.acknowledge(now)  # a nod the moment you finish: "I'm with you"
            self._set_state("thinking")
        elif state == "speaking":
            self._speaking_until = now + 3600  # until the browser says it stopped
            self._set_state("speaking")
            self.on_speech(now)
        else:
            self._user_speaking = False
            self._speaking_until = 0.0
            self._set_state("idle")
        if was_live != self.realtime_live:
            self.emit(self.status())

    def on_realtime_turn(self, role: str, text: str) -> None:
        text = " ".join(text.split())
        if not text:
            return
        now = self.clock()
        if role == "user":
            if not_a_turn(text, 0.9, False):
                return
            self._rt_turn += 1
            self.stats["transcripts"] += 1
            self.on_user_words(text, now)
            self.emit(ConversationTurn(role="user", text=text, final=True))
            self.engine.on_meaning(lexicon_appraisal(text), now)  # the words move its feelings
            self.history.append(("user", text))
        else:
            self.stats["replies"] += 1
            self.speech_style = speaking_style(text, getattr(self.engine, "dominant", None))
            self._reply_id += 1
            self.emit(ConversationTurn(role="ai", text=text, reply_id=self._reply_id, seq=0,
                                       final=True))
            self.history.append(("ai", text))

    def on_realtime_partial(self, text: str) -> None:
        """The start of his reply in a call, while it streams: his face takes the feeling of
        what he is saying as he says it (gentle, cheerful…), in sync with the voice."""
        text = " ".join(text.split())
        if text:
            self.speech_style = speaking_style(text, getattr(self.engine, "dominant", None))

    def interrupt(self) -> None:
        """Stops talking at once: the user has the floor."""
        if self._reply_task and not self._reply_task.done():
            self._reply_task.cancel()
        self.emit(AIStop(reply_id=self._reply_id))
        if self._spoken:
            self.history.append(("ai", " ".join(self._spoken) + " ..."))
            self._spoken = []
        self._speaking_until = 0.0
        self._set_state("listening" if self._user_speaking else "idle")

    # ------------------------------------------------------------------ replying

    def _start_reply(self) -> None:
        text = " ".join(self._pending).strip()
        self._pending = []
        if not text:
            return
        self._reply_id += 1
        self.stats["replies"] += 1
        if self.notice == NOT_HEARD_NOTICE:
            self.notice = None
        self.emit(ConversationTurn(role="user", text=text, final=True))
        self.engine.acknowledge(self.clock())  # a nod at once while it thinks of a reply
        self._reply_task = self.spawn(self._reply(self._reply_id, text))

    async def _reply(self, reply_id: int, text: str) -> None:
        self._spoken = []
        self._set_state("thinking")
        now = self.clock()
        self.on_user_words(text, now)
        lex = lexicon_appraisal(text)
        self.engine.on_meaning(lex, now)  # an instant first reaction
        req = ReplyRequest(
            user_text=text,
            history=list(self.history),
            context=self.context_fn(),
            memory=self._memory.as_prompt() if self.remember else None,
            system=self._system,
            language_hint=reply_hint(text),
        )
        self.history.append(("user", text))
        sentences: asyncio.Queue[str | None] = asyncio.Queue()
        speaker = self.spawn(self._speak(reply_id, sentences))
        parts: list[str] = []
        try:
            try:
                check = getattr(self.llm, "ensure_reachable", None)
                base_url = getattr(self.llm, "base_url", "")
                local = "localhost" in base_url or "127.0.0.1" in base_url
                # Only a local model server (Ollama) is pre-checked; a cloud service is just
                # tried (a slow health check must never turn a good reply into an offline one).
                if check is not None and local and not await check():
                    where = getattr(self.llm, "base_url", "the model")
                    raise ConnectionError(f"can't reach {where}")
                await self._produce(self.llm, req, sentences, parts, lex.intent)
                if hasattr(self.llm, "reachable"):
                    self.llm.reachable = True  # it just answered
                self.notice = None
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - fall back rather than go silent
                logger.warning("language model failed; answering offline",
                               extra={"error": str(exc)[:200]})
                base = getattr(self.llm, "base_url", "")
                if self._llm_unreachable() and ("localhost" in base or "127.0.0.1" in base):
                    self.notice = ("The local AI model isn't running (Ollama at "
                                   f"{base.removesuffix('/v1')}), so I replied in offline mode.")
                else:
                    self.notice = "The AI service didn't answer, so I replied in offline mode."
                self.emit(self.status())
                if not parts:
                    await self._produce(self.fallback, req, sentences, parts, lex.intent)
            await sentences.put(None)
            await speaker
        finally:
            if not speaker.done():
                speaker.cancel()
        reply = " ".join(parts)
        if reply:
            self.history.append(("ai", reply))
            self._spoken = []
            if self.remember:
                self._remember(text, reply)

    async def _produce(self, provider: LLMProvider, req: ReplyRequest,
                       out: asyncio.Queue[str | None], parts: list[str], lex_intent: str) -> None:
        buf = ""
        header_done = False
        async for delta in provider.stream(req):
            buf += delta
            if not header_done:
                if "\n" not in buf and len(buf) < 400:
                    continue
                first, _, rest = buf.partition("\n")
                appraisal = parse_appraisal(first)
                if appraisal is not None:
                    buf = rest
                    # "dance for me", "smile!": his body does it while he answers.
                    action, expression = parse_perform(first)
                    if action or expression:
                        self.engine.perform(action, expression, self.clock())
                    # The model's reading adds what the instant lexicon missed (sarcasm,
                    # context); the engine still decides what it means for its emotions.
                    if appraisal.intent != lex_intent:
                        self.engine.on_meaning(appraisal, self.clock())
                header_done = True
            while (m := _SENTENCE_END.search(buf)):
                await self._sentence(buf[: m.end()], out, parts)
                buf = buf[m.end():]
        if not header_done and parse_appraisal(buf) is not None:
            buf = ""  # the whole output was only an appraisal
        await self._sentence(buf, out, parts)

    async def _sentence(self, raw: str, out: asyncio.Queue[str | None], parts: list[str]) -> None:
        sentence = speakable(raw)
        if sentence:
            parts.append(sentence)
            await out.put(sentence)

    async def _speak(self, reply_id: int, sentences: asyncio.Queue[str | None]) -> None:
        seq = 0
        while (sentence := await sentences.get()) is not None:
            # Turn-taking: never start (or continue) speaking while the user talks.
            while self._user_speaking or self.clock() - self._silent_since < SPEAK_AFTER_SILENCE_S:
                if not self.listen:
                    break
                await asyncio.sleep(0.05)
            mood = getattr(self.engine, "dominant", None) if self.engine else None
            who = {"voice": self.voice, "persona": self.voice_persona} if self.voice else {}
            clip = await self.tts.synthesize(sentence, mood, **who) if self.tts.available else None
            self.speech_style = speaking_style(sentence, mood)
            now = self.clock()
            self._set_state("speaking")
            self.emit(ConversationTurn(role="ai", text=sentence, reply_id=reply_id, seq=seq,
                                       final=False))
            if clip:
                self.emit(AISpeech(text=clip.text, audio_url=f"/api/tts/{clip.id}.wav",
                                   duration_ms=clip.duration_ms, reply_id=reply_id, seq=seq))
                duration = clip.duration_ms / 1000
            else:
                duration = 0.35 * len(sentence.split()) + 0.3
            self._speaking_until = max(now, self._speaking_until) + duration
            self._spoken.append(sentence)
            self.on_speech(now)
            seq += 1

    # ------------------------------------------------------------------ memory

    def _remember(self, user_text: str, reply: str) -> None:
        now = time.time()
        self._memory.turns += [{"role": "user", "text": user_text, "t": now},
                               {"role": "ai", "text": reply, "t": now}]
        self.spawn(self.memory.save(self._memory))

    async def _summarise_memory(self) -> None:
        """Best effort: a short summary for next time (only with a real language model)."""
        if isinstance(self.llm, OfflineCompanion) or len(self._memory.turns) < 4:
            await self.memory.save(self._memory)
            return
        transcript = "\n".join(f"{t['role']}: {t['text']}" for t in self._memory.turns[-20:])
        try:
            summary = await asyncio.wait_for(self.llm.complete([
                {"role": "system", "content": "Update a short memory of a user for a friendly "
                 "companion AI: facts they shared, preferences, ongoing topics. At most 80 "
                 "words. No guesses about feelings."},
                {"role": "user", "content": f"Previous summary: {self._memory.summary or 'none'}"
                 f"\n\nNew conversation:\n{transcript}"},
            ], 160), timeout=8.0)
            if summary.strip():
                self._memory.summary = summary.strip()[:1000]
        except Exception:  # noqa: BLE001
            logger.info("memory summary skipped")
        await self.memory.save(self._memory)
