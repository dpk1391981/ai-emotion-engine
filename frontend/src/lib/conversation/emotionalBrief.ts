/**
 * The emotional brief: what the perception engine sees and hears, turned into a few plain lines
 * for the voice model before every reply, so its words stay in sync with your face.
 *
 *   camera (CNN + face movements) ─┐
 *   tone of voice ─────────────────┼─► brief: right now, the last 20 s, the last minutes,
 *   gestures, eye movement ────────┤          body language, his own feeling,
 *   Arjun's simulated emotions ────┘          and how a caring friend would respond now
 *
 * The engine is the emotional brain; the voice model chooses the words. Everything here is an
 * estimate of what you *show*, never a claim about what you feel.
 */

export interface ExpressionSample {
  dominant: string;
  confidence: number;
  scores?: Record<string, number>;
}

/** Your expression over the last minute, sampled a few times a second. */
export class ExpressionHistory {
  private samples: { t: number; label: string; conf: number; sad: number }[] = [];

  push(e: ExpressionSample | null | undefined, now = Date.now()) {
    if (e) {
      this.samples.push({ t: now, label: e.confidence >= 0.3 ? e.dominant : "neutral", conf: e.confidence, sad: e.scores?.sad ?? 0 });
    }
    while (this.samples.length && now - this.samples[0]!.t > 60000) this.samples.shift();
  }

  /** Share of the last `ms` each label was shown (0..1), and the average "sad" score. */
  summary(ms: number, now = Date.now()): { share: Record<string, number>; sadAvg: number; n: number } {
    const recent = this.samples.filter((s) => now - s.t <= ms);
    const share: Record<string, number> = {};
    for (const s of recent) share[s.label] = (share[s.label] ?? 0) + 1 / recent.length;
    const sadAvg = recent.length ? recent.reduce((a, s) => a + s.sad, 0) / recent.length : 0;
    return { share, sadAvg, n: recent.length };
  }
}

const SHOWN: Record<string, string> = {
  neutral: "relaxed", smiling: "smiling", laughing: "laughing", surprised: "surprised",
  frowning: "tense or upset (frowning)", sad: "sad or low", fear: "worried", disgust: "put off",
  contempt: "unconvinced",
};

// Body language and eye movement, as plain words.
const SIGNAL_TEXT: Record<string, string> = {
  look_away: "looked away (thinking, or distracted?)", look_down: "looked down for a while",
  eye_contact: "looked back at you", eyebrow_flash: "a quick eyebrow flash (a friendly hello)",
  wink: "winked", nod: "nodded (yes)", head_shake: "shook their head (no)",
  handshake: "reached out a hand to shake yours", namaste: "greeted you with a namaste", wave: "waved at you",
  thumbs_up: "gave a thumbs up", thumbs_down: "gave a thumbs down", hands_up: "threw their hands up",
  clap: "clapped", hands_on_face: "put their hands over their face", hands_on_head: "put their hands on their head",
  arms_crossed: "crossed their arms", slump: "slumped, looking tired", hand_on_chin: "put a hand to their chin (thinking)",
  lean_in: "leaned in", lean_back: "leaned back",
  voice_laughing: "laughed out loud", voice_soft: "spoke softly", voice_agitated: "sounded tense",
  eating: "seems to be eating or drinking", phone_call: "seems to be on the phone",
  talking_to_someone: "turned away and talked to someone else in the room (not to you)", yawn: "yawned",
  flying_kiss: "blew you a flying kiss", dancing: "is dancing (you are dancing along)",
};
const EXPRESSIONS = new Set(Object.keys(SHOWN));
// Changes worth noticing out loud in the moment.
const CHANGE_WORTHY = new Set(["surprised", "sad", "fear", "frowning", "laughing", "disgust"]);

export interface BriefInput {
  expression: (ExpressionSample & { scores?: Record<string, number> }) | null | undefined;
  voice: { dominant: string; confidence: number; speaking?: boolean } | null;
  ai: { dominant: string; intensity: number } | null;
  timeline: { source: string; label: string; t: number }[];
  history: ExpressionHistory;
}

/** The brief for the next reply (a handful of short lines). */
export function emotionalBrief({ expression: e, voice, ai, timeline, history }: BriefInput): string {
  const now = Date.now();
  const lines: string[] = [];
  const seen = e && e.confidence >= 0.35;
  const nowLabel = seen ? e!.dominant : null;
  lines.push(seen ? `Their face right now: ${SHOWN[e!.dominant] ?? e!.dominant} (confidence ${e!.confidence.toFixed(2)})`
    : "Their face right now: not clearly visible");

  const last20 = history.summary(20000, now);
  const lead = Object.entries(last20.share)
    .filter(([k, v]) => k !== "neutral" && v >= 0.25)
    .sort((a, b) => b[1] - a[1])[0];
  if (lead && last20.n >= 8) lines.push(`Over the last 20 seconds their face mostly looked ${SHOWN[lead[0]] ?? lead[0]} (${Math.round(lead[1] * 100)}% of the time)`);

  // How their face changed over the last few minutes (oldest first), for continuity.
  const moods = timeline
    .filter((t) => t.source === "user" && now - t.t < 180000 && EXPRESSIONS.has(t.label))
    .reverse()
    .map((t) => ({ label: t.label, ago: Math.round((now - t.t) / 1000) }));
  const trail = moods.filter((m, i) => i === 0 || m.label !== moods[i - 1]!.label).slice(-5);
  if (trail.length > 1) lines.push(`How their face changed recently: ${trail.map((m) => `${SHOWN[m.label] ?? m.label} (${m.ago} s ago)`).join(" → ")}`);
  // A sudden change in the last few seconds (smiling → sad, relaxed → surprised): what a
  // friend notices first. It must still show now, or it was only a flicker.
  const last = trail[trail.length - 1];
  const prev = trail[trail.length - 2];
  const suddenChange = last && prev && last.ago <= 8 && last.label === nowLabel && last.label !== "neutral"
    && last.label !== prev.label && CHANGE_WORTHY.has(last.label) ? { from: prev.label, to: last.label, ago: last.ago } : null;
  if (suddenChange) lines.push(`Changed just now: their face went from ${SHOWN[suddenChange.from] ?? suddenChange.from} to ${SHOWN[suddenChange.to] ?? suddenChange.to} ${suddenChange.ago} s ago`);

  const tone = voice && voice.dominant !== "silent" && voice.confidence >= 0.4 ? voice.dominant : null;
  if (tone) lines.push(`Their tone of voice: ${tone === "agitated" ? "tense or raised" : tone === "soft" ? "soft and low" : tone}`);

  const body = timeline
    .filter((t) => t.source === "user" && now - t.t < 15000 && !EXPRESSIONS.has(t.label))
    .map((t) => SIGNAL_TEXT[t.label] ?? t.label.replace(/_/g, " "));
  const uniqueBody = [...new Set(body)].slice(0, 4);
  if (uniqueBody.length) lines.push(`Their body language just now: ${uniqueBody.join(", ")}`);
  if (ai) lines.push(`Your own (simulated) feeling: ${ai.dominant} (intensity ${ai.intensity.toFixed(2)})`);

  // ---- how a caring friend would respond now
  const share = (k: string) => last20.share[k] ?? 0;
  const sad = nowLabel === "sad" || share("sad") >= 0.3 || (last20.sadAvg >= 0.2 && share("sad") >= 0.12) || tone === "soft";
  const upset = nowLabel === "frowning" || share("frowning") >= 0.35 || tone === "agitated";
  const laughing = nowLabel === "laughing" || tone === "laughing" || share("laughing") >= 0.3;
  const wasLow = trail.slice(0, -1).some((m) => m.label === "sad" || m.label === "frowning");
  let guide: string;
  if (laughing) {
    guide = "They are laughing. Laugh along briefly and naturally, then ask what's so funny, or whether there's some good news.";
  } else if (nowLabel === "smiling" && wasLow) {
    guide = "A little while ago they looked low, and now they smile: notice it warmly (\"that's a nice smile, feeling a bit better?\").";
  } else if (sad) {
    guide = "They look a little sad or low. Lead with warmth: say gently that they seem a bit down, then softly ask what happened, "
      + "or whether they'd like to talk or need any help. Comfort before advice, in a soft, slower voice. "
      + "If you already asked in your last reply, don't ask again; just stay gentle and supportive. If they say they're fine, accept it kindly.";
  } else if (upset) {
    guide = "They look or sound tense or upset. Stay calm, kind and non-defensive; gently ask what's bothering them and offer to help.";
  } else if (nowLabel === "fear") {
    guide = "They look worried. Reassure them softly and ask what's on their mind.";
  } else if (nowLabel === "smiling") {
    guide = "They are smiling. Let your warmth and a smile come through; if it fits, ask what's made them happy.";
  } else if (nowLabel === "surprised") {
    guide = "They look surprised. React with lively curiosity (\"Whoa, what happened?\").";
  } else {
    guide = "No strong feeling is showing. Just talk naturally and kindly.";
  }
  if (suddenChange) {
    guide = `Their expression changed suddenly a moment ago (from ${SHOWN[suddenChange.from] ?? suddenChange.from} to ${SHOWN[suddenChange.to] ?? suddenChange.to}). `
      + "Notice it the way a friend would, in a few natural words, and connect it to what was just said if it fits "
      + "(did something surprise, amuse or upset them?), e.g. \"Oh, you suddenly look a bit sad, what happened?\". " + guide;
  }
  const recently = (label: string, ms: number) => timeline.some((t) => t.source === "user" && t.label === label && now - t.t < ms);
  if (recently("talking_to_someone", 20000)) guide += " They were just talking to someone else in the room: don't answer what they said to that person; continue naturally, or softly ask if everything's okay.";
  if (recently("phone_call", 30000)) guide += " They may be on the phone: keep it very short and don't talk over them.";
  if (recently("eating", 120000)) guide += " They seem to be eating: keep it relaxed (a friendly word about the food fits).";
  if (recently("dancing", 10000)) guide += " They are dancing and you are already dancing along with them: cheer them on, keep it fun and short (don't call perform for a dance).";
  if (recently("yawn", 30000)) guide += " They just yawned: they may be tired, so be gentle and maybe suggest some rest.";
  if (uniqueBody.length) guide += " Respond to their body language naturally too (a wave or namaste deserves a warm greeting back, a handshake a happy \"nice to meet you\", a nod is a yes, a head shake is a no).";
  lines.push(`How to respond now: answer what they said first, and let this shape your tone and words. ${guide}`);
  return lines.join("\n");
}
