const ITEMS = [
  { phase: "1", title: "Webcam & face landmarks", body: "Off-thread MediaPipe, One Euro filtering, signal quality.", done: true },
  { phase: "2a", title: "Facial expression estimates", body: "Smile, laugh, surprise, frown and sad cues, on a personal baseline.", done: true },
  { phase: "3", title: "AI emotional state", body: "Seven emotions with inertia, mood and hysteresis.", done: true },
  { phase: "4", title: "Animated android face", body: "Human-like eyes, brows, lips and ears; gaze follows you; voice and lip sync.", done: true },
  { phase: "4b", title: "Body language", body: "Detects waves, nods, head shakes and hand signs, and answers with gestures.", done: true },
  { phase: "2b", title: "Voice tone", body: "Microphone: raised, soft or laughing voice, fused with your face.", done: true },
  { phase: "5", title: "Conversation", body: "Speech-to-text, emotion-aware LLM replies, a voice with lip sync.", done: false },
];

export function RoadmapPanel() {
  return (
    <section className="panel">
      <header className="panel-header">
        <h2>Build progress</h2>
      </header>
      <ol className="roadmap">
        {ITEMS.map((u) => (
          <li key={u.phase} className={u.done ? "done" : ""}>
            <span className="roadmap-phase">{u.done ? "✓" : `P${u.phase}`}</span>
            <div>
              <strong>{u.title}</strong>
              <p className="muted small">{u.body}</p>
            </div>
          </li>
        ))}
      </ol>
    </section>
  );
}
