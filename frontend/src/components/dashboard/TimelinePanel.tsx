"use client";

import type { TimelineEventMsg } from "@/lib/protocol";

const SOURCE_LABEL = { user: "You", ai: "AI", system: "System" } as const;

const time = (t: number) =>
  new Date(t).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });

export function TimelinePanel({ events }: { events: TimelineEventMsg[] }) {
  return (
    <section className="panel">
      <header className="panel-header">
        <h2>Interaction timeline</h2>
        <span className="pill pill-muted">{events.length} events</span>
      </header>
      {events.length === 0 ? (
        <p className="muted small">Expression changes and the AI&apos;s reactions will appear here.</p>
      ) : (
        <ol className="timeline">
          {events.map((e, i) => (
            <li key={`${e.t}-${i}`} className={`tl-${e.source}`}>
              <span className="tl-time mono-inline">{time(e.t)}</span>
              <span className="tl-source">{SOURCE_LABEL[e.source]}</span>
              <span className="tl-text">
                {e.text}
                {e.confidence != null && <span className="muted"> · {Math.round(e.confidence * 100)}%</span>}
              </span>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}
