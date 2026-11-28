interface MeterProps {
  label: string;
  value: number; // 0..1
  display?: string;
  tone?: "accent" | "good" | "warn";
}

export function Meter({ label, value, display, tone = "accent" }: MeterProps) {
  const pct = Math.round(Math.max(0, Math.min(1, value)) * 100);
  return (
    <div className="meter" role="meter" aria-label={label} aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
      <span className="meter-label">{label}</span>
      <span className="meter-track">
        <span className={`meter-fill tone-${tone}`} style={{ width: `${pct}%` }} />
      </span>
      <span className="meter-value">{display ?? `${pct}%`}</span>
    </div>
  );
}

/** Centre-zero bar for signed values such as head angles. */
export function SignedMeter({ label, value, range }: { label: string; value: number; range: number }) {
  const v = Math.max(-1, Math.min(1, value / range));
  const left = v < 0 ? 50 + v * 50 : 50;
  const width = Math.abs(v) * 50;
  return (
    <div className="meter">
      <span className="meter-label">{label}</span>
      <span className="meter-track signed">
        <span className="meter-zero" />
        <span className="meter-fill tone-accent" style={{ left: `${left}%`, width: `${width}%` }} />
      </span>
      <span className="meter-value">{value.toFixed(1)}°</span>
    </div>
  );
}
