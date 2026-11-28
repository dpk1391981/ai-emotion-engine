"use client";

import type { TrackedFace } from "@/lib/perception/faceTracker";
import type { UserExpression, VisionStatusMsg } from "@/lib/protocol";
import { Meter, SignedMeter } from "./Meter";

const ISSUE_TEXT: Record<string, string> = {
  no_face: "No face detected",
  head_turned: "Head turned away. Readings are less reliable",
  face_too_small: "Face is small in frame. Move closer",
  face_at_edge: "Face is near the edge of the frame",
  unstable_tracking: "Tracking is unstable (check the lighting)",
  no_head_pose: "Head pose unavailable",
  no_blendshapes: "Facial-movement signals unavailable",
};

export const EXPRESSION_LABEL: Record<UserExpression, string> = {
  neutral: "Neutral",
  smiling: "Happy",
  laughing: "Laughing",
  surprised: "Surprised",
  sad: "Sad",
  frowning: "Angry",
  fear: "Fearful",
  disgust: "Disgusted",
  contempt: "Contempt",
};

const HEADLINE: Record<UserExpression, string> = {
  neutral: "Neutral expression",
  smiling: "Appears to be smiling",
  laughing: "Appears to be laughing",
  surprised: "Looks surprised",
  sad: "Looks sad",
  frowning: "Looks angry or upset",
  fear: "Looks fearful or worried",
  disgust: "Looks disgusted",
  contempt: "Looks contemptuous (a smirk)",
};

const EXPRESSION_ORDER: Exclude<UserExpression, "neutral">[] = [
  "smiling", "laughing", "surprised", "sad", "frowning", "fear", "disgust", "contempt",
];

const CNN_LABEL: Record<string, string> = {
  anger: "anger", contempt: "contempt", disgust: "disgust", fear: "fear",
  happiness: "happiness", neutral: "neutral", sadness: "sadness", surprise: "surprise",
};

/** Turns camelCase ARKit names into readable labels: "mouthSmileLeft" becomes "mouth smile L". */
const prettify = (name: string) =>
  name
    .replace(/([A-Z])/g, " $1")
    .replace(/ Left$/, " L")
    .replace(/ Right$/, " R")
    .toLowerCase();

interface Props {
  face: TrackedFace | null;
  vision: VisionStatusMsg | null;
  live: boolean;
  onCalibrate: () => void;
  onTeach: () => void;
}

export function FaceSignalsPanel({ face, vision, live, onCalibrate, onTeach }: Props) {
  const expr = vision?.expression;
  const top = face?.present
    ? Object.entries(face.blendshapes)
        .filter(([k]) => !k.startsWith("eyeLook"))
        .sort((a, b) => b[1] - a[1])
        .slice(0, 8)
    : [];

  return (
    <section className="panel">
      <header className="panel-header">
        <h2>Your expression</h2>
        <span className={`pill ${face?.present ? "pill-good" : "pill-muted"}`}>
          {!live ? "camera off" : face?.present ? "face tracked" : "searching…"}
        </span>
      </header>

      <div className="subsection">
        {expr ? (
          <>
            <div className="expression-headline">
              <span className="expression-label">{HEADLINE[expr.dominant]}</span>
              <span className="muted small">{Math.round(expr.confidence * 100)}% confidence</span>
            </div>
            <div className="model-line">
              <span className={`pill ${expr.model === "cnn+facs" ? "pill-good" : "pill-muted"}`}
                    title="EfficientNet-B0 CNN (HSEmotion, trained on AffectNet) fused with FACS facial-movement rules">
                {expr.model === "cnn+facs" ? "Deep-learning CNN + FACS" : "FACS movement rules"}
              </span>
              {expr.cnn && (
                <span className="muted small">
                  CNN reads:{" "}
                  {Object.entries(expr.cnn)
                    .sort((a, b) => b[1] - a[1])
                    .slice(0, 2)
                    .map(([k, v]) => `${CNN_LABEL[k] ?? k} ${Math.round(v * 100)}%`)
                    .join(", ")}
                </span>
              )}
            </div>
            {EXPRESSION_ORDER.map((k) => (
              <Meter key={k} label={EXPRESSION_LABEL[k]} value={expr.scores[k] ?? 0} />
            ))}
            <div className="calibrate-row">
              <button className="btn btn-primary" onClick={onTeach} title="About 45 seconds: show a few expressions on cue">
                Teach Arjun my face
              </button>
              <button className="btn btn-ghost" onClick={onCalibrate} title="Hold a relaxed, neutral face, then click">
                Quick: neutral only
              </button>
            </div>
            <p className="muted small">Best accuracy: teach it your face once (45 s). It also learns your resting face automatically.</p>
          </>
        ) : (
          <p className="muted small">{live ? "Looking for your face…" : "Start the camera to begin."}</p>
        )}
        <p className="disclaimer">
          These are estimates of visible facial movement, not readings of how you actually feel.
        </p>
      </div>

      <div className="subsection">
        <h3>Signal quality</h3>
        {vision ? (
          <>
            <Meter label="Reliability" value={vision.quality} tone={vision.quality > 0.7 ? "good" : "warn"} />
            {vision.issues.length > 0 && (
              <ul className="issues">
                {vision.issues.map((i) => (
                  <li key={i}>{ISSUE_TEXT[i] ?? i}</li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="muted small">—</p>
        )}
      </div>

      <details className="subsection">
        <summary>Head pose &amp; raw facial movements</summary>
        <SignedMeter label="Yaw" value={face?.headPose?.yaw ?? 0} range={45} />
        <SignedMeter label="Pitch" value={face?.headPose?.pitch ?? 0} range={35} />
        <SignedMeter label="Roll" value={face?.headPose?.roll ?? 0} range={45} />
        {top.map(([name, v]) => (
          <Meter key={name} label={prettify(name)} value={v} />
        ))}
      </details>
    </section>
  );
}
