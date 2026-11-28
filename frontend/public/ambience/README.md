# Stage ambience

- `studio-bg.webm` / `.mp4`: the softly lit, out-of-focus studio behind the AI human. A 12 s
  seamless loop built in **EffectCraft** (gradient room, window and lamp glows, drifting bokeh
  lights, vignette), rendered as PNG frames and encoded with ffmpeg (VP9 / H.264).
- `ambience.webm` / `.m4a`: a quiet room ambience, a 32 s seamless loop composed in
  **SoundCraft** (subtractive synth, triangle + sine, soft Cmaj9 / Am9 / Fmaj9 / Gsus pad
  through room reverb) over a faint, periodic room tone. Played gaplessly with Web Audio,
  ducked while the AI speaks, toggled with "Ambience on/off".
