#!/usr/bin/env bash
# Artificial Emotion Engine: one-command start.
#
#   ./start.sh          install what is missing, build, start backend + frontend in background
#   ./stop.sh           stop everything
#
# Optional environment variables:
#   AEE_BACKEND_PORT=8000  AEE_FRONTEND_PORT=3000
#   AEE_DEV=1         run the frontend in hot-reload dev mode instead of the optimized build
#   AEE_NO_BROWSER=1  don't open a browser tab
#   AEE_LAN=1         also serve it to phones on your Wi-Fi (HTTPS + access key, port AEE_LAN_PORT=3443)
#   AEE_LAN_KEY=…     choose the phone access key yourself (8-64 letters/digits/-/_); it is remembered
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND="$ROOT/backend"
FRONTEND="$ROOT/frontend"
RUN="$ROOT/.run"
BACKEND_PORT="${AEE_BACKEND_PORT:-8000}"
FRONTEND_PORT="${AEE_FRONTEND_PORT:-3000}"
APP_URL="http://localhost:$FRONTEND_PORT"
WS_URL="ws://127.0.0.1:$BACKEND_PORT/ws/session"

c_ok=$'\e[32m'; c_warn=$'\e[33m'; c_err=$'\e[31m'; c_dim=$'\e[2m'; c_off=$'\e[0m'
step() { echo "${c_dim}›${c_off} $*"; }
ok()   { echo "${c_ok}✓${c_off} $*"; }
die()  { echo "${c_err}✗ $*${c_off}" >&2; exit 1; }

mkdir -p "$RUN"

is_running() { [[ -f "$RUN/$1.pid" ]] && kill -0 "$(cat "$RUN/$1.pid")" 2>/dev/null; }

if is_running backend && is_running frontend; then
  ok "AEE is already running → $APP_URL   (stop it with ./stop.sh)"
  exit 0
fi
# A half-running state (one process crashed): clean up before starting fresh.
"$ROOT/stop.sh" --quiet || true

# ------------------------------------------------------------------ prerequisites
command -v python3 >/dev/null || die "python3 not found. Install Python 3.10 or newer."
command -v node >/dev/null    || die "node not found. Install Node.js 20 LTS (https://nodejs.org)."
command -v npm >/dev/null     || die "npm not found. Install Node.js 20 LTS."
python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' \
  || die "Python 3.10 or newer is required (found $(python3 --version))."
node -e 'const [a,b]=process.versions.node.split(".").map(Number); process.exit(a>18||(a===18&&b>=18)?0:1)' \
  || die "Node.js 18.18 or newer is required (found $(node --version))."

port_free() { python3 -c "import socket,sys; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); sys.exit(s.connect_ex(('127.0.0.1', $1)) == 0)"; }
port_free "$BACKEND_PORT"  || die "Port $BACKEND_PORT is in use. Free it, or set AEE_BACKEND_PORT=<port>."
port_free "$FRONTEND_PORT" || die "Port $FRONTEND_PORT is in use. Free it, or set AEE_FRONTEND_PORT=<port>."

# ------------------------------------------------------------------ backend setup
if [[ ! -x "$BACKEND/.venv/bin/python" ]]; then
  step "Creating Python environment…"
  python3 -m venv "$BACKEND/.venv" || die "python3 -m venv failed. On Debian/Ubuntu: sudo apt install python3-venv"
fi
if [[ ! -f "$BACKEND/.venv/.installed" || "$BACKEND/requirements.txt" -nt "$BACKEND/.venv/.installed" ]]; then
  step "Installing backend dependencies…"
  "$BACKEND/.venv/bin/pip" install -q --upgrade pip >/dev/null
  "$BACKEND/.venv/bin/pip" install -q -r "$BACKEND/requirements.txt" || die "Backend dependency install failed."
  touch "$BACKEND/.venv/.installed"
fi
CNN_MODEL="$BACKEND/models/enet_b0_8_va_mtl.onnx"
if [[ ! -s "$CNN_MODEL" ]]; then
  step "Downloading the facial emotion CNN (16 MB)…"
  mkdir -p "$BACKEND/models"
  if curl -fsSL --retry 3 -o "$CNN_MODEL.part" \
      "https://github.com/HSE-asavchenko/face-emotion-recognition/raw/main/models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx"; then
    mv "$CNN_MODEL.part" "$CNN_MODEL"
  else
    rm -f "$CNN_MODEL.part"
    echo "${c_warn}!${c_off} Emotion CNN download failed: faces use movement rules only. Run ./start.sh again later."
  fi
fi
PARTNER_MODEL="$BACKEND/models/enet_b0_8_best_vgaf.onnx"
if [[ -s "$CNN_MODEL" && ! -s "$PARTNER_MODEL" ]]; then
  step "Downloading the second emotion CNN (16 MB, makes expressions more accurate)…"
  if curl -fsSL --retry 3 -o "$PARTNER_MODEL.part" \
      "https://github.com/HSE-asavchenko/face-emotion-recognition/raw/main/models/affectnet_emotions/onnx/enet_b0_8_best_vgaf.onnx"; then
    mv "$PARTNER_MODEL.part" "$PARTNER_MODEL"
  else
    rm -f "$PARTNER_MODEL.part"
    echo "${c_warn}!${c_off} Second emotion CNN download failed: using one CNN. Run ./start.sh again later."
  fi
fi
ok "Backend ready"
if grep -qE '^[[:space:]]*AEE_OPENAI_API_KEY[[:space:]]*=[[:space:]]*[^[:space:]]+' backend/.env 2>/dev/null && ! grep -qE '^[[:space:]]*AEE_TTS_PROVIDER[[:space:]]*=[[:space:]]*(espeak-ng|none)' backend/.env; then
  ok "Voice ready (natural OpenAI voice with emotion; espeak-ng as backup)"
elif command -v espeak-ng >/dev/null; then
  ok "Voice ready (espeak-ng)"
else
  echo "${c_warn}!${c_off} Voice is off: install it with  sudo apt install espeak-ng  (1 MB), then restart"
fi

# ------------------------------------------------------------------ frontend setup
cd "$FRONTEND"
if [[ ! -f node_modules/.installed || package.json -nt node_modules/.installed || package-lock.json -nt node_modules/.installed ]]; then
  step "Installing frontend dependencies (first run takes a minute)…"
  if [[ -f package-lock.json ]]; then npm ci --no-audit --no-fund --loglevel=error; else npm install --no-audit --no-fund --loglevel=error; fi \
    || die "Frontend dependency install failed."
  touch node_modules/.installed
fi
if [[ ! -s public/mediapipe/face_landmarker.task || ! -s public/mediapipe/gesture_recognizer.task || ! -s public/mediapipe/pose_landmarker_lite.task || ! -s public/avatars/aee-avatar.vrm || ! -s public/avatars/aee-man.glb || ! -s public/avatars/aee-man-indian.glb || ! -s public/avatars/aee-man-gentleman.glb || ! -s public/avatars/aee-man-young.glb || ! -d public/mediapipe/wasm ]]; then
  step "Fetching vision models…"
  npm run --silent setup:mediapipe
  [[ -s public/mediapipe/face_landmarker.task && -s public/mediapipe/gesture_recognizer.task ]] \
    || die "Model download failed. Check your internet connection and run ./start.sh again."
fi

# The backend URL is compiled into the frontend, so keep .env.local in sync with the port.
desired_env="NEXT_PUBLIC_AEE_WS_URL=$WS_URL"
if [[ ! -f .env.local ]] || ! grep -qxF "$desired_env" .env.local; then
  { grep -v '^NEXT_PUBLIC_AEE_WS_URL=' .env.local 2>/dev/null || true; echo "$desired_env"; } > .env.local.tmp
  mv .env.local.tmp .env.local
fi

if [[ "${AEE_DEV:-0}" != "1" ]]; then
  needs_build=0
  if [[ ! -f .next/BUILD_ID ]]; then
    needs_build=1
  elif [[ -n "$(find src public/mediapipe package.json next.config.mjs tsconfig.json .env.local -newer .next/BUILD_ID -print -quit 2>/dev/null)" ]]; then
    needs_build=1
  fi
  if (( needs_build )); then
    step "Building optimized frontend…"
    npm run --silent build > "$RUN/build.log" 2>&1 || { tail -30 "$RUN/build.log"; die "Frontend build failed (full log: .run/build.log)."; }
  fi
fi
ok "Frontend ready"

# ------------------------------------------------------------------ launch
ORIGINS="[\"http://localhost:$FRONTEND_PORT\",\"http://127.0.0.1:$FRONTEND_PORT\"]"

step "Starting engine backend on 127.0.0.1:$BACKEND_PORT…"
# Diagnostic trace of the face pipeline (numbers only, one file per session in .run/traces/):
# AEE_TRACE=1 turns it on and it stays on for later runs; AEE_TRACE=0 turns it off.
mkdir -p "$RUN"
if [[ "${AEE_TRACE:-}" == "1" ]]; then touch "$RUN/trace.on"; elif [[ "${AEE_TRACE:-}" == "0" ]]; then rm -f "$RUN/trace.on"; fi
# Keep the previous run's logs: a restart must not wipe the last session's diagnostics.
for f in backend frontend; do if [[ -s "$RUN/$f.log" ]]; then mv -f "$RUN/$f.log" "$RUN/$f.prev.log"; fi; done
(
  cd "$BACKEND"
  if [[ -f "$RUN/trace.on" ]]; then export AEE_TRACE_DIR="$RUN/traces"; fi
  AEE_ALLOWED_ORIGINS="$ORIGINS" AEE_ENV=production exec setsid \
    .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port "$BACKEND_PORT" --no-access-log
) > "$RUN/backend.log" 2>&1 < /dev/null &
echo $! > "$RUN/backend.pid"

step "Starting dashboard on port $FRONTEND_PORT…"
if [[ "${AEE_DEV:-0}" == "1" ]]; then FE_CMD=(npx next dev -H 127.0.0.1 -p "$FRONTEND_PORT"); else FE_CMD=(npx next start -H 127.0.0.1 -p "$FRONTEND_PORT"); fi
( cd "$FRONTEND" && exec setsid "${FE_CMD[@]}" ) > "$RUN/frontend.log" 2>&1 < /dev/null &
echo $! > "$RUN/frontend.pid"

wait_for() { # name url seconds
  local name=$1 url=$2 secs=$3
  for ((i = 0; i < secs * 4; i++)); do
    curl -fsS -o /dev/null --max-time 2 "$url" 2>/dev/null && return 0
    is_running "$name" || break
    sleep 0.25
  done
  echo "${c_err}✗ $name did not start. Last log lines:${c_off}" >&2
  tail -20 "$RUN/$name.log" >&2
  "$ROOT/stop.sh" --quiet || true
  exit 1
}
wait_for backend "http://127.0.0.1:$BACKEND_PORT/api/health" 30
wait_for frontend "http://127.0.0.1:$FRONTEND_PORT/" 90

# Which conversation model is active, and can the engine reach it?
conv=""
for _ in 1 2 3 4 5 6 7 8; do
  conv="$(curl -fsS --max-time 2 "http://127.0.0.1:$BACKEND_PORT/api/health" 2>/dev/null | python3 -c \
    'import json,sys; c=json.load(sys.stdin)["conversation"]; print(c["llm"], c["llm_model"], c.get("llm_reachable"))' 2>/dev/null || true)"
  [[ "$conv" == *" None" ]] && sleep 0.5 || break
done
case "$conv" in
  offline*) echo "${c_warn}!${c_off} Conversation: offline mode (simple replies). For natural chat, add AEE_OPENAI_API_KEY to backend/.env" ;;
  *" False") echo "${c_warn}!${c_off} Conversation: can't reach the language model ($(echo "$conv" | cut -d' ' -f2)). Replies stay in offline mode until it runs."
             echo "  ${c_dim}Local model: install Ollama (https://ollama.com), then run: ollama pull $(echo "$conv" | cut -d' ' -f2)${c_off}" ;;
  "") ;;
  *) ok "Conversation: $(echo "$conv" | cut -d' ' -f1-2 | sed 's/ / · /')" ;;
esac

# ------------------------------------------------------------------ phone access (opt-in)
if [[ "${AEE_LAN:-0}" == "1" ]]; then
  LAN_PORT="${AEE_LAN_PORT:-3443}"
  LAN_DIR="$RUN/lan"
  mkdir -p "$LAN_DIR"; chmod 700 "$LAN_DIR"
  IPS="$(hostname -I 2>/dev/null | tr ' ' '\n' | grep -E '^(10|192\.168|172\.(1[6-9]|2[0-9]|3[01]))\.' | grep -v '^172\.17\.' || true)"
  # A self-signed certificate for this computer's Wi-Fi addresses (remade when they change).
  SAN="DNS:localhost,IP:127.0.0.1$(for ip in $IPS; do printf ',IP:%s' "$ip"; done)"
  if [[ ! -s "$LAN_DIR/cert.pem" || "$(cat "$LAN_DIR/san" 2>/dev/null)" != "$SAN" ]]; then
    openssl req -x509 -newkey rsa:2048 -nodes -days 825 -subj "/CN=AEE local" \
      -addext "subjectAltName=$SAN" -keyout "$LAN_DIR/key.pem" -out "$LAN_DIR/cert.pem" >/dev/null 2>&1 \
      || die "Could not create the HTTPS certificate (is openssl installed?)"
    echo "$SAN" > "$LAN_DIR/san"
  fi
  # The access key: your own (AEE_LAN_KEY=… ./start.sh), or a random one made once and kept
  # in .run/lan/key, so the phone's saved link keeps working across restarts.
  if [[ -n "${AEE_LAN_KEY:-}" ]]; then
    [[ "$AEE_LAN_KEY" =~ ^[A-Za-z0-9_-]{8,64}$ ]] \
      || die "AEE_LAN_KEY must be 8-64 characters: letters, digits, - or _ (no spaces)."
    printf '%s' "$AEE_LAN_KEY" > "$LAN_DIR/key"
  fi
  [[ -s "$LAN_DIR/key" ]] || { head -c 18 /dev/urandom | base64 | tr '+/' '-_' | tr -d '=' > "$LAN_DIR/key"; }
  chmod 600 "$LAN_DIR"/*
  LAN_KEY="$(cat "$LAN_DIR/key")"
  ( cd "$FRONTEND" && AEE_LAN_PORT="$LAN_PORT" AEE_FRONTEND_PORT="$FRONTEND_PORT" AEE_BACKEND_PORT="$BACKEND_PORT" \
      AEE_LAN_KEY="$LAN_KEY" AEE_LAN_CERT_DIR="$LAN_DIR" exec setsid node scripts/lan-proxy.mjs ) \
    > "$RUN/lanproxy.log" 2>&1 < /dev/null &
  echo $! > "$RUN/lanproxy.pid"
  for _ in $(seq 1 20); do curl -ksS -o /dev/null --max-time 1 "https://127.0.0.1:$LAN_PORT/" 2>/dev/null && break; sleep 0.25; done
  echo
  ok "Phone access is on. On a phone on the same Wi-Fi, open:"
  for ip in $IPS; do echo "    ${c_ok}https://$ip:$LAN_PORT/?key=$LAN_KEY${c_off}"; done
  echo "  ${c_dim}The phone warns once that the connection is not private (self-signed): tap Advanced → Proceed.${c_off}"
  echo "  ${c_dim}Keep the link private: it is the access key. Turn off with ./stop.sh && ./start.sh${c_off}"
fi

echo
ok "AEE is running → ${c_ok}$APP_URL${c_off}"
echo "  ${c_dim}Click \"Start camera\" in the dashboard. Stop everything with ./stop.sh${c_off}"
echo "  ${c_dim}Logs: .run/backend.log  .run/frontend.log (previous run: .run/*.prev.log)${c_off}"
if [[ -f "$RUN/trace.on" ]]; then
  echo "  ${c_dim}Diagnostic trace: on (numbers only, .run/traces/). Turn off: AEE_TRACE=0 ./start.sh${c_off}"
fi

if [[ "${AEE_NO_BROWSER:-0}" != "1" && -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] && command -v xdg-open >/dev/null; then
  xdg-open "$APP_URL" >/dev/null 2>&1 &
fi
