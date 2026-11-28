// Phone access: an HTTPS front door on your Wi-Fi for the dashboard and the engine.
//
//   phone ──https──► this proxy (0.0.0.0:AEE_LAN_PORT) ──► dashboard  127.0.0.1:FRONTEND_PORT
//                                                     └──► engine     127.0.0.1:BACKEND_PORT  (/ws, /api)
//
// - HTTPS, because phones only allow the camera and microphone on secure pages. The
//   certificate is self-signed, so the phone warns once ("not private"): tap Advanced → Proceed.
// - An access key: only people with the link (it carries ?key=…) get in. The first visit
//   stores it in a cookie. Anyone else on the network gets "403".
// - Nothing else listens on the network: the dashboard and engine stay on 127.0.0.1.
// No dependencies: Node's own https/http/net.
import https from "node:https";
import http from "node:http";
import fs from "node:fs";
import crypto from "node:crypto";

const PORT = Number(process.env.AEE_LAN_PORT || 3443);
const FE = Number(process.env.AEE_FRONTEND_PORT || 3000);
const BE = Number(process.env.AEE_BACKEND_PORT || 8000);
const KEY = process.env.AEE_LAN_KEY || "";
const CERT_DIR = process.env.AEE_LAN_CERT_DIR;
if (!KEY || !CERT_DIR) {
  console.error("AEE_LAN_KEY and AEE_LAN_CERT_DIR are required");
  process.exit(1);
}

const safeEq = (a, b) => a.length === b.length && crypto.timingSafeEqual(Buffer.from(a), Buffer.from(b));
const cookieKey = (req) => /(?:^|;\s*)aee_lan=([A-Za-z0-9_-]+)/.exec(req.headers.cookie || "")?.[1] || "";
const allowed = (req) => safeEq(cookieKey(req), KEY);
const upstream = (url) => (url.startsWith("/ws/") || url.startsWith("/api/") ? BE : FE);

function headersFor(req, port) {
  const h = { ...req.headers, host: `127.0.0.1:${port}` };
  // The engine only accepts the dashboard's own origin; the key check above already
  // decided this request is allowed.
  if (h.origin) h.origin = `http://localhost:${FE}`;
  delete h.cookie;
  return h;
}

const server = https.createServer(
  { key: fs.readFileSync(`${CERT_DIR}/key.pem`), cert: fs.readFileSync(`${CERT_DIR}/cert.pem`) },
  (req, res) => {
    const u = new URL(req.url || "/", "https://x");
    const given = u.searchParams.get("key");
    if (given !== null) {
      if (!safeEq(given, KEY)) return deny(res);
      u.searchParams.delete("key");
      res.writeHead(302, {
        "Set-Cookie": `aee_lan=${KEY}; Path=/; Secure; HttpOnly; SameSite=Strict; Max-Age=2592000`,
        Location: u.pathname + (u.search || ""),
      });
      return res.end();
    }
    if (!allowed(req)) return deny(res);
    const port = upstream(req.url || "/");
    const p = http.request({ host: "127.0.0.1", port, method: req.method, path: req.url, headers: headersFor(req, port) }, (r) => {
      res.writeHead(r.statusCode || 502, r.headers);
      r.pipe(res);
    });
    p.on("error", () => { if (!res.headersSent) res.writeHead(502); res.end("AEE is starting or stopped."); });
    req.pipe(p);
  },
);

server.on("upgrade", (req, socket, head) => {
  if (!allowed(req)) return socket.destroy();
  const port = upstream(req.url || "/");
  const p = http.request({ host: "127.0.0.1", port, method: req.method, path: req.url, headers: headersFor(req, port) });
  p.on("upgrade", (r, up, upHead) => {
    const lines = [`HTTP/1.1 ${r.statusCode} ${r.statusMessage}`];
    for (let i = 0; i < r.rawHeaders.length; i += 2) lines.push(`${r.rawHeaders[i]}: ${r.rawHeaders[i + 1]}`);
    socket.write(lines.join("\r\n") + "\r\n\r\n");
    if (upHead?.length) socket.write(upHead);
    if (head?.length) up.write(head);
    up.pipe(socket).pipe(up);
    up.on("error", () => socket.destroy());
    socket.on("error", () => up.destroy());
  });
  p.on("response", (r) => { socket.end(`HTTP/1.1 ${r.statusCode} ${r.statusMessage}\r\n\r\n`); });
  p.on("error", () => socket.destroy());
  p.end();
});

function deny(res) {
  res.writeHead(403, { "Content-Type": "text/plain; charset=utf-8" });
  res.end("This AEE dashboard needs its access link (with ?key=…). Ask the person running it.");
}

server.listen(PORT, "0.0.0.0", () => console.log(`LAN proxy on https://0.0.0.0:${PORT}`));
