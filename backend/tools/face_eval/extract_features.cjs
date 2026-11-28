// MediaPipe face features + the app's face crop for every photo in .run/face_eval/hq/<label>/,
// in headless Chromium, into .run/face_eval/feats.json. Needs Playwright with Chromium:
//   PLAYWRIGHT=/path/to/node_modules/playwright node backend/tools/face_eval/extract_features.cjs
const fs = require("fs"), path = require("path"), http = require("http");
const ROOT = path.resolve(__dirname, "../../..");
const FE = path.join(ROOT, "frontend");
const DATA = path.join(ROOT, ".run", "face_eval");
const { chromium } = require(process.env.PLAYWRIGHT || "playwright");
const routes = {
  "/index.html": path.join(__dirname, "harness.html"),
  "/mp/vision_bundle.mjs": path.join(FE, "node_modules/@mediapipe/tasks-vision/vision_bundle.mjs"),
  "/mp/face_landmarker.task": path.join(FE, "public/mediapipe/face_landmarker.task"),
};
const TYPES = { ".html": "text/html", ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm", ".jpg": "image/jpeg" };
const server = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split("?")[0]);
  let file = routes[u];
  if (!file && u.startsWith("/mp/wasm/")) file = path.join(FE, "public/mediapipe/wasm", path.basename(u));
  if (!file && u.startsWith("/imgs/")) file = path.join(DATA, "hq", path.relative("/imgs", u));
  if (!file || !file.startsWith(ROOT) && !file.startsWith(DATA) || !fs.existsSync(file)) { res.writeHead(404); return res.end(); }
  res.writeHead(200, { "Content-Type": TYPES[path.extname(file)] || "application/octet-stream" });
  fs.createReadStream(file).pipe(res);
});
server.listen(0, "127.0.0.1", async () => {
  const port = server.address().port;
  const b = await chromium.launch(process.env.CHROME ? { executablePath: process.env.CHROME } : {});
  const p = await b.newPage();
  p.on("pageerror", (e) => console.log("PAGEERROR", e.message));
  await p.goto(`http://127.0.0.1:${port}/index.html`);
  await p.evaluate(() => window.ready);
  const out = [];
  for (const cls of fs.readdirSync(path.join(DATA, "hq")).sort()) {
    for (const f of fs.readdirSync(path.join(DATA, "hq", cls)).sort()) {
      const r = await p.evaluate((u) => window.analyze(u), `/imgs/${cls}/${f}`);
      out.push({ cls, file: f, ...(r || { missing: true }) });
    }
    console.log(cls, out.filter((o) => o.cls === cls && !o.missing).length, "faces found");
  }
  fs.writeFileSync(path.join(DATA, "feats.json"), JSON.stringify(out));
  await b.close();
  server.close();
});
