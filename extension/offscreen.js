// Captures tab audio, resamples to 16 kHz, scores a sliding 4 s window once a second.
const MODEL = "https://parag-pawar2004.github.io/voiceguard/model/";
const SR = 16000, WIN = 64000, HOP = 16000;
let session, cfg, ctx, stream, node, ring = new Float32Array(WIN), seen = 0, since = 0, busy = false, ema = null, history = [];
const up = data => chrome.runtime.sendMessage({ to: "background", type: "update", data }).catch(() => {});
const calib = s => 1 / (1 + Math.exp(-(cfg.platt.a * s + cfg.platt.b)));

async function part(url) {                        // model parts stay in Cache Storage after the first download
  const c = await caches.open("voiceguard-" + cfg.version);
  let r = await c.match(url);
  if (!r) { r = await fetch(url); if (!r.ok) throw new Error("model download failed: HTTP " + r.status); await c.put(url, r.clone()); }
  return new Uint8Array(await r.arrayBuffer());
}
async function load() {
  if (session) return;
  cfg = await (await fetch(MODEL + "config.json", { cache: "no-cache" })).json();
  for (const k of await caches.keys()) if (k.startsWith("voiceguard-") && k !== "voiceguard-" + cfg.version) await caches.delete(k);
  const out = new Uint8Array(cfg.web_bytes); let o = 0;
  for (const p of cfg.web_parts) { const b = await part(MODEL + p); out.set(b, o); o += b.length; up({ status: `Loading model ${Math.round(100 * o / cfg.web_bytes)}%` }); }
  ort.env.wasm.wasmPaths = chrome.runtime.getURL("ort/");
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
  session = await ort.InferenceSession.create(out, { executionProviders: ["wasm"] });
}
function push(x) {
  ring.copyWithin(0, x.length); ring.set(x, WIN - x.length); seen += x.length; since += x.length;
  if (since >= HOP && seen >= 2 * SR && !busy) { since = 0; score(); }
}
async function score() {
  busy = true;
  try {
    const n = Math.min(seen, WIN), have = ring.slice(WIN - n), x = new Float32Array(WIN);
    let e = 0; for (const v of have) e += v * v;
    if (Math.sqrt(e / n) < 1e-3) { up({ verdict: "silent", status: "Listening (no speech)" }); return; }
    for (let i = 0; i < WIN; i++) x[i] = have[i % n];
    const t = performance.now(), r = await session.run({ wav: new ort.Tensor("float32", x, [1, WIN]) }), s = r.score.data[0];
    ema = ema === null ? s : ema + 0.37 * (s - ema);
    const [lo, hi] = cfg.review_band, p = calib(ema);
    history.push(+p.toFixed(3)); history = history.slice(-60);
    up({ status: "Listening", p, history, ms: Math.round(performance.now() - t), verdict: ema > lo && ema < hi ? "uncertain" : ema > cfg.threshold ? "real" : "fake" });
  } catch (err) { up({ status: "Error: " + err.message }); } finally { busy = false; }
}
async function start(streamId) {
  stop();
  await load();
  stream = await navigator.mediaDevices.getUserMedia({ audio: { mandatory: { chromeMediaSource: "tab", chromeMediaSourceId: streamId } } });
  const play = new AudioContext(); play.createMediaStreamSource(stream).connect(play.destination);   // keep the tab audible
  ctx = new AudioContext({ sampleRate: SR }); ctx.play = play;
  await ctx.audioWorklet.addModule("worklet.js");
  node = new AudioWorkletNode(ctx, "tap"); node.port.onmessage = e => push(e.data);
  ctx.createMediaStreamSource(stream).connect(node);
  stream.getAudioTracks()[0].onended = () => chrome.runtime.sendMessage({ to: "background", type: "ended", status: "Capture ended" });
  up({ status: "Listening" });
}
function stop() {
  stream?.getTracks().forEach(t => t.stop()); ctx?.play?.close(); ctx?.close();
  stream = ctx = node = null; ring.fill(0); seen = since = 0; ema = null; history = [];
}
chrome.runtime.onMessage.addListener(m => {
  if (m.to !== "offscreen") return;
  if (m.type === "stop") stop();
  if (m.type === "start") start(m.streamId).catch(e => chrome.runtime.sendMessage({ to: "background", type: "ended", status: "Could not start: " + e.message }));
});
