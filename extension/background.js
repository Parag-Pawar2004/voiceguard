// Starts and stops capture, keeps the badge in step with the latest result.
const OFF = "offscreen.html";
const send = msg => chrome.runtime.sendMessage(msg).catch(() => {});

async function ensureOffscreen() {
  const open = await chrome.runtime.getContexts({ contextTypes: ["OFFSCREEN_DOCUMENT"] });
  if (!open.length) await chrome.offscreen.createDocument({ url: OFF, reasons: ["USER_MEDIA"], justification: "Analyse the audio of the tab you chose" });
}
function badge(text, color) {
  chrome.action.setBadgeText({ text });
  if (color) chrome.action.setBadgeBackgroundColor({ color });
}
async function start(tabId) {
  await ensureOffscreen();
  const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: tabId });
  await chrome.storage.session.set({ state: { running: true, tabId, status: "Loading model" } });
  badge("...", "#64748b");
  send({ to: "offscreen", type: "start", streamId });
}
async function stop(status = "Stopped") {
  send({ to: "offscreen", type: "stop" });
  const { state } = await chrome.storage.session.get("state");
  await chrome.storage.session.set({ state: { ...state, running: false, status } });
  badge("");
}
chrome.runtime.onMessage.addListener((m, _s, reply) => {
  if (m.to !== "background") return;
  (async () => {
    if (m.type === "start") await start(m.tabId);
    if (m.type === "stop") await stop();
    if (m.type === "ended") await stop(m.status);
    if (m.type === "update") {
      const { state } = await chrome.storage.session.get("state");
      if (state?.running) {
        await chrome.storage.session.set({ state: { ...state, ...m.data } });
        if (m.data.verdict) {
          const c = { real: ["OK", "#059669"], fake: ["AI", "#dc2626"], uncertain: ["?", "#d97706"], silent: ["", "#64748b"] }[m.data.verdict];
          badge(...c);
        }
      }
    }
  })().then(() => reply({ ok: true }), e => { badge("!", "#d97706"); reply({ ok: false, error: e.message }); });
  return true;
});
chrome.tabs.onRemoved.addListener(async id => {
  const { state } = await chrome.storage.session.get("state");
  if (state?.running && state.tabId === id) stop("The tab was closed");
});
