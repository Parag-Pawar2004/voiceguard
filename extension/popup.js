const $ = id => document.getElementById(id);
const NAMES = { real: ["Sounds real", "#34d399"], fake: ["Likely AI-generated", "#f87171"], uncertain: ["Unclear", "#fbbf24"], silent: ["No speech", "#a9b6c9"] };
let state = {};
function draw() {
  const on = state.running, [t, c] = (on && NAMES[state.verdict]) || [on ? "Starting" : "Not running", "#e6edf7"];
  $("v").textContent = t; $("v").style.color = c;
  $("m").textContent = !on ? state.status || "Checks the speech playing in this tab."
    : (state.p !== undefined ? `${Math.round(100 * state.p)}% likely real, ${state.ms} ms per check. ` : "") + (state.status === "Listening" ? "" : state.status || "");
  $("b").textContent = on ? "Stop" : "Check this tab"; $("b").className = on ? "on" : "";
  const g = $("c").getContext("2d"), h = state.history || []; g.clearRect(0, 0, 536, 112);
  g.strokeStyle = "#2b3b56"; g.beginPath(); g.moveTo(0, 56); g.lineTo(536, 56); g.stroke();
  g.strokeStyle = c; g.lineWidth = 3; g.beginPath(); h.forEach((p, i) => g[i ? "lineTo" : "moveTo"](i / 59 * 536, 104 - p * 96)); g.stroke();
}
chrome.storage.session.get("state").then(s => { state = s.state || {}; draw(); });
chrome.storage.session.onChanged.addListener(c => { if (c.state) { state = c.state.newValue || {}; draw(); } });
$("b").onclick = async () => {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const r = await chrome.runtime.sendMessage({ to: "background", type: state.running ? "stop" : "start", tabId: tab.id });
  if (r && !r.ok) $("m").textContent = r.error;
};
