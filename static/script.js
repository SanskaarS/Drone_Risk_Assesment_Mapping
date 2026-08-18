/* ═══════════════════════════════════════════════════════
   VOID DRONE — Frontend Logic
═══════════════════════════════════════════════════════ */
"use strict";

// ─── State ────────────────────────────────────────────
let activeTab        = "detected";
let statusInterval   = null;
let scanPollInterval = null;

const $ = id => document.getElementById(id);

// ─── Init ─────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  log("System initialised", "info");
  log("Connect to Tello Wi-Fi then press CONNECT", "warn");
  startStatusPoll();
  loadFrames();
  connectSSE();
});

// ─── SSE — real-time log stream from backend ──────────
function connectSSE() {
  const es = new EventSource("/api/events");
  es.onmessage = e => {
    try {
      const { msg } = JSON.parse(e.data);
      const type = msg.startsWith("✅") || msg.includes("✔")  ? "ok"
                 : msg.startsWith("ERROR") || msg.includes("error") ? "err"
                 : msg.startsWith("⚠")    ? "warn"
                 : "info";
      log(msg, type);
    } catch { /* ignore malformed */ }
  };
  es.onerror = () => {};
}

// ─── Logging ──────────────────────────────────────────
function log(msg, type = "info") {
  const box = $("log-box");
  const now = new Date().toLocaleTimeString("en-US", { hour12: false });
  const el  = document.createElement("div");
  el.className = `log-entry ${type}`;
  el.innerHTML = `<span class="log-time">${now}</span>${msg}`;
  box.prepend(el);
  while (box.children.length > 80) box.lastChild.remove();
}

// ─── Status polling ───────────────────────────────────
function startStatusPoll() {
  fetchStatus();
  statusInterval = setInterval(fetchStatus, 2000);
}

async function fetchStatus() {
  try {
    const r = await fetch("/api/status");
    const s = await r.json();
    applyStatus(s);
  } catch { /* server may not be ready */ }
}

function applyStatus(s) {
  const airborne = s.flying;
  const scanning = s.surveying;

  const pill = document.querySelector(".status-pill");
  pill.classList.toggle("online", s.connected);
  $("conn-text").textContent = s.connected
    ? (airborne ? "AIRBORNE" : "CONNECTED")
    : "OFFLINE";

  $("batt-val").textContent  = s.connected ? `${s.battery}%` : "—%";
  $("mode-val").textContent  = scanning ? "SCANNING" : (airborne ? "FLIGHT" : "IDLE");
  $("hud-status").textContent = scanning ? "SCANNING..." : (airborne ? "AIRBORNE" : "STANDBY");

  $("btn-connect").disabled  = s.connected;
  $("btn-takeoff").disabled  = !s.connected || airborne  || scanning;
  $("btn-land").disabled     = !s.connected || !airborne || scanning;
  $("btn-scan").disabled     = !s.connected || !airborne || scanning;

  if (window._frames) {
    $("frame-val").textContent = window._frames.total_raw ?? 0;
  }

  if (scanning) {
    $("progress-wrap").style.display = "flex";
    $("btn-scan").classList.add("scanning");
    if (!scanPollInterval) scanPollInterval = setInterval(loadFrames, 1500);
  } else {
    if (scanPollInterval) {
      clearInterval(scanPollInterval);
      scanPollInterval = null;
      setTimeout(loadFrames, 600);
    }
    $("progress-wrap").style.display = "none";
    $("btn-scan").classList.remove("scanning");
  }
}

// ─── Connect ──────────────────────────────────────────
async function connect() {
  log("Connecting to Tello …", "info");
  $("btn-connect").disabled = true;
  try {
    const r = await fetch("/api/connect", { method: "POST" });
    const d = await r.json();
    if (d.ok) log(`Connected ✔  Battery: ${d.battery}%`, "ok");
    else { log(`Connect failed: ${d.msg || d.error}`, "err"); $("btn-connect").disabled = false; }
  } catch (e) { log(`Connect error: ${e.message}`, "err"); $("btn-connect").disabled = false; }
}

// ─── Takeoff ──────────────────────────────────────────
async function takeoff() {
  log("Takeoff sequence initiated …", "info");
  $("btn-takeoff").disabled = true;
  try {
    const r = await fetch("/api/takeoff", { method: "POST" });
    const d = await r.json();
    if (d.ok) log("Airborne ✔", "ok");
    else log(`Takeoff failed: ${d.msg || d.error}`, "err");
  } catch (e) { log(`Takeoff error: ${e.message}`, "err"); }
}

// ─── Land ─────────────────────────────────────────────
async function land() {
  log("Landing …", "warn");
  $("btn-land").disabled = true;
  try {
    const r = await fetch("/api/land", { method: "POST" });
    const d = await r.json();
    if (d.ok) log("Landed safely ✔", "ok");
    else log(`Land failed: ${d.msg || d.error}`, "err");
  } catch (e) { log(`Land error: ${e.message}`, "err"); }
}

// ─── Emergency ────────────────────────────────────────
async function emergency() {
  if (!confirm("⚠ Emergency stop will cut all motors immediately. Confirm?")) return;
  log("EMERGENCY STOP", "err");
  try {
    const r = await fetch("/api/emergency", { method: "POST" });
    const d = await r.json();
    if (d.ok) log("Motors killed", "err");
  } catch (e) { log(`E-stop error: ${e.message}`, "err"); }
}

// ─── Scan ─────────────────────────────────────────────
async function startScan() {
  log("Starting 360° survey scan …", "info");
  $("btn-scan").disabled = true;

  $("gallery-grid").innerHTML = `
    <div class="gallery-empty" id="gallery-empty">
      <div class="empty-icon">⬡</div>
      <p>Scanning in progress …</p>
    </div>`;

  try {
    const r = await fetch("/api/scan", { method: "POST" });
    const d = await r.json();
    if (d.ok) log("Scan started — rotating 360° and capturing frames", "ok");
    else { log(`Scan failed: ${d.msg || d.error}`, "err"); $("btn-scan").disabled = false; }
  } catch (e) { log(`Scan error: ${e.message}`, "err"); $("btn-scan").disabled = false; }
}

// ─── Gallery ──────────────────────────────────────────
function switchTab(tab) {
  activeTab = tab;
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
  $(`tab-${tab}`).classList.add("active");
  renderGallery(window._frames || { raw: [], detected: [] });
}

async function loadFrames() {
  try {
    const r = await fetch("/api/frames");
    const d = await r.json();
    window._frames = d;
    $("count-raw").textContent      = d.raw.length;
    $("count-detected").textContent = d.detected.length;
    $("frame-val").textContent      = d.total_raw ?? 0;
    renderGallery(d);
  } catch { /* ignore */ }
}

function renderGallery(data) {
  const files  = activeTab === "detected" ? data.detected : data.raw;
  const prefix = activeTab === "detected" ? "/detected_frames/" : "/raw_frames/";
  const grid   = $("gallery-grid");

  if (!files || files.length === 0) {
    grid.innerHTML = `
      <div class="gallery-empty" id="gallery-empty">
        <div class="empty-icon">⬡</div>
        <p>${activeTab === "detected" ? "No detections yet — run a 360° scan" : "No raw frames yet"}</p>
      </div>`;
    return;
  }

  grid.innerHTML = files.map(f => `
    <div class="gallery-item" onclick="openLightbox('${prefix}${f}', '${f}')">
      <img src="${prefix}${f}?t=${Date.now()}" alt="${f}" loading="lazy" />
      <div class="gallery-item-label">${f}</div>
    </div>
  `).join("");
}

// ─── Lightbox ─────────────────────────────────────────
function openLightbox(src, caption) {
  $("lb-img").src             = src;
  $("lb-caption").textContent = caption;
  $("lightbox").classList.add("open");
  document.body.style.overflow = "hidden";
}

function closeLightbox() {
  $("lightbox").classList.remove("open");
  document.body.style.overflow = "";
}

document.addEventListener("keydown", e => {
  if (e.key === "Escape") closeLightbox();
});