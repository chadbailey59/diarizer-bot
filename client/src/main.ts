import { PipecatClient } from "@pipecat-ai/client-js";
import { DailyTransport } from "@pipecat-ai/daily-transport";
import { SmallWebRTCTransport } from "@pipecat-ai/small-webrtc-transport";
import "./style.css";

const N_SPK = 8; // Nemotron 3 Diarization has 8 speaker slots
const THRESHOLD = 0.5;
const WINDOW_SEC = 30;
const COLORS = ["#2dd4bf", "#fbbf24", "#a78bfa", "#fb7185", "#38bdf8", "#a3e635", "#fb923c", "#f472b6"];

type DiarizationMessage = {
  type: "diarization";
  start_frame: number;
  frame_sec: number;
  probs: number[][];
};
type Turn = { speaker: number; start: number; end: number };

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const connectBtn = $<HTMLButtonElement>("connect");
const resetBtn = $<HTMLButtonElement>("reset");
const statusEl = $("status");
const lagEl = $("lag");
const nowEl = $("now");
const nowSubEl = $("now-sub");
const speakersEl = $("speakers");
const canvas = $<HTMLCanvasElement>("timeline");
const ctx = canvas.getContext("2d")!;

// ---- State ----------------------------------------------------------------
let frameSec = 0.08;
let frames: number[][] = []; // per-frame speaker probabilities
let firstHeard: (number | null)[] = [];
let talkFrames: number[] = [];
let current: Turn | null = null;
let audioStartWall = 0; // performance.now() at first result, minus its audio time

function resetState() {
  frames = [];
  firstHeard = Array(N_SPK).fill(null);
  talkFrames = Array(N_SPK).fill(0);
  current = null;
  audioStartWall = 0;
  novaFeed.clear();
  fluxFeed.clear();
  cards.forEach((c) => c?.el.remove());
  cards.fill(null);
  emptyEl.hidden = false;
  setNow(-1, 0);
}

// ---- Speaker cards --------------------------------------------------------
// A card appears the first time a speaker slot goes active.
type Card = { el: HTMLDivElement; fill: HTMLDivElement; talk: HTMLSpanElement; prob: HTMLSpanElement };
const cards: (Card | null)[] = Array(N_SPK).fill(null);
const emptyEl = document.createElement("div");
emptyEl.className = "speakers-empty";
emptyEl.textContent = "Speakers appear here as they're heard, numbered in order of arrival (up to 8).";
speakersEl.appendChild(emptyEl);

function ensureCard(i: number): Card {
  const existing = cards[i];
  if (existing) return existing;
  const el = document.createElement("div");
  el.className = "speaker";
  el.style.setProperty("--c", COLORS[i]);
  el.innerHTML = `
    <div class="speaker-head">
      <span class="dot"></span>
      <span class="name">Speaker ${i + 1}</span>
      <span class="order">${ordinal(i + 1)} voice</span>
    </div>
    <div class="meter"><div class="fill"></div></div>
    <div class="stats"><span class="talk"></span><span class="prob">0%</span></div>`;
  // Keep cards in slot order even if a later slot shows up first.
  const next = cards.slice(i + 1).find((c) => c);
  speakersEl.insertBefore(el, next ? next.el : null);
  emptyEl.hidden = true;
  const card = {
    el,
    fill: el.querySelector<HTMLDivElement>(".fill")!,
    talk: el.querySelector<HTMLSpanElement>(".talk")!,
    prob: el.querySelector<HTMLSpanElement>(".prob")!,
  };
  cards[i] = card;
  return card;
}

function ordinal(n: number) {
  return n === 1 ? "1st" : n === 2 ? "2nd" : n === 3 ? "3rd" : `${n}th`;
}

function renderSpeakers(latest: number[]) {
  for (let i = 0; i < N_SPK; i++) {
    if (firstHeard[i] === null) continue;
    const c = ensureCard(i);
    const p = latest[i] ?? 0;
    c.fill.style.width = `${Math.round(p * 100)}%`;
    c.prob.textContent = `${Math.round(p * 100)}%`;
    c.el.classList.toggle("active", p > THRESHOLD);
    c.talk.textContent = `${(talkFrames[i] * frameSec).toFixed(1)}s talk · first at ${fmt(firstHeard[i]!)}`;
  }
}

function setNow(speaker: number, overlapCount: number) {
  if (speaker < 0) {
    nowEl.textContent = "Silence";
    nowEl.className = "now-value silence";
    nowEl.style.removeProperty("--c");
    nowSubEl.textContent = frames.length ? "No speech in the latest frame" : "Connect and start talking";
    return;
  }
  nowEl.textContent = `Speaker ${speaker + 1}`;
  nowEl.className = "now-value";
  nowEl.style.setProperty("--c", COLORS[speaker]);
  nowSubEl.textContent = overlapCount > 1 ? `Overlap: ${overlapCount} speakers` : "Speech";
}

// ---- Transcript feeds -----------------------------------------------------
type Segment = { speaker: number | null; start: number; end: number; text: string };
type TranscriptMessage = { type: "nova" | "flux"; final: boolean; segments: Segment[] };

function speakerChip(speaker: number | null) {
  const chip = document.createElement("span");
  chip.className = "chip";
  if (speaker === null) {
    chip.textContent = "Unknown";
    chip.classList.add("unknown");
  } else {
    chip.textContent = `Speaker ${speaker + 1}`;
    chip.style.setProperty("--c", COLORS[speaker % COLORS.length]);
  }
  return chip;
}

class Feed {
  private body: HTMLElement;
  private rows: HTMLOListElement;
  private live: HTMLDivElement;
  private last: { speaker: number | null; end: number; text: HTMLParagraphElement; time: HTMLSpanElement; start: number } | null = null;

  constructor(id: string) {
    const root = $(id);
    this.body = root.querySelector(".feed-body")!;
    this.rows = root.querySelector(".rows")!;
    this.live = root.querySelector(".live")!;
  }

  clear() {
    this.rows.innerHTML = "";
    this.live.innerHTML = "";
    this.last = null;
  }

  /** Add finished segments, merging with the last row when the same speaker continues. */
  commit(segments: Segment[]) {
    const stick = this.nearBottom();
    for (const seg of segments) {
      if (this.last && this.last.speaker === seg.speaker && seg.start - this.last.end < 1.5) {
        this.last.text.textContent += " " + seg.text;
        this.last.end = seg.end;
        this.last.time.textContent = `${fmt(this.last.start)} – ${fmt(seg.end)}`;
        continue;
      }
      const li = document.createElement("li");
      const head = document.createElement("div");
      head.className = "row-head";
      const time = document.createElement("span");
      time.className = "time";
      time.textContent = `${fmt(seg.start)} – ${fmt(seg.end)}`;
      head.append(speakerChip(seg.speaker), time);
      const text = document.createElement("p");
      text.textContent = seg.text;
      li.append(head, text);
      if (seg.speaker !== null) li.style.setProperty("--c", COLORS[seg.speaker % COLORS.length]);
      this.rows.appendChild(li);
      this.last = { speaker: seg.speaker, end: seg.end, start: seg.start, text, time };
    }
    this.live.innerHTML = "";
    if (stick) this.scrollToEnd();
  }

  /** Show the in-progress transcript, replacing the previous one. */
  setLive(segments: Segment[]) {
    const stick = this.nearBottom();
    this.live.innerHTML = "";
    for (const seg of segments) {
      const part = document.createElement("span");
      part.className = "live-part";
      part.append(speakerChip(seg.speaker), document.createTextNode(" " + seg.text));
      this.live.appendChild(part);
    }
    if (stick) this.scrollToEnd();
  }

  private nearBottom() {
    return this.body.scrollHeight - this.body.scrollTop - this.body.clientHeight < 40;
  }

  private scrollToEnd() {
    this.body.scrollTop = this.body.scrollHeight;
  }
}

const novaFeed = new Feed("nova-feed");
const fluxFeed = new Feed("flux-feed");

function onTranscript(msg: TranscriptMessage) {
  const feed = msg.type === "nova" ? novaFeed : fluxFeed;
  if (msg.final) feed.commit(msg.segments);
  else feed.setLive(msg.segments);
}

function fmt(sec: number) {
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1).padStart(4, "0");
  return `${m}:${s}`;
}

// ---- Incoming results -----------------------------------------------------
function onDiarization(msg: DiarizationMessage) {
  frameSec = msg.frame_sec;
  for (let k = 0; k < msg.probs.length; k++) {
    const p = msg.probs[k];
    const idx = msg.start_frame + k;
    frames[idx] = p;
    const t = idx * frameSec;
    let best = -1;
    let bestP = THRESHOLD;
    p.forEach((v, i) => {
      if (v > THRESHOLD) {
        talkFrames[i]++;
        if (firstHeard[i] === null) firstHeard[i] = t;
      }
      if (v > bestP) {
        bestP = v;
        best = i;
      }
    });
    if (current && current.speaker !== best) current = null;
    if (best >= 0) {
      if (!current) current = { speaker: best, start: t, end: t + frameSec };
      else current.end = t + frameSec;
    }
  }
  const latest = msg.probs[msg.probs.length - 1];
  const speaking = latest.filter((v) => v > THRESHOLD).length;
  setNow(current ? current.speaker : -1, speaking);
  renderSpeakers(latest);

  const audioEnd = (msg.start_frame + msg.probs.length) * frameSec;
  if (!audioStartWall) audioStartWall = performance.now() - audioEnd * 1000;
  const lag = (performance.now() - audioStartWall) / 1000 - audioEnd;
  lagEl.textContent = `lag ${Math.max(0, lag).toFixed(2)}s`;
}

// ---- Timeline -------------------------------------------------------------
function draw() {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const labelW = 86;
  const plotW = w - labelW;
  let lanes = 2;
  firstHeard.forEach((t, i) => {
    if (t !== null) lanes = Math.max(lanes, i + 1);
  });
  const laneH = (h - 22) / lanes;
  const end = Math.max(frames.length * frameSec, WINDOW_SEC);
  const start = end - WINDOW_SEC;
  const x = (t: number) => labelW + ((t - start) / WINDOW_SEC) * plotW;

  ctx.font = "12px Inter, system-ui, sans-serif";
  ctx.textBaseline = "middle";
  for (let i = 0; i < lanes; i++) {
    const y = i * laneH;
    ctx.fillStyle = i % 2 ? "rgba(255,255,255,0.02)" : "rgba(255,255,255,0.04)";
    ctx.fillRect(labelW, y, plotW, laneH);
    ctx.fillStyle = COLORS[i];
    ctx.fillText(`Speaker ${i + 1}`, 8, y + laneH / 2);
  }

  const first = Math.max(0, Math.floor(start / frameSec));
  const barW = Math.max(1, (frameSec / WINDOW_SEC) * plotW + 0.5);
  for (let f = first; f < frames.length; f++) {
    const p = frames[f];
    if (!p) continue;
    const fx = x(f * frameSec);
    for (let i = 0; i < lanes; i++) {
      const v = p[i];
      if (v < 0.05) continue;
      const bh = (laneH - 8) * v;
      const y = i * laneH + (laneH - bh) / 2;
      ctx.globalAlpha = v > THRESHOLD ? 1 : 0.35;
      ctx.fillStyle = COLORS[i];
      ctx.fillRect(fx, y, barW, bh);
    }
  }
  ctx.globalAlpha = 1;

  // Time axis
  ctx.fillStyle = "rgba(255,255,255,0.45)";
  ctx.textBaseline = "alphabetic";
  for (let t = Math.ceil(start / 5) * 5; t <= end; t += 5) {
    if (t < 0) continue;
    const tx = x(t);
    if (tx > w - 24) continue;
    ctx.fillRect(tx, h - 20, 1, 4);
    ctx.fillText(fmt(t).replace(/\.0$/, ""), tx - 12, h - 4);
  }
  requestAnimationFrame(draw);
}

// ---- Connection -----------------------------------------------------------
// Direct WebRTC needs a network path to the GPU machine, so it only works on localhost
// and the tailnet. Everywhere else, media goes through a Daily room.
const params = new URLSearchParams(location.search);
const host = location.hostname;
const useDaily =
  params.get("transport") === "daily" ||
  (params.get("transport") !== "webrtc" && host !== "localhost" && host !== "127.0.0.1" && !host.endsWith(".ts.net"));

let client: PipecatClient | null = null;
let endNotice = "";

function setStatus(text: string, cls = "") {
  statusEl.textContent = text;
  statusEl.className = `pill ${cls}`;
}

async function connect() {
  resetState();
  connectBtn.disabled = true;
  setStatus("Connecting…", "pending");
  endNotice = "";
  client = new PipecatClient({
    transport: useDaily ? new DailyTransport() : new SmallWebRTCTransport(),
    enableMic: true,
    enableCam: false,
    callbacks: {
      onBotReady: () => {
        setStatus("Listening", "live");
        resetBtn.disabled = false;
      },
      onDisconnected: () => {
        if (endNotice) setStatus(endNotice, "error");
        else setStatus("Disconnected");
        connectBtn.textContent = "Connect mic";
        connectBtn.disabled = false;
        resetBtn.disabled = true;
        client = null;
      },
      onServerMessage: (data: any) => {
        if (data?.type === "diarization") onDiarization(data);
        else if (data?.type === "nova" || data?.type === "flux") onTranscript(data);
        else if (data?.type === "reset") resetState();
        else if (data?.type === "busy") {
          endNotice = "Busy, try again soon";
          nowSubEl.textContent = `All ${data.max_sessions} sessions are in use. Try again in a few minutes.`;
        } else if (data?.type === "time-limit") {
          endNotice = "Time limit reached";
        } else if (data?.type === "limits") {
          nowSubEl.textContent = `Listening. Sessions end after ${Math.round(data.max_session_secs / 60)} minutes.`;
        }
      },
      onError: (e: any) => console.error("Pipecat error", e),
    },
  });
  try {
    if (useDaily) {
      await client.startBotAndConnect({ endpoint: "/start", requestData: { transport: "daily" } });
    } else {
      await client.connect({ webrtcRequestParams: { endpoint: "/api/offer" } });
    }
    connectBtn.textContent = "Disconnect";
    connectBtn.disabled = false;
  } catch (e: any) {
    console.error(e);
    const status = e?.status ?? e?.response?.status;
    setStatus(status === 429 ? "Too many sessions from your network" : "Failed to connect", "error");
    connectBtn.disabled = false;
    client = null;
  }
}

connectBtn.addEventListener("click", async () => {
  if (client) await client.disconnect();
  else await connect();
});

resetBtn.addEventListener("click", async () => {
  if (!client) return;
  await client.sendClientRequest("reset", {});
});

resetState();
requestAnimationFrame(draw);

// ---- Preview mode (?preview): synthetic results, no bot or mic needed -------
if (new URLSearchParams(location.search).has("preview")) {
  const script = [0, 0, 0, 0, -1, 1, 1, 1, -1, 0, 0, -1, 2, 2, 2, -1, 3, 3, -1, 4, 4, 4, -1, 1, 1];
  let frame = 0;
  setStatus("Preview", "pending");
  setInterval(() => {
    const probs: number[][] = [];
    for (let k = 0; k < 6; k++) {
      const seg = script[Math.floor((frame + k) / 12) % script.length];
      const wobble = 0.15 * Math.sin((frame + k) / 3);
      probs.push(Array.from({ length: N_SPK }, (_, i) => (i === seg ? 0.8 + wobble : 0.02)));
    }
    onDiarization({ type: "diarization", start_frame: frame, frame_sec: 0.08, probs });
    const t = frame * 0.08;
    const spk = script[Math.floor(frame / 12) % script.length];
    if (frame % 12 === 0 && spk >= 0) {
      const words = ["so the plan for today", "sounds good to me", "can we review the numbers", "I think that works"];
      const text = words[spk % words.length];
      onTranscript({ type: "flux", final: true, segments: [{ speaker: spk, start: t, end: t + 0.9, text }] });
      onTranscript({ type: "nova", final: true, segments: [{ speaker: Math.min(spk, 2), start: t, end: t + 0.9, text }] });
    } else if (spk >= 0) {
      onTranscript({ type: "flux", final: false, segments: [{ speaker: spk, start: t, end: t, text: "and then we" }] });
    }
    frame += 6;
  }, 480);
}
