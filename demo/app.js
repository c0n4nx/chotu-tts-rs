// Main browser controller: Web Worker streaming ONNX + Web Audio scheduled playback + waveform + WAV export.
const VOICES = [
  { id: "zf_wenjing", name: "文静 (zf_wenjing)", group: "zh", badge: "ZH+EN 女", desc: "温润清晰 · 散文 / 助手 / 中英混读" },
  { id: "zm_zheyuan", name: "哲远 (zm_zheyuan)", group: "zh", badge: "ZH+EN 男", desc: "沉稳播音 · 科技播报 / 研发混读" },
  { id: "af_heart", name: "Heart (af_heart)", group: "en", badge: "US F", desc: "Warm natural American English" },
  { id: "am_adam", name: "Adam (am_adam)", group: "en", badge: "US M", desc: "Deep studio American English" },
  { id: "af_bella", name: "Bella (af_bella)", group: "en", badge: "US F", desc: "Crisp expressive American English" },
  { id: "af_nicole", name: "Nicole (af_nicole)", group: "en", badge: "US F", desc: "Soft intimate American English" },
  { id: "am_fenrir", name: "Fenrir (am_fenrir)", group: "en", badge: "US M", desc: "Rich resonant American English" },
  { id: "am_michael", name: "Michael (am_michael)", group: "en", badge: "US M", desc: "Clear broadcast American English" },
  { id: "bf_emma", name: "Emma (bf_emma)", group: "en", badge: "UK F", desc: "Natural British English" },
  { id: "bm_lewis", name: "Lewis (bm_lewis)", group: "en", badge: "UK M", desc: "Classic British English" },
];

const PRESETS = [
  {
    label: "女声散文",
    voice: "zf_wenjing",
    text: "清晨的阳光透过窗帘洒在书桌上，空气中飘散着淡淡的咖啡香气，新的一天充满了希望。",
  },
  {
    label: "男声播报",
    voice: "zm_zheyuan",
    text: "各位听众晚上好，欢迎收听今天的科技早知道。现在为您播报最新行业动态。",
  },
  {
    label: "中英科技混读",
    voice: "zf_wenjing",
    text: "我们用 Rust 在苹果 M5 Pro 上实测了第三季度的新模型，延迟只有 2.2 毫秒，实时率超过四百倍。",
  },
  {
    label: "男声研发混读",
    voice: "zm_zheyuan",
    text: "请把这份 JSON 配置同步到 GitHub PR 里，顺便把 FP32 权重导出成流式 ONNX 的 INT8 版本。",
  },
  {
    label: "10 词 AI 压测",
    voice: "zf_wenjing",
    text: "我们用 Python 和 PyTorch 在 A100 GPU 上训练 LoRA，导出 Safetensors 和 GGUF，部署到 Docker、Kubernetes 和 AWS Lambda。",
  },
  {
    label: "English Studio",
    voice: "af_heart",
    text: "The quick brown fox jumps over the lazy dog, and streams speech offline in your browser with ultra-low latency.",
  },
];

let selectedVoice = "zf_wenjing";
let selectedVariant = "i8";
let audioCtx = null;
let limiterNode = null;
let nextPlayTime = 0;
let activeSources = [];
let allChunks = [];
let fullPcm = null;
let isGenerating = false;

const $ = (id) => document.getElementById(id);
const statusDot = $("status-dot");
const statusText = $("status-text");
const textEl = $("text-input");
const synthBtn = $("btn-synth");
const stopBtn = $("btn-stop");
const replayBtn = $("btn-replay");
const dlBtn = $("btn-download");
const mTtfa = $("m-ttfa");
const mXrt = $("m-xrt");
const mDur = $("m-dur");
const mSize = $("m-size");
const ipaEl = $("ipa-preview");
const waveCanvas = $("wave");

const worker = new Worker("./worker.js?v=3", { type: "module" });

function setStatus(stage, text) {
  statusDot.className = "dot " + (stage === "ready" ? "ready" : stage === "error" ? "err" : "busy");
  statusText.textContent = text;
}

function renderVoices() {
  const zhGrid = $("voices-zh");
  const enGrid = $("voices-en");
  zhGrid.innerHTML = "";
  enGrid.innerHTML = "";
  for (const v of VOICES) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "voice-card" + (v.id === selectedVoice ? " active" : "");
    btn.innerHTML = `
      <div class="v-top">
        <span class="v-name">${v.name}</span>
        <span class="v-badge">${v.badge}</span>
      </div>
      <div class="v-desc">${v.desc}</div>
    `;
    btn.onclick = () => {
      selectedVoice = v.id;
      renderVoices();
    };
    (v.group === "zh" ? zhGrid : enGrid).appendChild(btn);
  }
}

function renderPresets() {
  const wrap = $("presets");
  wrap.innerHTML = "";
  for (const p of PRESETS) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.textContent = p.label;
    b.onclick = () => {
      selectedVoice = p.voice;
      textEl.value = p.text;
      renderVoices();
      startSynthesize();
    };
    wrap.appendChild(b);
  }
}

function stopAudio() {
  for (const s of activeSources) {
    try { s.stop(); } catch (_) {}
  }
  activeSources = [];
  nextPlayTime = 0;
}

function ensureAudioCtx() {
  if (!audioCtx) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    audioCtx = new Ctx({ sampleRate: 24000 });
    // Safety brickwall limiter so live streaming peaks (>0.98) never hard-clip the DAC.
    limiterNode = audioCtx.createDynamicsCompressor();
    limiterNode.threshold.value = -1.5;
    limiterNode.knee.value = 3.0;
    limiterNode.ratio.value = 20.0;
    limiterNode.attack.value = 0.001;
    limiterNode.release.value = 0.04;
    limiterNode.connect(audioCtx.destination);
  }
  if (audioCtx.state === "suspended") audioCtx.resume();
  return audioCtx;
}

function scheduleChunk(pcm, sampleRate = 24000) {
  const ctx = ensureAudioCtx();
  const buf = ctx.createBuffer(1, pcm.length, sampleRate);
  buf.getChannelData(0).set(pcm);
  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(limiterNode || ctx.destination);
  const now = ctx.currentTime;
  if (nextPlayTime === 0 || nextPlayTime < now + 0.01) nextPlayTime = now + 0.03;
  src.start(nextPlayTime);
  nextPlayTime += buf.duration;
  activeSources.push(src);
  src.onended = () => {
    activeSources = activeSources.filter((x) => x !== src);
  };
}

function drawWaveform(pcm) {
  const dpr = window.devicePixelRatio || 1;
  const rect = waveCanvas.getBoundingClientRect();
  const w = Math.max(1, Math.floor(rect.width * dpr));
  const h = Math.max(1, Math.floor(rect.height * dpr));
  if (waveCanvas.width !== w || waveCanvas.height !== h) {
    waveCanvas.width = w;
    waveCanvas.height = h;
  }
  const ctx = waveCanvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);

  // Center baseline
  ctx.strokeStyle = "rgba(255,255,255,0.08)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();

  if (!pcm || pcm.length === 0) return;

  const bars = Math.min(260, Math.max(60, Math.floor(rect.width / 3)));
  const step = Math.max(1, Math.floor(pcm.length / bars));
  const barW = w / bars;
  const grad = ctx.createLinearGradient(0, 0, w, 0);
  grad.addColorStop(0, "#2dd4bf");
  grad.addColorStop(1, "#f59e0b");
  ctx.fillStyle = grad;

  for (let i = 0; i < bars; i++) {
    let peak = 0;
    const start = i * step;
    const end = Math.min(pcm.length, start + step);
    for (let j = start; j < end; j++) {
      const a = Math.abs(pcm[j]);
      if (a > peak) peak = a;
    }
    const bh = Math.max(2 * dpr, peak * (h * 0.86));
    const x = i * barW;
    const y = (h - bh) / 2;
    ctx.fillRect(x + 0.5 * dpr, y, Math.max(1.5 * dpr, barW - 1.2 * dpr), bh);
  }
}

function concatPcm(chunks) {
  const total = chunks.reduce((acc, c) => acc + c.length, 0);
  const out = new Float32Array(total);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out;
}

function encodeWav(pcm, sampleRate = 24000) {
  const numBytes = pcm.length * 2;
  const buf = new ArrayBuffer(44 + numBytes);
  const view = new DataView(buf);
  const writeStr = (off, s) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + numBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, numBytes, true);
  let peak = 0;
  for (let i = 0; i < pcm.length; i++) {
    const a = Math.abs(pcm[i]);
    if (a > peak) peak = a;
  }
  const scale = peak > 0.98 ? 0.98 / peak : 1.0;
  let off = 44;
  for (let i = 0; i < pcm.length; i++) {
    const s = Math.max(-1, Math.min(1, pcm[i] * scale));
    view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    off += 2;
  }
  return new Blob([buf], { type: "audio/wav" });
}

function startSynthesize() {
  const text = textEl.value.trim();
  if (!text) return;
  ensureAudioCtx();
  stopAudio();
  allChunks = [];
  fullPcm = null;
  isGenerating = true;
  synthBtn.disabled = true;
  replayBtn.disabled = true;
  dlBtn.disabled = true;
  stopBtn.disabled = false;
  mTtfa.textContent = "…";
  mXrt.textContent = "…";
  mDur.textContent = "…";
  drawWaveform(null);
  setStatus("busy", `Streaming with ${selectedVoice}...`);
  worker.postMessage({
    type: "synthesize",
    text,
    voice: selectedVoice,
    variant: selectedVariant,
  });
}

worker.onmessage = (ev) => {
  const msg = ev.data;
  if (msg.type === "status") {
    setStatus(msg.stage, msg.text);
  } else if (msg.type === "modelReady") {
    mSize.textContent = msg.sizeLabel;
    const simdTag = msg.simd ? "SIMD128" : "WASM";
    setStatus("ready", `Ready (${msg.sizeLabel} · Pure-Rust ${simdTag}, ${msg.loadMs.toFixed(0)} ms)`);
  } else if (msg.type === "g2p") {
    ipaEl.textContent = `[${msg.tokenCount} tokens · G2P ${msg.g2pMs.toFixed(1)} ms]  ${msg.ipa}`;
  } else if (msg.type === "chunk") {
    allChunks.push(msg.pcm);
    scheduleChunk(msg.pcm, msg.sampleRate);
    if (msg.chunkIdx === 0) {
      mTtfa.textContent = `${msg.ttfaMs.toFixed(1)} ms`;
    }
    const merged = concatPcm(allChunks);
    mDur.textContent = `${(merged.length / 24000).toFixed(2)} s`;
    drawWaveform(merged);
  } else if (msg.type === "done") {
    isGenerating = false;
    fullPcm = concatPcm(allChunks);
    drawWaveform(fullPcm);
    mTtfa.textContent = `${msg.ttfaMs.toFixed(1)} ms`;
    mXrt.textContent = `${msg.xrt.toFixed(1)}× RT`;
    mDur.textContent = `${msg.audioSec.toFixed(2)} s`;
    synthBtn.disabled = false;
    replayBtn.disabled = false;
    dlBtn.disabled = false;
    setStatus("ready", `Done in ${msg.totalMs.toFixed(0)} ms (${msg.xrt.toFixed(1)}× RT, 64 KB Pure-Rust WASM SIMD)`);
  } else if (msg.type === "cancelled") {
    isGenerating = false;
    synthBtn.disabled = false;
    setStatus("ready", "Stopped");
  } else if (msg.type === "error") {
    isGenerating = false;
    synthBtn.disabled = false;
    setStatus("error", msg.message);
  }
};

synthBtn.onclick = startSynthesize;
stopBtn.onclick = () => {
  worker.postMessage({ type: "cancel" });
  stopAudio();
  isGenerating = false;
  synthBtn.disabled = false;
  setStatus("ready", "Stopped");
};
replayBtn.onclick = () => {
  if (!fullPcm) return;
  stopAudio();
  scheduleChunk(fullPcm, 24000);
};
dlBtn.onclick = () => {
  if (!fullPcm) return;
  const blob = encodeWav(fullPcm, 24000);
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `chotu_v03_${selectedVoice}_${selectedVariant}.wav`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
};

// Model variant segmented toggle
for (const btn of document.querySelectorAll("[data-variant]")) {
  btn.onclick = () => {
    selectedVariant = btn.dataset.variant;
    for (const b of document.querySelectorAll("[data-variant]")) {
      b.classList.toggle("active", b.dataset.variant === selectedVariant);
    }
    mSize.textContent = selectedVariant === "fp32" ? "3.33 MB + 64 KB WASM" : "0.91 MB + 64 KB WASM";
    worker.postMessage({ type: "init", variant: selectedVariant });
  };
}

// Cmd/Ctrl+Enter shortcut
textEl.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && !isGenerating) {
    startSynthesize();
  }
});

window.addEventListener("resize", () => drawWaveform(fullPcm));

// Initial render + warm load default 0.992 MB model
renderVoices();
renderPresets();
textEl.value = PRESETS[2].text;
selectedVoice = PRESETS[2].voice;
renderVoices();
drawWaveform(null);
worker.postMessage({ type: "init", variant: selectedVariant });
