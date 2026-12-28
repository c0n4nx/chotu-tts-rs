// Main browser controller: shared 64 KB Pure-Rust WASM SIMD Worker powering
// Hero preview, Studio Playground, Commute Article Reader (prefetch + MediaSession),
// Fixed Sentence-Boundary LLM Streaming TTS, and Interactive Use-Case Bento Gallery.

const VOICES = [
  { id: "zf_wenjing", name: "文静 (zf_wenjing)", group: "zh", badge: "ZH+EN 女", desc: "温润清晰 · 博客随车听 / 中英混读" },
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

const HERO_DEMO_TEXT =
  "我们用纯 Rust 把整套中英双语神经语音引擎压进了 64 KB 的 WebAssembly，打开网页 10 毫秒即可开口朗读。";

const PRESETS = [
  { label: "女声散文", voice: "zf_wenjing", text: "清晨的阳光透过窗帘洒在书桌上，空气中飘散着淡淡的咖啡香气，新的一天充满了希望。" },
  { label: "男声播报", voice: "zm_zheyuan", text: "各位听众晚上好，欢迎收听今天的科技早知道。现在为您播报最新行业动态。" },
  { label: "中英科技混读", voice: "zf_wenjing", text: "我们用 Rust 在苹果 M5 Pro 上实测了第三季度的新模型，延迟只有 2.2 毫秒，实时率超过四百倍。" },
  { label: "男声研发混读", voice: "zm_zheyuan", text: "请把这份 JSON 配置同步到 GitHub PR 里，顺便把 FP32 权重导出成流式 ONNX 的 INT8 版本。" },
  { label: "10 词 AI 压测", voice: "zf_wenjing", text: "我们用 Python 和 PyTorch 在 A100 GPU 上训练 LoRA，导出 Safetensors 和 GGUF，部署到 Docker、Kubernetes 和 AWS Lambda。" },
  { label: "English Studio", voice: "af_heart", text: "The quick brown fox jumps over the lazy dog, and streams speech offline in your browser with ultra-low latency." },
];

const SAMPLE_ARTICLES = {
  zh: {
    title: "把神经语音合成塞进 64 KB WebAssembly：为什么前端 TTS 迎来拐点",
    meta: "约 1 分钟收听 · 中英双语技术专栏 · 适合通勤与驾车免看屏收听",
    defaultVoice: "zf_wenjing",
    sentences: [
      "过去几年，想在网页里给博客或产品加上自然的语音朗读，几乎只有两条路。",
      "要么调用云端 TTS 接口，每百万字符支付十五到三十美元，还要忍受几百毫秒的网络往返延迟和隐私合规风险。",
      "要么使用浏览器自带的系统语音，但不同操作系统音色割裂，中英混读经常卡壳甚至变成机械腔。",
      "现在，情况彻底变了。借助 Chotu-TTS v0.3 的 80 Hz 声码器架构，我们把整套神经推理核用纯 Rust 编译成了仅 64 KB 的 WebAssembly SIMD 二进制文件。",
      "去掉了 14.5 MB 的通用 ONNX Runtime 后，引擎加上 909 KB 的中英双语量化权重，总体积不到 1 MB。",
      "在普通笔记本或手机浏览器里，首包延迟只有大约 10 毫秒，生成速度超过实时的 40 倍。",
      "这意味着你可以把任意技术博客、电子书或每日简报，变成零成本、离线可用的私人播客，开车通勤时按下方向盘就能听完一整篇长文。",
    ],
  },
  en: {
    title: "Sub-1MB Neural Speech in Every Browser Tab",
    meta: "1 min listen · English Tech Essay · Zero-Backend Edge Audio",
    defaultVoice: "af_heart",
    sentences: [
      "Most web applications treat text-to-speech as an expensive cloud API call, adding latency and sending private user text to third-party servers.",
      "With a custom 64 KB pure-Rust WebAssembly SIMD engine and 909 KB quantized weights, neural speech synthesis now fits inside the budget of a single hero image.",
      "Because synthesis runs locally at over forty times real-time, an article reader can silently prefetch the next sentence while you listen to the current one.",
      "From hands-free commute listening to instant voice feedback in local AI assistants, browser-native TTS unlocks interfaces that cloud APIs could never justify.",
    ],
  },
};

const LLM_DEMOS = [
  {
    prompt: "为什么浏览器端 64 KB WASM TTS 很有用？",
    voice: "zf_wenjing",
    answer:
      "核心价值主要有三点。第一是极致轻量，64 KB 引擎加上 909 KB 权重，打开网页瞬间就绪，不像几十兆的传统端侧模型。第二是 10 毫秒开口和零边际成本，非常适合博客随车听、流式 AI 对话和实时告警。第三是数据百分百留在本地，隐私文档永远不会离开你的浏览器。",
  },
  {
    prompt: "用 Rust 做前端推理比 ONNX Runtime 强在哪？",
    voice: "zm_zheyuan",
    answer:
      "通用的 ONNX Runtime 为了兼容几百种算子，光引擎本身就占了 14.5 MB。而我们用纯 Rust 针对 Chotu-TTS 定向实现 4×4 SIMD 矩阵乘和 512 点 FFT，移除重型数学库后整个引擎只有 63.6 KB，缩小了 228 倍。全程零 unsafe 代码，审计和集成都非常干净。",
  },
  {
    prompt: "How does zero-backend voice AI cut cost to zero?",
    voice: "af_heart",
    answer:
      "Instead of paying per character to a hosted TTS API, your static CDN delivers a 1 MB bundle once and caches it in the browser. Every subsequent sentence runs on the user's own CPU with WebAssembly SIMD, scaling effortlessly to millions of readers with zero server bills.",
  },
];

const FLASHCARDS = [
  { en: "Latency is the silent killer of voice interfaces.", zh: "延迟是语音交互体验的隐形杀手。", enVoice: "af_heart" },
  { en: "Zero-copy buffers eliminate memory churn on every streaming chunk.", zh: "零拷贝缓冲区消除了每个流式分片上的内存抖动。", enVoice: "bf_emma" },
  { en: "Shipping local AI inside the browser turns every static blog into an audio podcast.", zh: "在浏览器里运行本地 AI，能让每一篇静态博客都变成随身播客。", enVoice: "am_michael" },
];

const ALERTS = [
  { badge: "车载导航", voice: "zf_wenjing", text: "前方三百米右转进入辅路，请注意右侧非机动车道来车。" },
  { badge: "运维告警", voice: "zm_zheyuan", text: "警告，生产环境 API 网关 P99 延迟已突破 200 毫秒，请立即排查。" },
  { badge: "订单播报", voice: "zf_wenjing", text: "您有新的即时订单，请核对取餐码 8042。" },
];

const NPC_SCRIPT = [
  { role: "任务指挥官", voice: "zm_zheyuan", badge: "zm_zheyuan · 896 B", text: "注意，探索号已进入近地轨道，全员准备接收传感器遥测数据。" },
  { role: "AI 领航员", voice: "zf_wenjing", badge: "zf_wenjing · 896 B", text: "收到，所有推进器温度正常，正在为您规划最佳着陆窗口。" },
  { role: "Mission Specialist", voice: "bf_emma", badge: "bf_emma · 896 B", text: "Telemetry looks clean across all channels. Ready for final descent." },
  { role: "Deep Space Pilot", voice: "am_fenrir", badge: "am_fenrir · 896 B", text: "Copy that. Engaging thrusters now, hold tight everyone!" },
];

// ==================== SHARED WORKER & AUDIO ENGINE ====================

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

const worker = new Worker("./worker.js?v=6", { type: "module" });
let reqCounter = 0;
const pendingFull = new Map();

function requestFullPcm(text, voice) {
  const reqId = ++reqCounter;
  return new Promise((resolve, reject) => {
    pendingFull.set(reqId, { resolve, reject });
    worker.postMessage({ type: "synthesizeFull", reqId, text, voice, variant: selectedVariant });
  });
}

function setStatus(stage, text) {
  statusDot.className = "dot " + (stage === "ready" ? "ready" : stage === "error" ? "err" : "busy");
  statusText.textContent = text;
}

function ensureAudioCtx() {
  if (!audioCtx) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    audioCtx = new Ctx({ sampleRate: 24000 });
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

/** Gentle headroom normalization so full-sentence buffers never hit DAC clipping or limiter pumping. */
function normalizeHeadroom(pcm) {
  let peak = 0;
  for (let i = 0; i < pcm.length; i++) {
    const a = Math.abs(pcm[i]);
    if (a > peak) peak = a;
  }
  if (peak <= 0.94) return pcm;
  const scale = 0.94 / peak;
  const out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) out[i] = pcm[i] * scale;
  return out;
}

function stopAudio() {
  for (const s of activeSources) {
    try { s.onended = null; s.stop(); } catch (_) {}
  }
  activeSources = [];
  nextPlayTime = 0;
}

function stopAllModes() {
  worker.postMessage({ type: "cancel" });
  stopAudio();
  isGenerating = false;
  synthBtn.disabled = false;
  $("hero-listen-card").classList.remove("playing");
  $("hero-play-label").textContent = "点击试听这段话";
  articleStop(true);
  llmStop();
  npcRunId += 1;
}

function scheduleChunk(pcm, sampleRate = 24000) {
  const ctx = ensureAudioCtx();
  const safe = normalizeHeadroom(pcm);
  const buf = ctx.createBuffer(1, safe.length, sampleRate);
  buf.getChannelData(0).set(safe);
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

function playBufferAsync(pcm, playbackRate = 1.0, trailingPauseMs = 0) {
  return new Promise((resolve) => {
    if (!pcm || pcm.length === 0) { resolve(); return; }
    const ctx = ensureAudioCtx();
    const safe = normalizeHeadroom(pcm);
    const buf = ctx.createBuffer(1, safe.length, 24000);
    buf.getChannelData(0).set(safe);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.playbackRate.value = playbackRate;
    src.connect(limiterNode || ctx.destination);
    activeSources.push(src);
    src.onended = () => {
      activeSources = activeSources.filter((x) => x !== src);
      if (trailingPauseMs > 0) setTimeout(resolve, trailingPauseMs);
      else resolve();
    };
    src.start(ctx.currentTime + 0.02);
  });
}

// ==================== HERO INSTANT LISTEN ====================

let heroPlaying = false;
$("btn-hero-play").onclick = async () => {
  if (heroPlaying) {
    heroPlaying = false;
    stopAllModes();
    setStatus("ready", "64 KB Pure-Rust WASM Ready");
    return;
  }
  stopAllModes();
  ensureAudioCtx();
  heroPlaying = true;
  const myRun = ++npcRunId;
  $("hero-listen-card").classList.add("playing");
  $("hero-play-label").textContent = "正在本地合成…";
  const res = await requestFullPcm(HERO_DEMO_TEXT, "zf_wenjing");
  if (myRun !== npcRunId) return;
  $("hero-metric").textContent = `${res.ttfaMs.toFixed(1)} ms TTFA · ${res.xrt.toFixed(1)}× RT`;
  $("hero-play-label").textContent = "停止播放";
  setStatus("ready", `Hero preview · ${res.ttfaMs.toFixed(1)} ms TTFA · ${res.xrt.toFixed(1)}× RT`);
  await playBufferAsync(res.pcm, 1.0);
  if (myRun === npcRunId) {
    heroPlaying = false;
    $("hero-listen-card").classList.remove("playing");
    $("hero-play-label").textContent = "点击试听这段话";
  }
};

$("btn-hero-copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText("npm install chotu-tts-web");
    const span = $("btn-hero-copy").querySelector("span");
    const old = span.textContent;
    span.textContent = "已复制 npm install chotu-tts-web";
    setTimeout(() => { span.textContent = old; }, 1600);
  } catch (_) {}
};

// ==================== SECTION 1: STUDIO PLAYGROUND ====================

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
      <div class="v-top"><span class="v-name">${v.name}</span><span class="v-badge">${v.badge}</span></div>
      <div class="v-desc">${v.desc}</div>
    `;
    btn.onclick = () => { selectedVoice = v.id; renderVoices(); };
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

function drawWaveform(pcm) {
  const dpr = window.devicePixelRatio || 1;
  const rect = waveCanvas.getBoundingClientRect();
  if (rect.width === 0) return;
  const w = Math.max(1, Math.floor(rect.width * dpr));
  const h = Math.max(1, Math.floor(rect.height * dpr));
  if (waveCanvas.width !== w || waveCanvas.height !== h) {
    waveCanvas.width = w;
    waveCanvas.height = h;
  }
  const ctx = waveCanvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = "rgba(0, 0, 0, 0.08)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();
  if (!pcm || pcm.length === 0) return;

  const bars = Math.min(220, Math.max(60, Math.floor(rect.width / 3.5)));
  const step = Math.max(1, Math.floor(pcm.length / bars));
  const barW = w / bars;
  ctx.fillStyle = "#0071e3";
  for (let i = 0; i < bars; i++) {
    let peak = 0;
    const start = i * step;
    const end = Math.min(pcm.length, start + step);
    for (let j = start; j < end; j++) {
      const a = Math.abs(pcm[j]);
      if (a > peak) peak = a;
    }
    const bh = Math.max(2 * dpr, peak * (h * 0.82));
    const x = i * barW + 0.5 * dpr;
    const y = (h - bh) / 2;
    const bw = Math.max(1.5 * dpr, barW - 1.6 * dpr);
    ctx.beginPath();
    ctx.roundRect(x, y, bw, bh, bw / 2);
    ctx.fill();
  }
}

function concatPcm(chunks) {
  const total = chunks.reduce((acc, c) => acc + c.length, 0);
  const out = new Float32Array(total);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out;
}

function encodeWav(pcm, sampleRate = 24000) {
  const numBytes = pcm.length * 2;
  const buf = new ArrayBuffer(44 + numBytes);
  const view = new DataView(buf);
  const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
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
  const safe = normalizeHeadroom(pcm);
  let off = 44;
  for (let i = 0; i < safe.length; i++) {
    const s = Math.max(-1, Math.min(1, safe[i]));
    view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    off += 2;
  }
  return new Blob([buf], { type: "audio/wav" });
}

function startSynthesize() {
  const text = textEl.value.trim();
  if (!text) return;
  stopAllModes();
  ensureAudioCtx();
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
  setStatus("busy", `正在合成 (${selectedVoice})…`);
  worker.postMessage({ type: "synthesize", text, voice: selectedVoice, variant: selectedVariant });
}

// ==================== SECTION 2: COMMUTE ARTICLE READER ====================

let articleData = SAMPLE_ARTICLES.zh;
let carVoice = "zf_wenjing";
let carRate = 1.0;
let carIndex = 0;
let carPlaying = false;
let carSession = 0;
const carCache = new Map();

function splitArticleSentences(raw) {
  const clean = raw.replace(/\r\n/g, "\n").trim();
  const blocks = clean.split(/\n+/).map((s) => s.trim()).filter(Boolean);
  const out = [];
  for (const b of blocks) {
    const chars = [...b];
    let buf = "";
    for (let i = 0; i < chars.length; i++) {
      const ch = chars[i];
      const prev = i > 0 ? chars[i - 1] : "";
      const nxt = i + 1 < chars.length ? chars[i + 1] : "";
      buf += ch;
      const isCjkEnd = "。！？".includes(ch);
      const isEnEnd =
        ch === "!" ||
        ch === "?" ||
        (ch === "." && !(/\d/.test(prev) && /\d/.test(nxt)) && !(/[A-Za-z]/.test(prev) && /\d/.test(nxt)) && (nxt === "" || /\s/.test(nxt)));
      if (isCjkEnd || isEnEnd) {
        if (buf.trim()) out.push(buf.trim());
        buf = "";
      }
    }
    if (buf.trim()) out.push(buf.trim());
  }
  return out;
}

function renderArticle() {
  const body = $("article-body");
  body.innerHTML = "";
  const h = document.createElement("h3");
  h.className = "article-title";
  h.textContent = articleData.title;
  const meta = document.createElement("div");
  meta.className = "article-meta";
  meta.textContent = articleData.meta;
  body.appendChild(h);
  body.appendChild(meta);

  articleData.sentences.forEach((s, idx) => {
    const row = document.createElement("div");
    row.className = "sent-row";
    row.dataset.idx = String(idx);
    row.textContent = s;
    row.onclick = () => articlePlayFrom(idx);
    body.appendChild(row);
  });
  updateArticleUI();
}

function updateArticleUI() {
  const total = articleData.sentences.length;
  $("car-counter").textContent = `${Math.min(carIndex + 1, total)} / ${total}`;
  $("car-progress-fill").style.width = total > 0 ? `${((carIndex + 1) / total) * 100}%` : "0%";
  const playSpan = $("btn-car-play").querySelector("span");
  if (playSpan) playSpan.textContent = carPlaying ? "暂停朗读" : "开始随车听";
  const rows = document.querySelectorAll("#article-body .sent-row");
  rows.forEach((el, idx) => {
    el.classList.toggle("active", idx === carIndex);
    const key = `${carVoice}|${selectedVariant}|${idx}`;
    el.classList.toggle("prefetched", carCache.has(key));
  });
  const activeEl = document.querySelector("#article-body .sent-row.active");
  if (activeEl && carPlaying) activeEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
  if (articleData.sentences[carIndex]) $("car-now").textContent = articleData.sentences[carIndex];
}

function updateMediaSession() {
  if (!("mediaSession" in navigator)) return;
  try {
    navigator.mediaSession.metadata = new MediaMetadata({
      title: articleData.title,
      artist: `Chotu-TTS v0.3 (${carVoice})`,
      album: `第 ${carIndex + 1} / ${articleData.sentences.length} 句`,
    });
    navigator.mediaSession.playbackState = carPlaying ? "playing" : "paused";
    navigator.mediaSession.setActionHandler("play", () => { if (!carPlaying) articlePlayFrom(carIndex); });
    navigator.mediaSession.setActionHandler("pause", () => articleStop(true));
    navigator.mediaSession.setActionHandler("previoustrack", () => articlePlayFrom(Math.max(0, carIndex - 1)));
    navigator.mediaSession.setActionHandler("nexttrack", () => articlePlayFrom(Math.min(articleData.sentences.length - 1, carIndex + 1)));
  } catch (_) {}
}

async function getSentencePcm(idx) {
  const key = `${carVoice}|${selectedVariant}|${idx}`;
  if (carCache.has(key)) return { pcm: carCache.get(key), cached: true };
  const res = await requestFullPcm(articleData.sentences[idx], carVoice);
  carCache.set(key, res.pcm);
  updateArticleUI();
  return { pcm: res.pcm, cached: false, totalMs: res.totalMs, xrt: res.xrt };
}

function articleStop(keepIndex = true) {
  carSession += 1;
  carPlaying = false;
  stopAudio();
  if (!keepIndex) carIndex = 0;
  updateArticleUI();
  updateMediaSession();
}

async function articlePlayFrom(startIdx) {
  stopAllModes();
  ensureAudioCtx();
  carIndex = Math.max(0, Math.min(startIdx, articleData.sentences.length - 1));
  carPlaying = true;
  const mySession = ++carSession;
  updateArticleUI();
  updateMediaSession();

  while (carPlaying && mySession === carSession && carIndex < articleData.sentences.length) {
    updateArticleUI();
    updateMediaSession();
    setStatus("busy", `随车听 · 第 ${carIndex + 1}/${articleData.sentences.length} 句…`);

    const cur = await getSentencePcm(carIndex);
    if (!carPlaying || mySession !== carSession) break;

    if (!cur.cached && cur.totalMs != null) {
      $("car-telemetry").textContent =
        `第 ${carIndex + 1} 句本地合成耗时 ${cur.totalMs.toFixed(0)} ms（${cur.xrt.toFixed(1)}× RT），下一句正在后台静默预合成…`;
    } else {
      $("car-telemetry").textContent =
        `第 ${carIndex + 1} 句命中后台预合成缓存（0 ms 切换延迟），支持锁屏与车载按键控制。`;
    }

    if (carIndex + 1 < articleData.sentences.length) {
      void getSentencePcm(carIndex + 1);
    }

    setStatus("ready", `随车听播放中 (${carIndex + 1}/${articleData.sentences.length}, ${carRate}×)`);
    await playBufferAsync(cur.pcm, carRate, 180);
    if (!carPlaying || mySession !== carSession) break;
    carIndex += 1;
  }

  if (mySession === carSession) {
    carPlaying = false;
    if (carIndex >= articleData.sentences.length) carIndex = 0;
    updateArticleUI();
    updateMediaSession();
    setStatus("ready", "文章播报完成");
  }
}

$("btn-car-play").onclick = () => { if (carPlaying) articleStop(true); else articlePlayFrom(carIndex); };
$("btn-car-prev").onclick = () => articlePlayFrom(Math.max(0, carIndex - 1));
$("btn-car-next").onclick = () => articlePlayFrom(Math.min(articleData.sentences.length - 1, carIndex + 1));

$("btn-article-sample-zh").onclick = () => {
  articleStop(false);
  articleData = SAMPLE_ARTICLES.zh;
  carVoice = articleData.defaultVoice;
  syncCarSegs();
  $("btn-article-sample-zh").classList.add("active");
  $("btn-article-sample-en").classList.remove("active");
  renderArticle();
};
$("btn-article-sample-en").onclick = () => {
  articleStop(false);
  articleData = SAMPLE_ARTICLES.en;
  carVoice = articleData.defaultVoice;
  syncCarSegs();
  $("btn-article-sample-en").classList.add("active");
  $("btn-article-sample-zh").classList.remove("active");
  renderArticle();
};
$("btn-article-custom-toggle").onclick = () => {
  const wrap = $("article-custom-wrap");
  wrap.style.display = wrap.style.display === "none" ? "block" : "none";
};
$("btn-article-cancel-custom").onclick = () => { $("article-custom-wrap").style.display = "none"; };
$("btn-article-load-custom").onclick = () => {
  const txt = $("article-custom-input").value.trim();
  if (!txt) return;
  const sents = splitArticleSentences(txt);
  if (!sents.length) return;
  articleStop(false);
  carCache.clear();
  articleData = { title: "自定义文章随车听", meta: `共 ${sents.length} 句 · 100% 浏览器本地分句`, defaultVoice: carVoice, sentences: sents };
  $("article-custom-wrap").style.display = "none";
  renderArticle();
  articlePlayFrom(0);
};

function syncCarSegs() {
  for (const b of document.querySelectorAll("[data-car-voice]")) b.classList.toggle("active", b.dataset.carVoice === carVoice);
  for (const b of document.querySelectorAll("[data-car-rate]")) b.classList.toggle("active", Number(b.dataset.carRate) === carRate);
}
for (const b of document.querySelectorAll("[data-car-voice]")) {
  b.onclick = () => { carVoice = b.dataset.carVoice; syncCarSegs(); updateArticleUI(); };
}
for (const b of document.querySelectorAll("[data-car-rate]")) {
  b.onclick = () => { carRate = Number(b.dataset.carRate); syncCarSegs(); };
}

// ==================== SECTION 3: FIXED SENTENCE-BOUNDARY LLM STREAMING ====================

let llmIdx = 0;
let llmTimer = null;
let llmRunId = 0;

function llmStop() {
  llmRunId += 1;
  if (llmTimer) { clearInterval(llmTimer); llmTimer = null; }
  $("btn-llm-stop").disabled = true;
  $("btn-llm-start").disabled = false;
}

function renderLlmQueue(items) {
  const el = $("llm-queue");
  el.innerHTML = "";
  for (const it of items) {
    const row = document.createElement("div");
    row.className = "queue-item" + (it.state === "playing" ? " is-playing" : "");
    const cls =
      it.state === "playing" ? "q-playing" :
      it.state === "ready" ? "q-ready" :
      it.state === "synth" ? "q-synth" : "q-done";
    const label =
      it.state === "playing" ? "正在播报" :
      it.state === "ready" ? `已就绪 · ${it.ms.toFixed(0)} ms` :
      it.state === "synth" ? "合成中…" : "已完成";
    row.innerHTML = `<span>${it.text}</span><span class="q-badge ${cls}">${label}</span>`;
    el.appendChild(row);
  }
}

async function startLlmDemo(demoIdx = llmIdx) {
  stopAllModes();
  ensureAudioCtx();
  llmIdx = demoIdx;
  for (const b of document.querySelectorAll("[data-llm-prompt]")) {
    b.classList.toggle("active", Number(b.dataset.llmPrompt) === demoIdx);
  }
  const demo = LLM_DEMOS[demoIdx];
  const myRun = ++llmRunId;
  $("btn-llm-start").disabled = true;
  $("btn-llm-stop").disabled = false;
  $("llm-user-msg").textContent = demo.prompt;
  const aiEl = $("llm-ai-msg");
  aiEl.style.color = "var(--ink)";
  aiEl.innerHTML = '<span class="llm-cursor"></span>';
  $("llm-latency-badge").textContent = "";

  const chars = [...demo.answer];
  let cursor = 0;
  let sentenceBuf = "";
  const queueItems = [];
  let playIdx = 0;
  let playbackActive = false;
  let firstSpeechAt = null;
  const tDemoStart = performance.now();

  async function drainAudio() {
    if (playbackActive) return;
    playbackActive = true;
    while (playIdx < queueItems.length && queueItems[playIdx].pcm && myRun === llmRunId) {
      const item = queueItems[playIdx];
      item.state = "playing";
      renderLlmQueue(queueItems);
      if (firstSpeechAt === null) {
        firstSpeechAt = performance.now() - tDemoStart;
        $("llm-latency-badge").textContent = `首句开口：${firstSpeechAt.toFixed(0)} ms（后续仍在流式生成）`;
      }
      // Natural 160 ms inter-sentence breath pause so sentences never slam together!
      await playBufferAsync(item.pcm, 1.0, 160);
      item.state = "done";
      playIdx += 1;
      renderLlmQueue(queueItems);
    }
    playbackActive = false;
    if (cursor >= chars.length && playIdx >= queueItems.length && myRun === llmRunId) {
      $("btn-llm-start").disabled = false;
      $("btn-llm-stop").disabled = true;
      setStatus("ready", "AI 流式朗读演示完成");
    }
  }

  function flushSentence(text) {
    const clean = text.trim();
    if (!clean) return;
    const item = { text: clean, state: "synth", ms: 0, pcm: null };
    queueItems.push(item);
    renderLlmQueue(queueItems);
    requestFullPcm(clean, demo.voice).then((res) => {
      if (myRun !== llmRunId) return;
      item.pcm = res.pcm;
      item.ms = res.totalMs;
      item.state = "ready";
      renderLlmQueue(queueItems);
      void drainAudio();
    });
  }

  // Exact character-by-character token emission (~60 chars/s): NEVER cuts inside numbers,
  // versions (v0.3 / 14.5 / 63.6), English words, or short comma clauses!
  llmTimer = setInterval(() => {
    if (myRun !== llmRunId) { clearInterval(llmTimer); llmTimer = null; return; }
    for (let step = 0; step < 2 && cursor < chars.length; step++) {
      const ch = chars[cursor];
      const prev = cursor > 0 ? chars[cursor - 1] : "";
      const nxt = cursor + 1 < chars.length ? chars[cursor + 1] : "";
      sentenceBuf += ch;
      cursor += 1;

      const isCjkEnd = "。！？".includes(ch);
      const isEnEnd =
        ch === "!" ||
        ch === "?" ||
        (ch === "." &&
          !(/\d/.test(prev) && /\d/.test(nxt)) &&
          !(/[A-Za-z]/.test(prev) && /\d/.test(nxt)) &&
          (nxt === "" || /\s/.test(nxt)));
      // Keep full sentences intact for natural prosody; only break at a comma if >= 90 chars.
      const isVeryLongComma = "，；;".includes(ch) && sentenceBuf.trim().length >= 90;

      if (isCjkEnd || isEnEnd || isVeryLongComma) {
        flushSentence(sentenceBuf);
        sentenceBuf = "";
      }
    }

    aiEl.innerHTML =
      chars.slice(0, cursor).join("") +
      (cursor < chars.length ? '<span class="llm-cursor"></span>' : "");

    if (cursor >= chars.length) {
      clearInterval(llmTimer);
      llmTimer = null;
      if (sentenceBuf.trim()) {
        flushSentence(sentenceBuf);
        sentenceBuf = "";
      }
    }
  }, 30);
}

for (const btn of document.querySelectorAll("[data-llm-prompt]")) {
  btn.onclick = () => startLlmDemo(Number(btn.dataset.llmPrompt));
}
$("btn-llm-start").onclick = () => startLlmDemo(llmIdx);
$("btn-llm-stop").onclick = () => { stopAllModes(); setStatus("ready", "已停止"); };

// ==================== SECTION 4: BENTO USE-CASE LAB ====================

let npcRunId = 0;

async function playQuickUtterance(text, voice, label) {
  stopAllModes();
  ensureAudioCtx();
  setStatus("busy", `正在合成 ${label || voice}…`);
  const res = await requestFullPcm(text, voice);
  setStatus("ready", `${label || voice} · ${res.ttfaMs.toFixed(1)} ms TTFA · ${res.xrt.toFixed(1)}× RT`);
  await playBufferAsync(res.pcm, 1.0);
}

function renderLab() {
  const fcWrap = $("lab-flashcards");
  fcWrap.innerHTML = "";
  for (const fc of FLASHCARDS) {
    const div = document.createElement("div");
    div.className = "scenario-row";
    div.innerHTML = `
      <div class="scenario-title">${fc.en}</div>
      <div class="scenario-body">${fc.zh}</div>
      <div class="actions" style="gap:6px;margin-top:2px">
        <button type="button" class="btn btn-sm" data-fc-en>英文 (${fc.enVoice})</button>
        <button type="button" class="btn btn-sm" data-fc-zh>中文释义</button>
        <button type="button" class="btn btn-primary btn-sm" data-fc-both>双语连读</button>
      </div>
    `;
    div.querySelector("[data-fc-en]").onclick = () => playQuickUtterance(fc.en, fc.enVoice, fc.enVoice);
    div.querySelector("[data-fc-zh]").onclick = () => playQuickUtterance(fc.zh, "zf_wenjing", "zf_wenjing");
    div.querySelector("[data-fc-both]").onclick = async () => {
      stopAllModes();
      ensureAudioCtx();
      const myRun = ++npcRunId;
      const r1 = await requestFullPcm(fc.en, fc.enVoice);
      if (myRun !== npcRunId) return;
      const p2 = requestFullPcm(fc.zh, "zf_wenjing");
      await playBufferAsync(r1.pcm, 1.0, 220);
      if (myRun !== npcRunId) return;
      const r2 = await p2;
      if (myRun !== npcRunId) return;
      await playBufferAsync(r2.pcm, 1.0);
    };
    fcWrap.appendChild(div);
  }

  const alWrap = $("lab-alerts");
  alWrap.innerHTML = "";
  for (const al of ALERTS) {
    const div = document.createElement("div");
    div.className = "scenario-row";
    div.innerHTML = `
      <div class="scenario-top">
        <span class="scenario-title">${al.badge}</span>
        <button type="button" class="btn btn-sm">10 ms 试听</button>
      </div>
      <div class="scenario-body">${al.text}</div>
    `;
    div.querySelector("button").onclick = () => playQuickUtterance(al.text, al.voice, al.badge);
    alWrap.appendChild(div);
  }

  const npcWrap = $("lab-npc");
  npcWrap.innerHTML = "";
  for (const line of NPC_SCRIPT) {
    const div = document.createElement("div");
    div.className = "scenario-row";
    div.innerHTML = `
      <div class="scenario-top">
        <span class="scenario-title">${line.role} <span class="scenario-tag">${line.badge}</span></span>
        <button type="button" class="btn btn-sm">试听</button>
      </div>
      <div class="scenario-body">${line.text}</div>
    `;
    div.querySelector("button").onclick = () => playQuickUtterance(line.text, line.voice, line.role);
    npcWrap.appendChild(div);
  }

  for (const b of document.querySelectorAll("[data-quick-text]")) {
    b.onclick = () => playQuickUtterance(b.dataset.quickText, b.dataset.quickVoice || "zf_wenjing", "本地隐私朗读");
  }
}

$("btn-npc-play-all").onclick = async () => {
  stopAllModes();
  ensureAudioCtx();
  const myRun = ++npcRunId;
  for (const line of NPC_SCRIPT) {
    if (myRun !== npcRunId) break;
    setStatus("busy", `剧情连播 · ${line.role}…`);
    const res = await requestFullPcm(line.text, line.voice);
    if (myRun !== npcRunId) break;
    setStatus("ready", `${line.role} (${line.voice}) · ${res.xrt.toFixed(1)}× RT`);
    await playBufferAsync(res.pcm, 1.0, 220);
  }
  if (myRun === npcRunId) setStatus("ready", "多人剧情播放完成");
};

$("btn-copy-sdk").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("sdk-code").textContent);
    $("btn-copy-sdk").textContent = "已复制";
    setTimeout(() => { $("btn-copy-sdk").textContent = "复制代码"; }, 1600);
  } catch (_) {}
};

// ==================== WORKER MESSAGES & CONTROLS ====================

worker.onmessage = (ev) => {
  const msg = ev.data;
  if (msg.type === "status") {
    setStatus(msg.stage, msg.text);
  } else if (msg.type === "modelReady") {
    mSize.textContent = msg.sizeLabel;
    const simdTag = msg.simd ? "SIMD128" : "WASM";
    setStatus("ready", `64 KB Pure-Rust ${simdTag} Ready`);
  } else if (msg.type === "g2p") {
    ipaEl.textContent = `[${msg.tokenCount} tokens · G2P ${msg.g2pMs.toFixed(1)} ms]  ${msg.ipa}`;
  } else if (msg.type === "chunk") {
    allChunks.push(msg.pcm);
    scheduleChunk(msg.pcm, msg.sampleRate);
    if (msg.chunkIdx === 0) mTtfa.textContent = `${msg.ttfaMs.toFixed(1)} ms`;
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
    setStatus("ready", `完成 · ${msg.totalMs.toFixed(0)} ms (${msg.xrt.toFixed(1)}× RT)`);
  } else if (msg.type === "fullAudio") {
    const p = pendingFull.get(msg.reqId);
    if (p) {
      pendingFull.delete(msg.reqId);
      p.resolve(msg);
    }
  } else if (msg.type === "cancelled") {
    isGenerating = false;
    synthBtn.disabled = false;
    setStatus("ready", "已停止");
  } else if (msg.type === "error") {
    if (msg.reqId && pendingFull.has(msg.reqId)) {
      const p = pendingFull.get(msg.reqId);
      pendingFull.delete(msg.reqId);
      p.reject(new Error(msg.message));
    }
    isGenerating = false;
    synthBtn.disabled = false;
    setStatus("error", msg.message);
  }
};

synthBtn.onclick = startSynthesize;
stopBtn.onclick = () => { stopAllModes(); setStatus("ready", "已停止"); };
replayBtn.onclick = () => {
  if (!fullPcm) return;
  stopAllModes();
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

for (const btn of document.querySelectorAll("[data-variant]")) {
  btn.onclick = () => {
    selectedVariant = btn.dataset.variant;
    for (const b of document.querySelectorAll("[data-variant]")) {
      b.classList.toggle("active", b.dataset.variant === selectedVariant);
    }
    mSize.textContent = selectedVariant === "fp32" ? "3.33 MB + 64 KB" : "0.91 MB + 64 KB";
    carCache.clear();
    worker.postMessage({ type: "init", variant: selectedVariant });
  };
}

textEl.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && !isGenerating) startSynthesize();
});

window.addEventListener("resize", () => drawWaveform(fullPcm));

// Initial render + warm load default 0.91 MB INT8 model + 64 KB Rust WASM
renderVoices();
renderPresets();
renderArticle();
renderLab();
textEl.value = PRESETS[2].text;
selectedVoice = PRESETS[2].voice;
renderVoices();
drawWaveform(null);
worker.postMessage({ type: "init", variant: selectedVariant });
