import {
  BookOpen,
  Download,
  Layers,
  Loader2,
  Play,
  RotateCcw,
  Sparkles,
  Square,
  Volume2,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { TelemetryChip, WaveformCanvas } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { concatFloat32, encodeWav, normalizeHeadroom } from "../../lib/audio";
import type { PluginWorkspaceProps } from "../types";

interface VoiceSpec {
  id: string;
  name: string;
  group: "zh" | "en";
  badge: string;
}

const VOICES: readonly VoiceSpec[] = [
  { id: "zf_wenjing", name: "文静 (zf_wenjing)", group: "zh", badge: "ZH+EN F" },
  { id: "zm_zheyuan", name: "哲远 (zm_zheyuan)", group: "zh", badge: "ZH+EN M" },
  { id: "af_heart", name: "Heart (af_heart)", group: "en", badge: "US F" },
  { id: "am_adam", name: "Adam (am_adam)", group: "en", badge: "US M" },
  { id: "af_bella", name: "Bella (af_bella)", group: "en", badge: "US F" },
  { id: "af_nicole", name: "Nicole (af_nicole)", group: "en", badge: "US F" },
  { id: "am_fenrir", name: "Fenrir (am_fenrir)", group: "en", badge: "US M" },
  { id: "am_michael", name: "Michael (am_michael)", group: "en", badge: "US M" },
  { id: "bf_emma", name: "Emma (bf_emma)", group: "en", badge: "UK F" },
  { id: "bm_lewis", name: "Lewis (bm_lewis)", group: "en", badge: "UK M" },
];

const PRESETS = [
  {
    label: { en: "ZH Prose", zh: "女声散文" },
    voice: "zf_wenjing",
    text: "清晨的阳光透过窗帘洒在书桌上，空气中飘散着淡淡的咖啡香气，新的一天充满了希望。",
  },
  {
    label: { en: "ZH Broadcast", zh: "男声播报" },
    voice: "zm_zheyuan",
    text: "各位听众晚上好，欢迎收听今天的科技早知道。现在为您播报最新行业动态。",
  },
  {
    label: { en: "ZH+EN Tech", zh: "中英科技混读" },
    voice: "zf_wenjing",
    text: "我们用 Rust 在苹果 M5 Pro 上实测了 Tensa-Zoo 的新模型，首包延迟不到 10 毫秒，实时率超过四十倍。",
  },
  {
    label: { en: "AI Stack Test", zh: "AI 术语混读" },
    voice: "zm_zheyuan",
    text: "我们用 Rust 和 Tensa 在 A100 GPU 上训练 LoRA，导出 Safetensors，编译成 64 KB WebAssembly SIMD 引擎。",
  },
  {
    label: { en: "English Studio", zh: "纯英文朗读" },
    voice: "af_heart",
    text: "The quick brown fox jumps over the lazy dog, and streams neural speech offline in your browser with ten-millisecond latency.",
  },
];

const ARTICLES = {
  zh: {
    title: "把神经语音合成塞进 64 KB WebAssembly：端侧 TTS 的拐点",
    voice: "zf_wenjing",
    sentences: [
      "过去几年，想在网页里给博客或产品加上自然的语音朗读，要么支付昂贵的云端接口费用，要么忍受浏览器自带的机械系统语音。",
      "现在，借助 Chotu-TTS v0.3 的 80 Hz 声码器架构，我们用纯 Rust 把整套推理核编译成了仅 64 KB 的 WebAssembly SIMD 二进制文件。",
      "引擎加上 909 KB 的中英双语量化权重，首屏总体积不到 1 MB，首包延迟只有大约 10 毫秒，生成速度超过实时的 40 倍。",
      "这意味着你可以把任意技术博客、电子书或每日简报变成零成本、离线可用的私人播客，隐私文本永远留在浏览器本地。",
    ],
  },
  en: {
    title: "Sub-1 MB Neural Speech in Every Browser Tab",
    voice: "af_heart",
    sentences: [
      "Most web applications treat text-to-speech as an expensive cloud API call, adding latency and sending private user text to third-party servers.",
      "With a 64 KB pure-Rust WebAssembly SIMD engine and 909 KB quantized weights, neural speech synthesis now fits inside the budget of a single hero image.",
      "Because synthesis runs locally at over forty times real-time, an article reader can silently prefetch the next sentence while you listen to the current one.",
    ],
  },
};

const LLM_DEMO = {
  prompt: {
    en: "Why compile neural TTS directly into 64 KB Rust WASM?",
    zh: "为什么把神经 TTS 直接编译成 64 KB 纯 Rust WASM？",
  },
  voice: "zf_wenjing",
  answer: {
    en: "Three reasons. First, a generic ONNX Runtime adds 14.5 megabytes before you even load weights, whereas our dedicated Rust SIMD kernel is just 64 kilobytes. Second, 10-millisecond time-to-first-audio enables instant streaming speech for local AI agents. Third, zero cloud cost and complete privacy.",
    zh: "核心优势有三点。第一是极致轻量，通用 ONNX Runtime 光运行时就要 14.5 MB，而我们用纯 Rust 编写的专用 SIMD 引擎只有 64 KB。第二是 10 毫秒极速开口，非常适合流式 AI 对话与博客随车听。第三是零服务器成本与百分百本地隐私。",
  },
};

const NPC_DIALOGUE = [
  {
    role: "Mission Commander",
    voice: "zm_zheyuan",
    text: "注意，探索号已进入近地轨道，全员准备接收传感器遥测数据。",
  },
  {
    role: "AI Navigator",
    voice: "zf_wenjing",
    text: "收到，所有推进器温度正常，正在为您规划最佳着陆窗口。",
  },
  {
    role: "Flight Specialist",
    voice: "bf_emma",
    text: "Telemetry looks clean across all channels. Ready for final descent.",
  },
  {
    role: "Deep Space Pilot",
    voice: "am_fenrir",
    text: "Copy that. Engaging thrusters now, hold tight everyone!",
  },
];

type SubTab = "playground" | "reader" | "llm" | "scenarios";

interface FullAudioResult {
  pcm: Float32Array;
  audioSec: number;
  ttfaMs: number;
  totalMs: number;
  xrt: number;
  ipa: string;
}

export function ChotuTtsWorkspace(_props: PluginWorkspaceProps) {
  const { lang, t } = usePrefs();
  const [subTab, setSubTab] = useState<SubTab>("playground");
  const [variant, setVariant] = useState<"i8" | "fp32">("i8");
  const [voice, setVoice] = useState("zf_wenjing");
  const [text, setText] = useState(
    lang === "zh"
      ? "我们用纯 Rust 把整套中英双语神经语音引擎压进了 64 KB 的 WebAssembly，打开网页 10 毫秒即可开口朗读。"
      : "We compiled a complete bilingual neural TTS engine into 64 KB of pure Rust WebAssembly with 10 ms time-to-first-audio.",
  );

  const [statusStage, setStatusStage] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState("Initializing 64 KB WASM SIMD128...");
  const [isGenerating, setIsGenerating] = useState(false);
  const [ipa, setIpa] = useState("");
  const [pcm, setPcm] = useState<Float32Array | null>(null);
  const [metrics, setMetrics] = useState({
    ttfa: "—",
    xrt: "—",
    dur: "—",
    size: "0.91 MB + 64 KB WASM",
  });

  // Reader state
  const [articleLang, setArticleLang] = useState<"zh" | "en">("zh");
  const [activeSentenceIdx, setActiveSentenceIdx] = useState<number>(-1);
  const readerRunRef = useRef(0);

  // LLM stream state
  const [llmText, setLlmText] = useState("");
  const [llmRunning, setLlmRunning] = useState(false);
  const llmRunRef = useRef(0);

  // Scenarios state
  const [activeNpcIdx, setActiveNpcIdx] = useState(-1);
  const npcRunRef = useRef(0);

  const workerRef = useRef<Worker | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const limiterRef = useRef<DynamicsCompressorNode | null>(null);
  const nextPlayTimeRef = useRef(0);
  const activeSourcesRef = useRef<AudioBufferSourceNode[]>([]);
  const chunksRef = useRef<Float32Array[]>([]);
  const reqIdRef = useRef(0);
  const pendingFullRef = useRef(
    new Map<number, { resolve: (r: FullAudioResult) => void; reject: (e: Error) => void }>(),
  );

  const ensureAudioCtx = useCallback(() => {
    if (!audioCtxRef.current) {
      const Ctx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new Ctx({ sampleRate: 24000 });
      const limiter = ctx.createDynamicsCompressor();
      limiter.threshold.value = -1.5;
      limiter.knee.value = 3.0;
      limiter.ratio.value = 20.0;
      limiter.attack.value = 0.001;
      limiter.release.value = 0.04;
      limiter.connect(ctx.destination);
      audioCtxRef.current = ctx;
      limiterRef.current = limiter;
    }
    if (audioCtxRef.current.state === "suspended") {
      void audioCtxRef.current.resume();
    }
    return audioCtxRef.current;
  }, []);

  const stopAudio = useCallback(() => {
    for (const s of activeSourcesRef.current) {
      try {
        s.onended = null;
        s.stop();
      } catch {}
    }
    activeSourcesRef.current = [];
    nextPlayTimeRef.current = 0;
  }, []);

  const scheduleChunk = useCallback(
    (chunk: Float32Array, sampleRate = 24000) => {
      const ctx = ensureAudioCtx();
      const safe = normalizeHeadroom(chunk);
      const buf = ctx.createBuffer(1, safe.length, sampleRate);
      buf.getChannelData(0).set(safe);
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(limiterRef.current ?? ctx.destination);
      const now = ctx.currentTime;
      const startAt = Math.max(now + 0.008, nextPlayTimeRef.current);
      src.start(startAt);
      nextPlayTimeRef.current = startAt + buf.duration;
      activeSourcesRef.current.push(src);
      src.onended = () => {
        activeSourcesRef.current = activeSourcesRef.current.filter((x) => x !== src);
      };
      return buf.duration;
    },
    [ensureAudioCtx],
  );

  const playBufferWait = useCallback(
    (bufPcm: Float32Array) =>
      new Promise<void>((resolve) => {
        if (bufPcm.length === 0) {
          resolve();
          return;
        }
        const ctx = ensureAudioCtx();
        const safe = normalizeHeadroom(bufPcm);
        const buf = ctx.createBuffer(1, safe.length, 24000);
        buf.getChannelData(0).set(safe);
        const src = ctx.createBufferSource();
        src.buffer = buf;
        src.connect(limiterRef.current ?? ctx.destination);
        activeSourcesRef.current.push(src);
        src.onended = () => {
          activeSourcesRef.current = activeSourcesRef.current.filter((x) => x !== src);
          resolve();
        };
        src.start();
      }),
    [ensureAudioCtx],
  );

  const stopAll = useCallback(() => {
    workerRef.current?.postMessage({ type: "cancel" });
    stopAudio();
    setIsGenerating(false);
    readerRunRef.current += 1;
    setActiveSentenceIdx(-1);
    llmRunRef.current += 1;
    setLlmRunning(false);
    npcRunRef.current += 1;
    setActiveNpcIdx(-1);
  }, [stopAudio]);

  const requestFull = useCallback(
    (reqText: string, reqVoice: string) => {
      const reqId = ++reqIdRef.current;
      return new Promise<FullAudioResult>((resolve, reject) => {
        pendingFullRef.current.set(reqId, { resolve, reject });
        workerRef.current?.postMessage({
          type: "synthesizeFull",
          reqId,
          text: reqText,
          voice: reqVoice,
          variant,
        });
      });
    },
    [variant],
  );

  useEffect(() => {
    const worker = new Worker("./workers/chotu-worker.js", { type: "module" });
    workerRef.current = worker;

    worker.onmessage = (ev: MessageEvent) => {
      const msg = ev.data;
      if (msg.type === "status") {
        setStatusStage(msg.stage);
        setStatusMsg(msg.text);
      } else if (msg.type === "modelReady") {
        setMetrics((m) => ({ ...m, size: msg.sizeLabel }));
        setStatusStage("ready");
        setStatusMsg(
          `Ready · 64 KB WASM ${msg.simd ? "SIMD128" : "scalar"} (${msg.loadMs.toFixed(0)} ms)`,
        );
      } else if (msg.type === "g2p") {
        setIpa(msg.ipa);
      } else if (msg.type === "chunk") {
        const chunk = msg.pcm as Float32Array;
        chunksRef.current.push(chunk);
        scheduleChunk(chunk, msg.sampleRate || 24000);
        if (msg.chunkIdx === 0) {
          setMetrics((m) => ({ ...m, ttfa: `${msg.ttfaMs.toFixed(1)} ms` }));
        }
        setPcm(concatFloat32(chunksRef.current));
      } else if (msg.type === "done") {
        setIsGenerating(false);
        setMetrics((m) => ({
          ...m,
          ttfa: `${msg.ttfaMs.toFixed(1)} ms`,
          xrt: `${msg.xrt.toFixed(1)}× RT`,
          dur: `${msg.audioSec.toFixed(2)} s`,
        }));
      } else if (msg.type === "cancelled") {
        setIsGenerating(false);
      } else if (msg.type === "fullAudio") {
        const p = pendingFullRef.current.get(msg.reqId);
        if (p) {
          pendingFullRef.current.delete(msg.reqId);
          p.resolve(msg as FullAudioResult);
        }
      } else if (msg.type === "error") {
        if (msg.reqId && pendingFullRef.current.has(msg.reqId)) {
          const p = pendingFullRef.current.get(msg.reqId);
          pendingFullRef.current.delete(msg.reqId);
          p?.reject(new Error(msg.message));
        } else {
          setStatusStage("error");
          setStatusMsg(msg.message);
          setIsGenerating(false);
        }
      }
    };

    worker.postMessage({ type: "init", variant: "i8" });
    return () => {
      stopAll();
      worker.terminate();
      workerRef.current = null;
      audioCtxRef.current?.close();
      audioCtxRef.current = null;
    };
  }, [scheduleChunk, stopAll]);

  const handleVariantChange = (next: "i8" | "fp32") => {
    setVariant(next);
    setStatusStage("loading");
    setStatusMsg(next === "fp32" ? "Switching to FP32 lossless..." : "Switching to INT8 909 KB...");
    workerRef.current?.postMessage({ type: "init", variant: next });
  };

  const handleSynthesize = (overrideText?: string, overrideVoice?: string) => {
    stopAll();
    ensureAudioCtx();
    chunksRef.current = [];
    setPcm(null);
    setIsGenerating(true);
    workerRef.current?.postMessage({
      type: "synthesize",
      text: overrideText ?? text,
      voice: overrideVoice ?? voice,
      variant,
    });
  };

  const handleReplay = () => {
    if (!pcm || pcm.length === 0) return;
    stopAudio();
    scheduleChunk(pcm, 24000);
  };

  const handleDownload = () => {
    if (!pcm || pcm.length === 0) return;
    const blob = encodeWav(pcm, 24000);
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `chotu-tts-${voice}.wav`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const handleReadArticle = async () => {
    stopAll();
    ensureAudioCtx();
    const runId = ++readerRunRef.current;
    const art = ARTICLES[articleLang];
    let nextPromise: Promise<FullAudioResult> | null = requestFull(art.sentences[0], art.voice);

    for (let i = 0; i < art.sentences.length; i++) {
      if (runId !== readerRunRef.current || !nextPromise) break;
      setActiveSentenceIdx(i);
      const cur = await nextPromise;
      if (runId !== readerRunRef.current) break;
      nextPromise =
        i + 1 < art.sentences.length ? requestFull(art.sentences[i + 1], art.voice) : null;
      setPcm(cur.pcm);
      setMetrics((m) => ({
        ...m,
        ttfa: `${cur.ttfaMs.toFixed(1)} ms`,
        xrt: `${cur.xrt.toFixed(1)}× RT`,
        dur: `${cur.audioSec.toFixed(2)} s`,
      }));
      await playBufferWait(cur.pcm);
    }
    if (runId === readerRunRef.current) setActiveSentenceIdx(-1);
  };

  const handleLlmStream = async () => {
    stopAll();
    ensureAudioCtx();
    const runId = ++llmRunRef.current;
    setLlmRunning(true);
    setLlmText("");

    const fullAnswer = lang === "zh" ? LLM_DEMO.answer.zh : LLM_DEMO.answer.en;
    const llmVoice = lang === "zh" ? "zf_wenjing" : "af_heart";
    const sentences = fullAnswer
      .split(/(?<=[。.!?])/)
      .map((s) => s.trim())
      .filter(Boolean);

    let revealed = "";
    let playChain = Promise.resolve();

    for (const sentence of sentences) {
      if (runId !== llmRunRef.current) break;
      // Start synthesizing as soon as the sentence finishes streaming tokens
      for (const ch of sentence) {
        if (runId !== llmRunRef.current) break;
        revealed += ch;
        setLlmText(revealed);
        await new Promise((r) => setTimeout(r, lang === "zh" ? 18 : 8));
      }
      if (runId !== llmRunRef.current) break;
      const audioPromise = requestFull(sentence, llmVoice);
      playChain = playChain.then(async () => {
        if (runId !== llmRunRef.current) return;
        const res = await audioPromise;
        if (runId !== llmRunRef.current) return;
        setPcm(res.pcm);
        setMetrics((m) => ({
          ...m,
          ttfa: `${res.ttfaMs.toFixed(1)} ms`,
          xrt: `${res.xrt.toFixed(1)}× RT`,
          dur: `${res.audioSec.toFixed(2)} s`,
        }));
        await playBufferWait(res.pcm);
      });
    }
    await playChain;
    if (runId === llmRunRef.current) setLlmRunning(false);
  };

  const handlePlayNpc = async () => {
    stopAll();
    ensureAudioCtx();
    const runId = ++npcRunRef.current;
    for (let i = 0; i < NPC_DIALOGUE.length; i++) {
      if (runId !== npcRunRef.current) break;
      setActiveNpcIdx(i);
      const line = NPC_DIALOGUE[i];
      const res = await requestFull(line.text, line.voice);
      if (runId !== npcRunRef.current) break;
      setPcm(res.pcm);
      await playBufferWait(res.pcm);
    }
    if (runId === npcRunRef.current) setActiveNpcIdx(-1);
  };

  return (
    <div className="flex h-full w-full flex-col gap-5 p-5 lg:p-6">
      {/* Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-hairline pb-4">
        <div>
          <div className="flex items-center gap-2.5">
            <h1 className="text-xl font-semibold tracking-tight text-ink">
              Chotu-TTS v0.3 · {t({ en: "Bilingual Streaming Speech", zh: "中英双语流式语音合成" })}
            </h1>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-hairline bg-surface-soft px-2.5 py-0.5 font-mono text-xs text-ink-muted">
              <span
                className={`h-2 w-2 rounded-full ${
                  statusStage === "ready"
                    ? "bg-emerald-brand"
                    : statusStage === "error"
                      ? "bg-red-500"
                      : "animate-pulse bg-accent"
                }`}
              />
              {statusMsg}
            </span>
          </div>
          <p className="mt-1 text-sm text-ink-muted">
            {t({
              en: "64 KB pure-Rust wasm32+simd128 engine + 909 KB quantized weights · 10 voices (896 B each) · Zero backend",
              zh: "64 KB 纯 Rust wasm32+simd128 引擎 + 909 KB 量化权重 · 10 个外部音色（各 896 B）· 全程浏览器本地运行",
            })}
          </p>
        </div>

        {/* Precision Selector */}
        <div className="inline-flex rounded-xl border border-hairline bg-surface-soft p-1 text-xs font-medium">
          <button
            type="button"
            onClick={() => handleVariantChange("i8")}
            className={`cursor-pointer rounded-lg px-3 py-1.5 transition ${
              variant === "i8"
                ? "bg-surface text-ink shadow-xs"
                : "text-ink-muted hover:text-ink"
            }`}
          >
            INT8 · 909 KB
          </button>
          <button
            type="button"
            onClick={() => handleVariantChange("fp32")}
            className={`cursor-pointer rounded-lg px-3 py-1.5 transition ${
              variant === "fp32"
                ? "bg-surface text-ink shadow-xs"
                : "text-ink-muted hover:text-ink"
            }`}
          >
            FP32 · 3.33 MB
          </button>
        </div>
      </div>

      {/* Mode Sub-tabs */}
      <div className="flex flex-wrap items-center gap-2">
        {(
          [
            { id: "playground", icon: Volume2, label: { en: "Playground", zh: "自由合成" } },
            { id: "reader", icon: BookOpen, label: { en: "Article Reader", zh: "长文随车听" } },
            { id: "llm", icon: Sparkles, label: { en: "LLM Streaming", zh: "流式 AI 朗读" } },
            { id: "scenarios", icon: Layers, label: { en: "Multi-Voice NPC", zh: "多角色对话" } },
          ] as const
        ).map((tab) => {
          const Icon = tab.icon;
          const active = subTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => setSubTab(tab.id)}
              className={`inline-flex cursor-pointer items-center gap-2 rounded-xl border px-3.5 py-2 text-xs font-medium transition ${
                active
                  ? "border-accent/50 bg-accent/10 text-accent"
                  : "border-hairline bg-surface text-ink-muted hover:text-ink"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {t(tab.label)}
            </button>
          );
        })}
      </div>

      {/* Telemetry Strip */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <TelemetryChip label={t({ en: "First Audio (TTFA)", zh: "首包延迟 (TTFA)" })} value={metrics.ttfa} accent="accent" />
        <TelemetryChip label={t({ en: "Speed", zh: "实时倍率" })} value={metrics.xrt} accent="emerald" />
        <TelemetryChip label={t({ en: "Audio Duration", zh: "音频时长" })} value={metrics.dur} accent="metal" />
        <TelemetryChip label={t({ en: "Total Footprint", zh: "权重 + WASM" })} value={metrics.size} />
      </div>

      {/* PLAYGROUND */}
      {subTab === "playground" && (
        <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
          {/* Left: Text + Presets + Waveform */}
          <div className="flex flex-col gap-4 rounded-2xl border border-hairline bg-surface p-5 xl:col-span-8">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-ink-faint">
                {t({ en: "Input Text (Chinese / English / Code-Switching)", zh: "输入文本（中文 / 英文 / 中英混读）" })}
              </span>
              <div className="flex flex-wrap gap-1.5">
                {PRESETS.map((p, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => {
                      setVoice(p.voice);
                      setText(p.text);
                      handleSynthesize(p.text, p.voice);
                    }}
                    className="cursor-pointer rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 text-xs text-ink-muted transition hover:border-accent/40 hover:text-ink"
                  >
                    {t(p.label)}
                  </button>
                ))}
              </div>
            </div>

            <textarea
              value={text}
              onChange={(e) => setText(e.target.value)}
              rows={4}
              placeholder={t({
                en: "Type Chinese, English, or mixed technical text...",
                zh: "输入中文、英文或中英混读文本...",
              })}
              className="w-full resize-y rounded-xl border border-hairline bg-paper px-4 py-3 text-sm leading-relaxed text-ink outline-none transition focus:border-accent"
            />

            <div className="flex flex-wrap items-center gap-2.5">
              <button
                type="button"
                disabled={isGenerating || statusStage === "loading"}
                onClick={() => handleSynthesize()}
                className="inline-flex cursor-pointer items-center gap-2 rounded-xl bg-accent px-4 py-2.5 text-sm font-medium text-white transition hover:bg-accent-hover disabled:cursor-not-allowed disabled:opacity-50"
              >
                {isGenerating ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
                {isGenerating
                  ? t({ en: "Streaming...", zh: "流式合成中..." })
                  : t({ en: "Synthesize & Stream", zh: "流式合成并播放" })}
              </button>
              <button
                type="button"
                onClick={stopAll}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2.5 text-xs font-medium text-ink-muted transition hover:text-ink"
              >
                <Square className="h-3.5 w-3.5" />
                {t({ en: "Stop", zh: "停止" })}
              </button>
              <button
                type="button"
                disabled={!pcm}
                onClick={handleReplay}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2.5 text-xs font-medium text-ink-muted transition hover:text-ink disabled:opacity-40"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                {t({ en: "Replay", zh: "重播" })}
              </button>
              <button
                type="button"
                disabled={!pcm}
                onClick={handleDownload}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2.5 text-xs font-medium text-ink-muted transition hover:text-ink disabled:opacity-40"
              >
                <Download className="h-3.5 w-3.5" />
                WAV
              </button>
            </div>

            <WaveformCanvas pcm={pcm} active={isGenerating} height={92} />

            {ipa && (
              <div className="rounded-xl border border-hairline bg-paper px-3.5 py-2.5">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-ink-faint">
                  {t({ en: "Bilingual G2P · IPA Phonemes (Zero-Diff Vocab)", zh: "双语前端 · IPA 音素序列" })}
                </div>
                <div className="mt-1 break-all font-mono text-xs text-ink-muted">{ipa}</div>
              </div>
            )}
          </div>

          {/* Right: 10 Voices */}
          <div className="flex flex-col gap-3 rounded-2xl border border-hairline bg-surface p-5 xl:col-span-4">
            <div className="text-xs font-semibold uppercase tracking-wider text-ink-faint">
              {t({ en: "10 Speaker Embeddings (896 B each)", zh: "10 个音色向量（各 896 B）" })}
            </div>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 xl:grid-cols-1">
              {VOICES.map((v) => {
                const selected = v.id === voice;
                return (
                  <button
                    key={v.id}
                    type="button"
                    onClick={() => setVoice(v.id)}
                    className={`flex cursor-pointer items-center justify-between rounded-xl border px-3 py-2 text-left transition ${
                      selected
                        ? "border-accent bg-accent/10 text-ink"
                        : "border-hairline bg-surface-soft/50 text-ink-muted hover:border-hairline hover:bg-surface-soft hover:text-ink"
                    }`}
                  >
                    <span className="text-xs font-medium">{v.name}</span>
                    <span
                      className={`rounded-md px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                        v.group === "zh"
                          ? "bg-accent/15 text-accent"
                          : "bg-metal-brand/15 text-metal-brand"
                      }`}
                    >
                      {v.badge}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* ARTICLE READER */}
      {subTab === "reader" && (
        <div className="flex flex-col gap-4 rounded-2xl border border-hairline bg-surface p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="font-editorial text-lg font-semibold text-ink">
                {ARTICLES[articleLang].title}
              </h2>
              <p className="text-xs text-ink-muted">
                {t({
                  en: "Lookahead sentence prefetching — zero gaps between sentences",
                  zh: "自动预取下一句音频——句间无缝衔接，支持通勤免看屏收听",
                })}
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setArticleLang(articleLang === "zh" ? "en" : "zh")}
                className="cursor-pointer rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs font-medium text-ink"
              >
                {articleLang === "zh" ? "Switch to English Article" : "切换中文专栏"}
              </button>
              <button
                type="button"
                onClick={handleReadArticle}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl bg-accent px-4 py-2 text-xs font-medium text-white hover:bg-accent-hover"
              >
                <Play className="h-3.5 w-3.5" />
                {t({ en: "Start Reading", zh: "开始连续朗读" })}
              </button>
              <button
                type="button"
                onClick={stopAll}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs font-medium text-ink-muted"
              >
                <Square className="h-3.5 w-3.5" />
                {t({ en: "Stop", zh: "停止" })}
              </button>
            </div>
          </div>
          <div className="space-y-2.5">
            {ARTICLES[articleLang].sentences.map((s, idx) => (
              <div
                key={idx}
                className={`rounded-xl border px-4 py-3 text-sm leading-relaxed transition ${
                  activeSentenceIdx === idx
                    ? "border-accent bg-accent/10 text-ink"
                    : "border-hairline bg-paper text-ink-muted"
                }`}
              >
                {s}
              </div>
            ))}
          </div>
          <WaveformCanvas pcm={pcm} active={activeSentenceIdx >= 0} height={68} />
        </div>
      )}

      {/* LLM STREAM */}
      {subTab === "llm" && (
        <div className="flex flex-col gap-4 rounded-2xl border border-hairline bg-surface p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="text-xs font-semibold uppercase tracking-wider text-ink-faint">
                {t({ en: "Sentence-Boundary Streaming LLM → TTS", zh: "大模型流式吐字 → 句界实时朗读" })}
              </div>
              <div className="mt-1 text-sm font-medium text-ink">{t(LLM_DEMO.prompt)}</div>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={llmRunning}
                onClick={handleLlmStream}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl bg-accent px-4 py-2 text-xs font-medium text-white hover:bg-accent-hover disabled:opacity-50"
              >
                <Sparkles className="h-3.5 w-3.5" />
                {t({ en: "Simulate Stream", zh: "开始流式回答并朗读" })}
              </button>
              <button
                type="button"
                onClick={stopAll}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs font-medium text-ink-muted"
              >
                <Square className="h-3.5 w-3.5" />
                {t({ en: "Stop", zh: "停止" })}
              </button>
            </div>
          </div>
          <div className="min-h-28 rounded-xl border border-hairline bg-paper p-4 text-sm leading-relaxed text-ink">
            {llmText || (
              <span className="text-ink-faint">
                {t({
                  en: "Click 'Simulate Stream' to watch tokens arrive and trigger real-time WASM TTS on each sentence boundary.",
                  zh: "点击「开始流式回答并朗读」，体验大模型边吐字、浏览器边合成朗读的低延迟流水线。",
                })}
              </span>
            )}
          </div>
          <WaveformCanvas pcm={pcm} active={llmRunning} height={68} />
        </div>
      )}

      {/* MULTI-VOICE NPC */}
      {subTab === "scenarios" && (
        <div className="flex flex-col gap-4 rounded-2xl border border-hairline bg-surface p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="text-sm font-semibold text-ink">
                {t({
                  en: "4-Voice Zero-Overhead Dialogue (896 B per Speaker)",
                  zh: "4 角色零开销无缝切换对话（每个音色仅 896 B）",
                })}
              </div>
              <p className="text-xs text-ink-muted">
                {t({
                  en: "Switch speakers every line with zero model reload — ideal for games, audiobooks, and language apps.",
                  zh: "逐句切换不同中英男女音色无需重新加载权重，适合游戏 NPC、有声书与外语学习。",
                })}
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handlePlayNpc}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl bg-accent px-4 py-2 text-xs font-medium text-white hover:bg-accent-hover"
              >
                <Play className="h-3.5 w-3.5" />
                {t({ en: "Play Dialogue", zh: "播放多角色对话" })}
              </button>
              <button
                type="button"
                onClick={stopAll}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs font-medium text-ink-muted"
              >
                <Square className="h-3.5 w-3.5" />
                {t({ en: "Stop", zh: "停止" })}
              </button>
            </div>
          </div>
          <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
            {NPC_DIALOGUE.map((line, idx) => (
              <div
                key={idx}
                className={`rounded-xl border p-3.5 transition ${
                  activeNpcIdx === idx
                    ? "border-accent bg-accent/10"
                    : "border-hairline bg-paper"
                }`}
              >
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-ink">{line.role}</span>
                  <span className="font-mono text-[11px] text-ink-faint">{line.voice} · 896 B</span>
                </div>
                <p className="mt-1.5 text-sm text-ink-muted">{line.text}</p>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
