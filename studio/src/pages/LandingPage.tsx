import {
  ArrowRight,
  Blocks,
  Cpu,
  ExternalLink,
  Flame,
  Globe,
  Layers,
  Moon,
  ShieldCheck,
  Sparkles,
  Sun,
  Terminal,
} from "lucide-react";
import { TensaZooLogo } from "../components/TensaZooLogo";
import { usePrefs } from "../i18n";
import { ZOO_PLUGINS } from "../plugins/registry";

export function LandingPage({ onNavigate }: { onNavigate: (route: string) => void }) {
  const { lang, theme, toggleLang, toggleTheme, t } = usePrefs();

  return (
    <div className="min-h-screen w-full bg-paper text-ink">
      {/* Sticky Apple/Tensa-style Navigation */}
      <header className="sticky top-0 z-40 border-b border-hairline bg-paper/80 backdrop-blur-xl">
        <div className="mx-auto flex h-14 w-full max-w-[1680px] items-center justify-between gap-4 px-5 sm:px-8 lg:px-12">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => onNavigate("/")}
              className="flex cursor-pointer items-center gap-2.5"
            >
              <TensaZooLogo className="h-7 w-7" />
              <span className="text-base font-semibold tracking-tight text-ink">tensa-zoo</span>
            </button>
            <span className="hidden rounded-full border border-hairline bg-surface-soft px-2 py-0.5 font-mono text-[11px] font-medium text-ink-muted sm:inline-block">
              v0.2.0
            </span>
          </div>

          <nav className="hidden items-center gap-6 text-sm text-ink-muted md:flex">
            <a href="#models" className="transition hover:text-ink">
              {t({ en: "Models", zh: "模型库" })}
            </a>
            <a href="#architecture" className="transition hover:text-ink">
              {t({ en: "Architecture", zh: "统一架构" })}
            </a>
            <a href="#benchmarks" className="transition hover:text-ink">
              {t({ en: "Benchmarks", zh: "性能对比" })}
            </a>
            <button
              type="button"
              onClick={() => onNavigate("/studio")}
              className="cursor-pointer font-medium text-accent transition hover:text-accent-hover"
            >
              Studio
            </button>
            <a
              href="https://github.com/tyrchen/tensa"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 transition hover:text-ink"
            >
              tensa
              <ExternalLink className="h-3 w-3" />
            </a>
          </nav>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={toggleLang}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-hairline bg-surface px-3 py-1 text-xs font-medium text-ink transition hover:border-accent/40"
            >
              <Globe className="h-3.5 w-3.5" />
              {lang === "zh" ? "EN" : "中文"}
            </button>
            <button
              type="button"
              onClick={toggleTheme}
              className="inline-flex cursor-pointer items-center gap-1 rounded-full border border-hairline bg-surface px-3 py-1 text-xs font-medium text-ink transition hover:border-accent/40"
            >
              {theme === "dark" ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
              <span className="hidden sm:inline">
                {theme === "dark" ? t({ en: "Light", zh: "浅色" }) : t({ en: "Dark", zh: "深色" })}
              </span>
            </button>
            <button
              type="button"
              onClick={() => onNavigate("/studio")}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-full bg-accent px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-accent-hover"
            >
              {t({ en: "Open Studio", zh: "进入 Studio" })}
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </header>

      {/* HERO */}
      <section className="relative overflow-hidden border-b border-hairline py-20 lg:py-28">
        <div className="mx-auto w-full max-w-[1680px] px-5 sm:px-8 lg:px-12">
          <div className="max-w-4xl">
            <div className="inline-flex items-center gap-2 rounded-full border border-hairline bg-surface px-3.5 py-1.5 text-xs font-medium text-ink-muted">
              <span className="h-2 w-2 rounded-full bg-emerald-brand" />
              {t({
                en: "Pure Rust · wasm32 + SIMD128 · Trained with tensa · Zero Python",
                zh: "纯 Rust · wasm32 + SIMD128 · 由 tensa 训练 · 全栈零 Python",
              })}
            </div>

            <h1 className="mt-6 text-4xl font-semibold tracking-tight text-ink sm:text-5xl lg:text-6xl lg:leading-[1.08]">
              {t({
                en: "Ultra-compact edge models in your browser.",
                zh: "端侧超轻小模型的统一集散地。",
              })}
              <br />
              <span className="text-accent">
                {t({
                  en: "Zero Python. Zero ONNX Runtime.",
                  zh: "零 Python，零 ONNX Runtime。",
                })}
              </span>
            </h1>

            <p className="mt-6 max-w-3xl text-base leading-relaxed text-ink-muted sm:text-lg">
              {t({
                en: "Tensa-Zoo pairs a shared #![forbid(unsafe_code)] Rust/WASM runtime (tensa-zoo-rt) with dedicated per-model inference engines, pure-Rust tensa GPU trainers, and a pluggable bilingual Studio that runs identically on localhost and GitHub Pages.",
                zh: "Tensa-Zoo 将共享的 #![forbid(unsafe_code)] 纯 Rust/WASM 底层运行时（tensa-zoo-rt）、独立可裁剪的模型推理核、基于 tensa 的纯 Rust GPU 训练代码与可插拔双语 Studio 融为一体——本地开发与 GitHub Pages 零后端体验完全一致。",
              })}
            </p>

            <div className="mt-8 flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={() => onNavigate("/studio")}
                className="inline-flex cursor-pointer items-center gap-2 rounded-full bg-ink px-6 py-3 text-sm font-semibold text-paper transition hover:opacity-90"
              >
                <Sparkles className="h-4 w-4 text-accent" />
                {t({ en: "Launch Tensa-Zoo Studio", zh: "启动 Tensa-Zoo Studio" })}
                <ArrowRight className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={() => onNavigate("/studio/chotu-tts")}
                className="inline-flex cursor-pointer items-center gap-2 rounded-full border border-hairline bg-surface px-5 py-3 text-sm font-medium text-ink transition hover:border-accent/50"
              >
                {t({ en: "Try Chotu-TTS (64 KB WASM)", zh: "试听 Chotu-TTS（64 KB）" })}
              </button>
              <button
                type="button"
                onClick={() => onNavigate("/studio/tinyasr")}
                className="inline-flex cursor-pointer items-center gap-2 rounded-full border border-hairline bg-surface px-5 py-3 text-sm font-medium text-ink transition hover:border-accent/50"
              >
                {t({ en: "Try TinyASR (Live Mic)", zh: "实测 TinyASR（实时识别）" })}
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* MODELS SHOWCASE (Auto-driven by ZOO_PLUGINS) */}
      <section id="models" className="border-b border-hairline bg-paper-alt py-16 lg:py-24">
        <div className="mx-auto w-full max-w-[1680px] px-5 sm:px-8 lg:px-12">
          <div className="mb-10 flex flex-wrap items-end justify-between gap-4">
            <div>
              <div className="text-xs font-semibold uppercase tracking-widest text-accent">
                {t({ en: "Registered Models", zh: "已收录端侧模型" })}
              </div>
              <h2 className="mt-2 text-3xl font-semibold tracking-tight text-ink">
                {t({ en: "Plug-and-play models, ready in milliseconds.", zh: "即插即用的端侧模型，毫秒级本地就绪。" })}
              </h2>
            </div>
            <button
              type="button"
              onClick={() => onNavigate("/studio")}
              className="inline-flex cursor-pointer items-center gap-1.5 text-sm font-medium text-accent hover:text-accent-hover"
            >
              {t({ en: "Explore all in Studio", zh: "在 Studio 中体验全部模型" })}
              <ArrowRight className="h-4 w-4" />
            </button>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            {ZOO_PLUGINS.map((plugin) => {
              const Icon = plugin.icon;
              return (
                <div
                  key={plugin.id}
                  className="flex flex-col justify-between gap-6 rounded-3xl border border-hairline bg-surface p-7 shadow-xs transition hover:border-accent/45"
                >
                  <div>
                    <div className="flex items-start justify-between gap-4">
                      <div className="flex items-center gap-3.5">
                        <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-accent/12 text-accent">
                          <Icon className="h-6 w-6" />
                        </div>
                        <div>
                          <h3 className="text-xl font-semibold text-ink">{t(plugin.name)}</h3>
                          <p className="text-sm text-ink-muted">{t(plugin.tagline)}</p>
                        </div>
                      </div>
                      <span className="rounded-full bg-surface-soft px-2.5 py-1 font-mono text-xs font-semibold text-ink-muted">
                        {plugin.category.toUpperCase()}
                      </span>
                    </div>

                    <p className="mt-4 text-sm leading-relaxed text-ink-muted">
                      {t(plugin.description)}
                    </p>

                    <div className="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-4">
                      {plugin.metrics.map((m, idx) => (
                        <div
                          key={idx}
                          className="rounded-2xl border border-hairline bg-surface-soft/70 px-3.5 py-2.5"
                        >
                          <div className="text-[11px] font-medium text-ink-faint">{t(m.label)}</div>
                          <div className="mt-0.5 font-mono text-sm font-semibold text-ink">
                            {m.value}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-3 border-t border-hairline pt-4">
                    <div className="flex flex-wrap gap-1.5 font-mono text-xs text-ink-muted">
                      <span className="rounded-lg bg-surface-soft px-2.5 py-1">{plugin.coreCrate}</span>
                      <span className="rounded-lg bg-surface-soft px-2.5 py-1">{plugin.trainCrate}</span>
                      <span className="rounded-lg bg-surface-soft px-2.5 py-1">{plugin.npmPackage}</span>
                    </div>
                    <button
                      type="button"
                      onClick={() => onNavigate(`/studio/${plugin.id}`)}
                      className="inline-flex cursor-pointer items-center gap-1.5 rounded-full bg-accent px-4 py-2 text-xs font-semibold text-white transition hover:bg-accent-hover"
                    >
                      {t({ en: "Open in Studio", zh: "在 Studio 中试用" })}
                      <ArrowRight className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* ARCHITECTURE */}
      <section id="architecture" className="border-b border-hairline py-16 lg:py-24">
        <div className="mx-auto w-full max-w-[1680px] px-5 sm:px-8 lg:px-12">
          <div className="max-w-3xl">
            <div className="text-xs font-semibold uppercase tracking-widest text-accent">
              {t({ en: "Layered Architecture", zh: "分层沉淀架构" })}
            </div>
            <h2 className="mt-2 text-3xl font-semibold tracking-tight text-ink">
              {t({
                en: "Shared Rust/WASM foundation. Isolated model cores & tensa trainers.",
                zh: "共享 Rust / WASM 通用层，每个模型专注自己的训练与推理。",
              })}
            </h2>
          </div>

          <div className="mt-10 grid grid-cols-1 gap-5 lg:grid-cols-3">
            <div className="rounded-3xl border border-hairline bg-surface p-6">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-accent/12 text-accent">
                <Cpu className="h-5 w-5" />
              </div>
              <h3 className="mt-4 text-lg font-semibold text-ink">
                1. <code>crates/tensa-zoo-rt</code>
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-ink-muted">
                {t({
                  en: "Zero-dependency, #![forbid(unsafe_code)] runtime shared across every model: zero-libm f32/f64 math, wasm32 simd128 & relaxed-simd FMA microkernels, bounds-checked BinaryReader, Fft512, AGC/VAD DSP, and unified WASM capability handshakes.",
                  zh: "全仓复用的零依赖、#![forbid(unsafe_code)] 底层运行时：零 libm 高精度数学库、wasm32 simd128 / relaxed-simd 4×4 微内核、零拷贝 BinaryReader、512 点 FFT / AGC / VAD 与统一 WASM 能力探测。",
                })}
              </p>
            </div>

            <div className="rounded-3xl border border-hairline bg-surface p-6">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-brand/12 text-emerald-brand">
                <Flame className="h-5 w-5" />
              </div>
              <h3 className="mt-4 text-lg font-semibold text-ink">
                2. <code>models/&lt;name&gt;/{"{core,web,train}"}</code>
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-ink-muted">
                {t({
                  en: "Each model owns its clean architecture: dedicated inference core (native + wasm32), typed browser SDK, and standalone pure-Rust tensa GPU trainer (Apple Silicon Metal & NVIDIA CUDA).",
                  zh: "每个模型垂直自治：独立推理核心（原生 + wasm32）、TypeScript Web SDK 以及基于最新版 tensa 的纯 Rust GPU 训练工作区（Metal / CUDA），互不耦合。",
                })}
              </p>
            </div>

            <div className="rounded-3xl border border-hairline bg-surface p-6">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-metal-brand/12 text-metal-brand">
                <Blocks className="h-5 w-5" />
              </div>
              <h3 className="mt-4 text-lg font-semibold text-ink">
                3. <code>studio/</code> (Local + GitHub Pages)
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-ink-muted">
                {t({
                  en: "Pluggable bilingual Studio built with Vite + React + Tailwind v4. Register one ZooModelPlugin entry and ship both local dev (`make studio`) and static GitHub Pages simultaneously.",
                  zh: "基于 Vite + React + Tailwind v4 的可插拔中英文 Studio。新增模型只需注册一个 ZooModelPlugin 对象，本地 `make studio` 与 GitHub Pages 静态构建完全同源。",
                })}
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* BENCHMARKS */}
      <section id="benchmarks" className="border-b border-hairline bg-paper-alt py-16 lg:py-24">
        <div className="mx-auto w-full max-w-[1680px] px-5 sm:px-8 lg:px-12">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <div className="text-xs font-semibold uppercase tracking-widest text-accent">
                {t({ en: "Why Dedicated Rust WASM?", zh: "为什么坚持专用纯 Rust WASM？" })}
              </div>
              <h2 className="mt-2 text-3xl font-semibold tracking-tight text-ink">
                {t({ en: "228× smaller runtime than ONNX Runtime Web.", zh: "引擎体积比 ONNX Runtime Web 缩小 228 倍。" })}
              </h2>
            </div>
            <div className="inline-flex items-center gap-1.5 rounded-full border border-hairline bg-surface px-3 py-1 font-mono text-xs text-emerald-brand">
              <ShieldCheck className="h-3.5 w-3.5" />
              #![forbid(unsafe_code)] · 0 runtime crates
            </div>
          </div>

          <div className="mt-8 overflow-x-auto rounded-3xl border border-hairline bg-surface p-2">
            <table className="w-full border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-hairline text-xs uppercase tracking-wider text-ink-faint">
                  <th className="px-5 py-3.5 font-medium">{t({ en: "Metric", zh: "对比维度" })}</th>
                  <th className="px-5 py-3.5 font-medium">ONNX Runtime Web</th>
                  <th className="px-5 py-3.5 font-medium text-accent">Tensa-Zoo (Chotu-TTS)</th>
                  <th className="px-5 py-3.5 font-medium text-metal-brand">Tensa-Zoo (TinyASR)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline">
                <tr>
                  <td className="px-5 py-3.5 font-medium text-ink">{t({ en: "WASM Runtime Binary", zh: "WASM 引擎本体" })}</td>
                  <td className="px-5 py-3.5 font-mono text-ink-muted">14,501 KB (14.2 MB)</td>
                  <td className="px-5 py-3.5 font-mono font-semibold text-emerald-brand">63.6 KB (~27 KB gz)</td>
                  <td className="px-5 py-3.5 font-mono font-semibold text-emerald-brand">167–340 KB (Relaxed SIMD)</td>
                </tr>
                <tr>
                  <td className="px-5 py-3.5 font-medium text-ink">{t({ en: "Compact Weights", zh: "量化模型权重" })}</td>
                  <td className="px-5 py-3.5 font-mono text-ink-muted">969 KB – 67+ MB</td>
                  <td className="px-5 py-3.5 font-mono text-ink">909 KB (.ctts INT8)</td>
                  <td className="px-5 py-3.5 font-mono text-ink">18.5–25.0 MiB (.tzf.gz 4D-RVQ)</td>
                </tr>
                <tr>
                  <td className="px-5 py-3.5 font-medium text-ink">{t({ en: "Browser Speed", zh: "浏览器推理速度" })}</td>
                  <td className="px-5 py-3.5 font-mono text-ink-muted">Heavy cold start</td>
                  <td className="px-5 py-3.5 font-mono text-ink">40–45× RT (&lt;10 ms TTFA)</td>
                  <td className="px-5 py-3.5 font-mono text-ink">3.3–5.0× RT (Real-time Mic)</td>
                </tr>
                <tr>
                  <td className="px-5 py-3.5 font-medium text-ink">{t({ en: "Training Stack", zh: "训练技术栈" })}</td>
                  <td className="px-5 py-3.5 font-mono text-ink-muted">Python / PyTorch</td>
                  <td className="px-5 py-3.5 font-mono text-ink">Pure Rust tensa 0.21</td>
                  <td className="px-5 py-3.5 font-mono text-ink">Pure Rust tensa 0.21</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* QUICK START */}
      <section className="py-16 lg:py-20">
        <div className="mx-auto w-full max-w-[1680px] px-5 sm:px-8 lg:px-12">
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="rounded-3xl border border-hairline bg-surface p-6">
              <div className="flex items-center gap-2 text-sm font-semibold text-ink">
                <Terminal className="h-4 w-4 text-accent" />
                {t({ en: "Run Studio Locally (Zero Python)", zh: "本地启动 Studio（零 Python）" })}
              </div>
              <pre className="mt-4 overflow-x-auto rounded-2xl bg-[#111113] p-4 font-mono text-xs leading-relaxed text-[#f5f3ee]">
{`# Build all Rust WASM engines + start Tensa-Zoo Studio on :8787
make studio

# Or run Vite HMR dev server while building new model plugins
make studio-dev

# Full verification across Rust cores, WASM, Web SDKs, trainers & Studio
make check && make check-train`}
              </pre>
            </div>

            <div className="flex flex-col justify-between rounded-3xl border border-hairline bg-surface p-6">
              <div>
                <div className="flex items-center gap-2 text-sm font-semibold text-ink">
                  <Layers className="h-4 w-4 text-metal-brand" />
                  {t({ en: "Part of the Tensa Ecosystem", zh: "Tensa 纯 Rust AI 生态" })}
                </div>
                <p className="mt-3 text-sm leading-relaxed text-ink-muted">
                  {t({
                    en: "Every model in Tensa-Zoo is trained with pure-Rust tensa (Metal & CUDA) and compiled to standalone WebAssembly SIMD128 binaries for zero-backend browser & edge deployment.",
                    zh: "Tensa-Zoo 中的模型全部采用纯 Rust tensa 引擎在 Metal / CUDA 上训练，并编译为独立的 WebAssembly SIMD128 引擎，让端侧与浏览器离线 AI 开箱即用。",
                  })}
                </p>
              </div>
              <div className="mt-6 flex flex-wrap items-center gap-3">
                <button
                  type="button"
                  onClick={() => onNavigate("/studio")}
                  className="inline-flex cursor-pointer items-center gap-2 rounded-full bg-accent px-5 py-2.5 text-xs font-semibold text-white transition hover:bg-accent-hover"
                >
                  {t({ en: "Launch Studio Now", zh: "立即打开 Studio" })}
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
                <a
                  href="https://github.com/tyrchen/tensa"
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1.5 rounded-full border border-hairline px-4 py-2.5 text-xs font-medium text-ink transition hover:border-accent/50"
                >
                  tyrchen/tensa
                  <ExternalLink className="h-3.5 w-3.5" />
                </a>
              </div>
            </div>
          </div>

          <footer className="mt-14 flex flex-wrap items-center justify-between gap-4 border-t border-hairline pt-6 text-xs text-ink-faint">
            <span>tensa-zoo · Pure-Rust Edge Model Hub &amp; Studio</span>
            <span>MIT + NO CLAUDE License (MITNC-1.0) · Powered by tensa</span>
          </footer>
        </div>
      </section>
    </div>
  );
}
