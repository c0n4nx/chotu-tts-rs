import { ArrowUpRight, Blocks, Cpu, Terminal } from "lucide-react";
import { usePrefs } from "../i18n";
import { ZOO_PLUGINS } from "../plugins/registry";

export function CatalogPage({ onNavigate }: { onNavigate: (route: string) => void }) {
  const { t } = usePrefs();

  return (
    <div className="flex h-full w-full flex-col gap-6 p-5 lg:p-6">
      <div className="border-b border-hairline pb-4">
        <div className="inline-flex items-center gap-1.5 rounded-full bg-accent/10 px-2.5 py-0.5 text-xs font-semibold text-accent">
          <Blocks className="h-3.5 w-3.5" />
          {t({ en: "Pluggable Edge Model Zoo", zh: "可插拔端侧小模型集散地" })}
        </div>
        <h1 className="mt-2 text-2xl font-semibold tracking-tight text-ink">
          Tensa-Zoo Studio
        </h1>
        <p className="mt-1 text-sm text-ink-muted">
          {t({
            en: "Every model below runs 100% locally inside your browser on shared pure-Rust tensa-zoo-rt WebAssembly SIMD128 kernels — zero Python, zero ONNX Runtime, zero backend.",
            zh: "以下所有模型均基于共享的纯 Rust tensa-zoo-rt WebAssembly SIMD128 底层引擎在浏览器本地离线运行——零 Python、零 ONNX Runtime、零服务端依赖。",
          })}
        </p>
      </div>

      {/* Plugin Cards */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">
        {ZOO_PLUGINS.map((plugin) => {
          const Icon = plugin.icon;
          return (
            <div
              key={plugin.id}
              className="flex flex-col justify-between gap-5 rounded-2xl border border-hairline bg-surface p-6 transition hover:border-accent/45"
            >
              <div>
                <div className="flex items-start justify-between gap-3">
                  <div className="flex items-center gap-3">
                    <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-accent/12 text-accent">
                      <Icon className="h-5 w-5" />
                    </div>
                    <div>
                      <h2 className="text-lg font-semibold text-ink">{t(plugin.name)}</h2>
                      <p className="text-xs text-ink-muted">{t(plugin.tagline)}</p>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => onNavigate(`/studio/${plugin.id}`)}
                    className="inline-flex cursor-pointer items-center gap-1 rounded-xl bg-accent px-3.5 py-2 text-xs font-medium text-white transition hover:bg-accent-hover"
                  >
                    {t({ en: "Open", zh: "打开" })}
                    <ArrowUpRight className="h-3.5 w-3.5" />
                  </button>
                </div>

                <p className="mt-3 text-sm leading-relaxed text-ink-muted">
                  {t(plugin.description)}
                </p>

                <div className="mt-4 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                  {plugin.metrics.map((m, idx) => (
                    <div
                      key={idx}
                      className="rounded-xl border border-hairline bg-surface-soft/70 px-3 py-2"
                    >
                      <div className="text-[10px] font-medium uppercase tracking-wider text-ink-faint">
                        {t(m.label)}
                      </div>
                      <div className="mt-0.5 font-mono text-xs font-semibold text-ink">
                        {m.value}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-hairline pt-3.5 text-xs text-ink-faint">
                <div className="flex flex-wrap gap-1.5 font-mono">
                  <span className="rounded-md bg-surface-soft px-2 py-0.5">{plugin.coreCrate}</span>
                  <span className="rounded-md bg-surface-soft px-2 py-0.5">{plugin.trainCrate}</span>
                  <span className="rounded-md bg-surface-soft px-2 py-0.5">{plugin.npmPackage}</span>
                </div>
                <span className="font-mono text-[11px]">{t(plugin.architecture)}</span>
              </div>
            </div>
          );
        })}
      </div>

      {/* Add a new model guide */}
      <div className="grid grid-cols-1 gap-4 rounded-2xl border border-dashed border-hairline bg-surface-soft/40 p-5 lg:grid-cols-2">
        <div>
          <div className="flex items-center gap-2 text-sm font-semibold text-ink">
            <Terminal className="h-4 w-4 text-accent" />
            {t({ en: "Plug a New Model in 3 Steps", zh: "三步接入一个新的端侧小模型" })}
          </div>
          <ol className="mt-2.5 list-decimal space-y-1.5 pl-5 text-xs leading-relaxed text-ink-muted">
            <li>
              {t({
                en: "Create models/<name>/{core,web,train} depending on crates/tensa-zoo-rt (inference) and tensa (GPU training).",
                zh: "在 models/<name>/{core,web,train} 下创建推理 crate（复用 crates/tensa-zoo-rt）与 tensa GPU 训练器。",
              })}
            </li>
            <li>
              {t({
                en: "Export a ZooModelPlugin descriptor in studio/src/plugins/<name>/index.tsx.",
                zh: "在 studio/src/plugins/<name>/index.tsx 中导出一个 ZooModelPlugin 插件描述。",
              })}
            </li>
            <li>
              {t({
                en: "Append it to ZOO_PLUGINS in studio/src/plugins/registry.ts — Landing Page, Sidebar, Catalog & Runtime Inspector update automatically.",
                zh: "在 studio/src/plugins/registry.ts 追加一行注册——首页展示、侧边栏导航、目录页与运行时探针自动生效。",
              })}
            </li>
          </ol>
        </div>
        <div className="flex flex-col justify-between rounded-xl border border-hairline bg-surface p-4">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-ink-faint">
            <Cpu className="h-3.5 w-3.5 text-emerald-brand" />
            {t({ en: "Shared Foundation Crate", zh: "共享底层运行时" })}
          </div>
          <pre className="mt-2 overflow-x-auto font-mono text-xs leading-relaxed text-ink-muted">
{`crates/tensa-zoo-rt  (#![forbid(unsafe_code)], 0 runtime deps)
 ├── math   : zero-libm exp/ln/sin_cos/gelu/swash/f16
 ├── simd   : wasm32 simd128 & relaxed-simd FMA 4x4 GEMM
 ├── binary : zero-copy bounds-checked BinaryReader
 ├── audio  : Fft512 RFFT/IRFFT, speech AGC, VAD trim
 └── wasm   : unified runtimeCapabilitiesJson() handshake`}
          </pre>
        </div>
      </div>
    </div>
  );
}
