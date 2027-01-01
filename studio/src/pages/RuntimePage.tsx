import { CheckCircle2, Cpu, ShieldCheck, XCircle } from "lucide-react";
import { useMemo } from "react";
import { usePrefs } from "../i18n";
import { probeBrowserCapabilities } from "../lib/audio";
import { ZOO_PLUGINS } from "../plugins/registry";

export function RuntimePage() {
  const { t } = usePrefs();
  const caps = useMemo(() => probeBrowserCapabilities(), []);

  const checks = [
    {
      label: { en: "WebAssembly Core", zh: "WebAssembly 核心" },
      ok: caps.wasm,
      detail: caps.wasm ? "Supported" : "Unavailable",
    },
    {
      label: { en: "WASM SIMD128 (v128)", zh: "WASM SIMD128 向量指令" },
      ok: caps.simd128,
      detail: caps.simd128 ? "4-wide f32x4 active" : "Scalar fallback",
    },
    {
      label: { en: "WASM Relaxed-SIMD (FMA)", zh: "WASM Relaxed-SIMD 硬件乘加" },
      ok: caps.relaxedSimd,
      detail: caps.relaxedSimd ? "f32x4.relaxed_madd active" : "Using baseline simd128",
    },
    {
      label: { en: "Dedicated Web Workers", zh: "独立 Web Worker 线程" },
      ok: caps.workers,
      detail: `${caps.cores} logical CPU threads`,
    },
    {
      label: { en: "Web Audio API", zh: "Web Audio 音频管线" },
      ok: caps.audioContext,
      detail: caps.audioContext ? "24 kHz TTS / 16 kHz ASR ready" : "Unavailable",
    },
    {
      label: { en: "Native Gzip DecompressionStream", zh: "原生流式 Gzip 解压" },
      ok: caps.decompressionStream,
      detail: caps.decompressionStream ? ".tzf.gz zero-dep streaming" : "Requires uncompressed .tzf",
    },
  ];

  return (
    <div className="flex h-full w-full flex-col gap-6 p-5 lg:p-6">
      <div className="border-b border-hairline pb-4">
        <div className="flex items-center gap-2 text-xl font-semibold text-ink">
          <Cpu className="h-5 w-5 text-accent" />
          {t({ en: "WASM Runtime & Plugin Inventory", zh: "WASM 运行时探针与插件清单" })}
        </div>
        <p className="mt-1 text-sm text-ink-muted">
          {t({
            en: "Live hardware capability diagnostics for tensa-zoo-rt across your current browser.",
            zh: "实时检测当前浏览器对 tensa-zoo-rt 共享运行时及各模型插件的指令集支持。",
          })}
        </p>
      </div>

      {/* Capability grid */}
      <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2 xl:grid-cols-3">
        {checks.map((c, idx) => (
          <div
            key={idx}
            className="flex items-start justify-between gap-3 rounded-2xl border border-hairline bg-surface p-4"
          >
            <div>
              <div className="text-sm font-medium text-ink">{t(c.label)}</div>
              <div className="mt-1 font-mono text-xs text-ink-muted">{c.detail}</div>
            </div>
            {c.ok ? (
              <CheckCircle2 className="h-5 w-5 shrink-0 text-emerald-brand" />
            ) : (
              <XCircle className="h-5 w-5 shrink-0 text-ink-faint" />
            )}
          </div>
        ))}
      </div>

      {/* Registered plugins & artifacts */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex items-center gap-2 text-sm font-semibold text-ink">
          <ShieldCheck className="h-4 w-4 text-emerald-brand" />
          {t({
            en: "Registered Model Plugins & Pure-Rust Artifacts (#![forbid(unsafe_code)])",
            zh: "已注册模型插件与纯 Rust 产物（#![forbid(unsafe_code)]）",
          })}
        </div>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-hairline text-ink-faint">
                <th className="py-2.5 pr-4 font-medium">Plugin</th>
                <th className="py-2.5 pr-4 font-medium">Inference Crate</th>
                <th className="py-2.5 pr-4 font-medium">Tensa Trainer</th>
                <th className="py-2.5 pr-4 font-medium">Web SDK</th>
                <th className="py-2.5 font-medium">WASM Artifacts</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline font-mono">
              {ZOO_PLUGINS.map((p) => (
                <tr key={p.id}>
                  <td className="py-3 pr-4 font-sans font-semibold text-ink">{t(p.name)}</td>
                  <td className="py-3 pr-4 text-accent">{p.coreCrate}</td>
                  <td className="py-3 pr-4 text-emerald-brand">{p.trainCrate}</td>
                  <td className="py-3 pr-4 text-metal-brand">{p.npmPackage}</td>
                  <td className="py-3 text-ink-muted">
                    {p.wasmArtifacts.map((a) => `${a.label} (${a.sizeHint})`).join(" · ")}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
