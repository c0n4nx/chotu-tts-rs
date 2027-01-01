import { useEffect, useRef } from "react";

export function TelemetryChip({
  label,
  value,
  accent,
}: {
  label: string;
  value: string;
  accent?: "accent" | "emerald" | "metal";
}) {
  const valueClass =
    accent === "accent"
      ? "text-accent"
      : accent === "emerald"
        ? "text-emerald-brand"
        : accent === "metal"
          ? "text-metal-brand"
          : "text-ink";

  return (
    <div className="rounded-xl border border-hairline bg-surface-soft/70 px-3.5 py-2.5">
      <div className="text-[11px] font-medium uppercase tracking-wider text-ink-faint">{label}</div>
      <div className={`mt-0.5 font-mono text-sm font-semibold tabular-nums ${valueClass}`}>
        {value}
      </div>
    </div>
  );
}

export function WaveformCanvas({
  pcm,
  active,
  height = 84,
}: {
  pcm: Float32Array | null;
  active?: boolean;
  height?: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(120, Math.floor(rect.width));
    const h = height;
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const mid = h / 2;
    ctx.strokeStyle = "rgba(134, 134, 139, 0.25)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, mid);
    ctx.lineTo(w, mid);
    ctx.stroke();

    if (!pcm || pcm.length === 0) return;

    const bars = Math.max(48, Math.min(220, Math.floor(w / 3.5)));
    const step = Math.max(1, Math.floor(pcm.length / bars));
    const barW = Math.max(1.5, w / bars - 1.5);
    ctx.fillStyle = active ? "#d97757" : "#4da3ff";

    for (let i = 0; i < bars; i++) {
      const s0 = i * step;
      const s1 = Math.min(pcm.length, s0 + step);
      let peak = 0;
      for (let j = s0; j < s1; j++) {
        const a = Math.abs(pcm[j]);
        if (a > peak) peak = a;
      }
      const amp = Math.max(2, Math.min(mid - 4, peak * (mid - 4)));
      const x = (i / bars) * w;
      ctx.fillRect(x, mid - amp, barW, amp * 2);
    }
  }, [pcm, active, height]);

  return (
    <canvas
      ref={canvasRef}
      style={{ height }}
      className="w-full rounded-xl border border-hairline bg-surface-soft/50"
    />
  );
}
