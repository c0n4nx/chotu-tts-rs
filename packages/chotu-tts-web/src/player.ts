import { SAMPLE_RATE } from "./wav.js";

/**
 * Low-latency Web Audio scheduled chunk player with a built-in `-1.5 dB` brickwall safety
 * limiter so transient peaks never hard-clip the browser DAC.
 */
export class StreamingAudioPlayer {
  private ctx: AudioContext | null = null;
  private limiter: DynamicsCompressorNode | null = null;
  private nextPlayTime = 0;
  private activeSources = new Set<AudioBufferSourceNode>();

  private ensureContext(): AudioContext {
    if (!this.ctx) {
      const Ctx =
        globalThis.AudioContext ||
        (globalThis as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      this.ctx = new Ctx({ sampleRate: SAMPLE_RATE });
      this.limiter = this.ctx.createDynamicsCompressor();
      this.limiter.threshold.value = -1.5;
      this.limiter.knee.value = 3.0;
      this.limiter.ratio.value = 20.0;
      this.limiter.attack.value = 0.001;
      this.limiter.release.value = 0.04;
      this.limiter.connect(this.ctx.destination);
    }
    if (this.ctx.state === "suspended") {
      void this.ctx.resume();
    }
    return this.ctx;
  }

  /** Schedules a 24 kHz mono PCM chunk seamlessly after previously queued chunks. */
  schedule(pcm: Float32Array, sampleRate = SAMPLE_RATE): void {
    const ctx = this.ensureContext();
    const buf = ctx.createBuffer(1, pcm.length, sampleRate);
    buf.getChannelData(0).set(pcm);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.limiter ?? ctx.destination);
    const now = ctx.currentTime;
    if (this.nextPlayTime === 0 || this.nextPlayTime < now + 0.01) {
      this.nextPlayTime = now + 0.03;
    }
    src.start(this.nextPlayTime);
    this.nextPlayTime += buf.duration;
    this.activeSources.add(src);
    src.onended = () => {
      this.activeSources.delete(src);
    };
  }

  /** Stops all currently playing and queued chunks immediately. */
  stop(): void {
    for (const s of this.activeSources) {
      try {
        s.stop();
      } catch {
        // Ignore already-ended nodes.
      }
    }
    this.activeSources.clear();
    this.nextPlayTime = 0;
  }

  /** Closes the underlying AudioContext. */
  async close(): Promise<void> {
    this.stop();
    if (this.ctx) {
      await this.ctx.close();
      this.ctx = null;
      this.limiter = null;
    }
  }
}
