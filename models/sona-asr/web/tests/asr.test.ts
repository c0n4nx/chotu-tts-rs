import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { ASR_SAMPLE_RATE, SonaASR, isSimdEnabled, resampleTo16k } from "../src/index.js";

/** Helper to encode an IEEE 754 binary16 float. */
function f32ToF16(val: number): number {
  const buf = new ArrayBuffer(4);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);
  f32[0] = val;
  const bits = u32[0];
  const sign = (bits >>> 16) & 0x8000;
  const exp = (bits >>> 23) & 0xff;
  const mant = bits & 0x007fffff;
  if (exp === 255) return sign | (mant === 0 ? 0x7c00 : 0x7e00);
  const e = exp - 127 + 15;
  if (e >= 31) return sign | 0x7c00;
  if (e <= 0) return sign;
  return sign | (e << 10) | (mant >>> 13);
}

/** Builds a miniature valid TZF8 Zapformer v10 + TDT model with tied output embeddings and 4D-VQ. */
function buildTinyTzf8Model(): Uint8Array {
  const parts: Uint8Array[] = [];
  let totalLen = 0;
  const push = (b: Uint8Array) => {
    parts.push(b);
    totalLen += b.length;
  };
  const align4 = () => {
    const pad = (4 - (totalLen & 3)) & 3;
    if (pad > 0) push(new Uint8Array(pad));
  };
  const pushU8 = (v: number) => push(new Uint8Array([v & 0xff]));
  const pushU16 = (v: number) => {
    const b = new Uint8Array(2);
    new DataView(b.buffer).setUint16(0, v, true);
    push(b);
  };
  const pushU32 = (v: number) => {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setUint32(0, v, true);
    push(b);
  };
  const pushI32 = (v: number) => {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setInt32(0, v, true);
    push(b);
  };
  const enc = new TextEncoder();
  const pushStr = (s: string) => {
    const b = enc.encode(s);
    pushU16(b.length);
    push(b);
  };

  const d0 = 8;
  const dim = 8;
  const ds = 2;
  const outDs = 2;
  const encDim = d0 * outDs;
  const decDim = 8;
  const jdim = 8;
  const vocab = 6;
  const heads = 2;
  const qd = 4;
  const vd = 4;
  const pd = 4;
  const kernel = 3;
  const c0Ch = 4;
  const c1Ch = 8;
  const c2Ch = 16;

  const cfg: Array<[string, number]> = [
    ["arch", 1],
    ["left_context", 8],
    ["chunk", 4],
    ["context", 4],
    ["dec_conv2_k", 2],
    ["n_stacks", 1],
    ["output_downsampling_factor", outDs],
    ["encoder_dim.0", dim],
    ["num_encoder_layers.0", 1],
    ["downsampling_factor.0", ds],
    ["num_heads.0", heads],
    ["query_head_dim.0", qd],
    ["value_head_dim.0", vd],
    ["pos_head_dim.0", pd],
    ["cnn_module_kernel.0", kernel],
    ["n_langs", 2],
    ["tied_output_embed", 1],
  ];
  const text: Array<[string, string]> = [
    ["arch", "zapformer"],
    ["lang.0", "zh"],
    ["lang.1", "en"],
  ];

  type TensorSpec =
    | { name: string; kind: 0; shape: number[]; data: Float32Array }
    | { name: string; kind: 2; shape: number[]; rows: number; cols: number; seed: number };

  const tensors: TensorSpec[] = [];
  const det = (len: number, seed: number, scale = 0.03): Float32Array => {
    const out = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      out[i] = (((i * 29 + seed * 17) % 19) - 9) * scale;
    }
    return out;
  };
  const addF32 = (name: string, shape: number[], data: Float32Array | number[]) => {
    tensors.push({
      name,
      kind: 0,
      shape,
      data: data instanceof Float32Array ? data : Float32Array.from(data),
    });
  };
  const addVq = (name: string, rows: number, cols: number, seed: number) => {
    tensors.push({ name, kind: 2, shape: [rows, cols], rows, cols, seed });
  };

  // Embed
  addF32("encoder_embed.conv.0.weight", [c0Ch, 1, 3, 3], det(c0Ch * 9, 1));
  addF32("encoder_embed.conv.0.bias", [c0Ch], new Float32Array(c0Ch));
  addF32("encoder_embed.conv.3.weight", [c1Ch, c0Ch, 3, 3], det(c1Ch * c0Ch * 9, 2));
  addF32("encoder_embed.conv.3.bias", [c1Ch], new Float32Array(c1Ch));
  addF32("encoder_embed.conv.5.weight", [c2Ch, c1Ch, 3, 3], det(c2Ch * c1Ch * 9, 3));
  addF32("encoder_embed.conv.5.bias", [c2Ch], new Float32Array(c2Ch));
  addF32("encoder_embed.convnext.depthwise_conv.weight", [c2Ch, 1, 7, 7], det(c2Ch * 49, 4));
  addF32("encoder_embed.convnext.depthwise_conv.bias", [c2Ch], new Float32Array(c2Ch));
  addVq("encoder_embed.convnext.pointwise_conv1.weight", c2Ch * 2, c2Ch, 5);
  addF32("encoder_embed.convnext.pointwise_conv1.bias", [c2Ch * 2], new Float32Array(c2Ch * 2));
  addVq("encoder_embed.convnext.pointwise_conv2.weight", c2Ch, c2Ch * 2, 6);
  addF32("encoder_embed.convnext.pointwise_conv2.bias", [c2Ch], new Float32Array(c2Ch));
  addVq("encoder_embed.out.weight", d0, 19 * c2Ch, 7);
  addF32("encoder_embed.out.bias", [d0], new Float32Array(d0));

  // Stack 0
  const base = "encoder.encoders.0";
  addVq(`${base}.proj.weight`, dim, d0 * ds, 8);
  addF32(`${base}.input_scale`, [1], [1.0]);
  addF32(`${base}.residual_scales`, [2], [0.5, 0.5]);

  const l0 = `${base}.layers.0`;
  addVq(`${l0}.feed_forward1.in_proj.weight`, 16, dim, 9);
  addF32(`${l0}.feed_forward1.in_proj.bias`, [16], new Float32Array(16));
  addVq(`${l0}.feed_forward1.out_proj.weight`, dim, 16, 10);
  addF32(`${l0}.feed_forward1.out_proj.bias`, [dim], new Float32Array(dim));

  addF32(`${l0}.self_attn.in_norm.scale`, [1], [1.0]);
  addF32(`${l0}.self_attn.in_norm.eps`, [1], [1e-5]);
  const qkpDim = heads * (2 * qd + pd);
  addVq(`${l0}.self_attn.qkp_in_proj.weight`, qkpDim, dim, 11);
  addF32(`${l0}.self_attn.qkp_in_proj.bias`, [qkpDim], new Float32Array(qkpDim));
  addF32(`${l0}.self_attn.rel_pos.weight`, [heads * pd, 128], det(heads * pd * 128, 12));
  addVq(`${l0}.self_attn.vg_in_proj.weight`, 3 * heads * vd, dim, 13);
  addF32(`${l0}.self_attn.vg_in_proj.bias`, [3 * heads * vd], new Float32Array(3 * heads * vd));
  addF32(`${l0}.self_attn.weighted_mean.weights`, [heads * vd], new Float32Array(heads * vd).fill(0.1));
  addVq(`${l0}.self_attn.out_proj.weight`, dim, heads * vd, 14);
  addF32(`${l0}.self_attn.out_proj.bias`, [dim], new Float32Array(dim));

  addVq(`${l0}.conv_module.in_proj.weight`, 2 * dim, dim, 15);
  addF32(`${l0}.conv_module.in_proj.bias`, [2 * dim], new Float32Array(2 * dim));
  addF32(`${l0}.conv_module.depthwise_conv.weight`, [dim, 1, kernel], det(dim * kernel, 16));
  addF32(`${l0}.conv_module.weighted_mean.weights`, [dim], new Float32Array(dim).fill(0.1));
  addVq(`${l0}.conv_module.out_proj.weight`, dim, dim, 17);
  addF32(`${l0}.conv_module.out_proj.bias`, [dim], new Float32Array(dim));

  addVq(`${l0}.feed_forward2.in_proj.weight`, 16, dim, 18);
  addF32(`${l0}.feed_forward2.in_proj.bias`, [16], new Float32Array(16));
  addVq(`${l0}.feed_forward2.out_proj.weight`, dim, 16, 19);
  addF32(`${l0}.feed_forward2.out_proj.bias`, [dim], new Float32Array(dim));

  addF32(`${l0}.norm.scale`, [1], [1.0]);
  addF32(`${l0}.norm.offset`, [1], [0.0]);
  addF32(`${l0}.norm.ballast_rms`, [1], [1.0]);
  addF32(`${l0}.norm.ballast_frames`, [1], [0.1]);

  addF32("encoder.out_norm.scale", [1], [1.0]);
  addF32("encoder.out_norm.eps", [1], [1e-5]);
  addF32("lang_embed.weight", [2, d0], det(2 * d0, 20));

  // Decoder (stateless 2-conv + tied output embedding)
  addVq("decoder.embedding.weight", vocab, decDim, 21);
  addF32("decoder.conv.weight", [decDim, 4, 3], det(decDim * 4 * 3, 22));
  addF32("decoder.conv2_dw.weight", [decDim, 1, 2], det(decDim * 2, 23));
  addF32("decoder.conv2_dw.bias", [decDim], new Float32Array(decDim));
  addVq("decoder.conv2_in.weight", decDim, decDim, 24);
  addF32("decoder.conv2_in.bias", [decDim], new Float32Array(decDim));
  addVq("decoder.conv2_out.weight", decDim, decDim / 2, 25);
  addF32("decoder.conv2_gate.g", [1], [0.5]);

  // Joiner (output_linear.weight omitted -> tied to decoder.embedding.weight)
  addVq("joiner.encoder_proj.weight", jdim, encDim, 26);
  addF32("joiner.encoder_proj.bias", [jdim], new Float32Array(jdim));
  addVq("joiner.decoder_proj.weight", jdim, decDim, 27);
  addF32("joiner.decoder_proj.bias", [jdim], new Float32Array(jdim));
  addF32("joiner.output_linear.bias", [vocab], [0.0, 1.8, 0.2, 0.1, -0.1, -0.2]);
  addVq("joiner.duration_linear.weight", 4, jdim, 29);
  addF32("joiner.duration_linear.bias", [4], [-1.0, 2.0, 0.0, -0.5]);

  // Serialize
  push(enc.encode("TZF8"));
  pushU32(cfg.length);
  for (const [k, v] of cfg) {
    pushStr(k);
    pushI32(v);
  }
  pushU32(text.length);
  for (const [k, v] of text) {
    pushStr(k);
    pushStr(v);
  }
  pushU32(tensors.length);
  for (const t of tensors) {
    pushStr(t.name);
    pushU8(t.kind);
    pushU8(t.shape.length);
    for (const d of t.shape) pushU32(d);
    if (t.kind === 0) {
      align4();
      push(new Uint8Array(t.data.buffer, t.data.byteOffset, t.data.byteLength));
    } else {
      const k1 = 16;
      const k2 = 8;
      const group = 0; // per-row
      pushU16(k1);
      pushU16(k2);
      pushU32(group);
      pushU8(1); // f16 scales
      align4();
      for (let i = 0; i < k1; i++) {
        pushU16(f32ToF16((i - 7.5) * 0.02));
        pushU16(f32ToF16((7.5 - i) * 0.02));
        pushU16(f32ToF16(((i % 5) - 2) * 0.03));
        pushU16(f32ToF16(((i % 3) - 1) * 0.02));
      }
      align4();
      for (let i = 0; i < k2; i++) {
        pushU16(f32ToF16((i - 3.5) * 0.005));
        pushU16(f32ToF16(0.003));
        pushU16(f32ToF16(-0.003));
        pushU16(f32ToF16((i % 2) * 0.004));
      }
      align4();
      const rowPad = Math.ceil(t.cols / 4) * 4;
      const nBlocks = t.rows * (rowPad / 4);
      const idx1 = new Uint8Array(nBlocks);
      const idx2 = new Uint8Array(Math.ceil(nBlocks / 2));
      for (let b = 0; b < nBlocks; b++) {
        idx1[b] = (b + t.seed) % k1;
        const n2 = (b * 3 + t.seed) % k2;
        if ((b & 1) === 0) idx2[b >> 1] |= n2;
        else idx2[b >> 1] |= n2 << 4;
      }
      push(idx1);
      align4();
      push(idx2);
      align4();
      for (let r = 0; r < t.rows; r++) {
        pushU16(f32ToF16(0.5));
      }
    }
  }

  const pieces = ["<blk>", "▁你", "▁好", "▁Rust", "▁ASR", "。"];
  pushU32(pieces.length);
  for (const p of pieces) pushStr(p);

  const out = new Uint8Array(totalLen);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.length;
  }
  return out;
}

describe("SonaASR utilities", () => {
  test("isSimdEnabled detects WASM SIMD128 support", () => {
    expect(isSimdEnabled()).toBe(true);
  });

  test("resampleTo16k handles identity, downsampling, upsampling, and empty buffers", () => {
    expect(resampleTo16k(new Float32Array(0), 48_000).length).toBe(0);

    const src16 = Float32Array.from([0.1, -0.2, 0.3, -0.4]);
    const same = resampleTo16k(src16, ASR_SAMPLE_RATE);
    expect(same.length).toBe(src16.length);
    expect(Array.from(same)).toEqual(Array.from(src16));

    // 48 kHz -> 16 kHz (3:1 downsampling of a 400 Hz tone preserves energy and length)
    const pcm48 = new Float32Array(4800);
    for (let i = 0; i < pcm48.length; i++) {
      pcm48[i] = Math.sin((2 * Math.PI * 400 * i) / 48_000);
    }
    const down = resampleTo16k(pcm48, 48_000);
    expect(down.length).toBe(1600);
    const rms = Math.sqrt(down.reduce((a, x) => a + x * x, 0) / down.length);
    expect(rms).toBeGreaterThan(0.6);
    expect(rms).toBeLessThan(0.8);

    // 8 kHz -> 16 kHz (1:2 upsampling)
    const pcm8 = new Float32Array(800).fill(0.25);
    const up = resampleTo16k(pcm8, 8_000);
    expect(up.length).toBe(1600);
    expect(Math.abs(up[500] - 0.25)).toBeLessThan(1e-5);
  });
});

describe("SonaASR WASM SIMD128 end-to-end", () => {
  test("loads TZF8 (4D-RVQ + tied embedding) in WASM and runs transcribe + beam + stream", async () => {
    const wasmBytes = readFileSync(join(import.meta.dir, "../wasm/sona_asr_core_bg.wasm"));
    const modelBytes = buildTinyTzf8Model();
    const asr = await SonaASR.create({
      modelBytes,
      wasmUrl: wasmBytes,
    });

    expect(asr.simdEnabled).toBe(true);
    expect(asr.info.version).toBe("TZF8");
    expect(asr.info.sampleRate).toBe(16_000);
    expect(asr.info.hasTdt).toBe(true);
    expect(asr.info.tiedOutputEmbed).toBe(true);
    expect(asr.info.languages).toEqual(["zh", "en"]);

    const pcm16 = new Float32Array(4800);
    for (let i = 0; i < pcm16.length; i++) {
      pcm16[i] = 0.3 * Math.sin((2 * Math.PI * 440 * i) / 16_000);
    }

    const greedy = asr.transcribe(pcm16, { language: "zh", beamSize: 1 });
    expect(greedy.numEncoderFrames).toBeGreaterThan(0);
    expect(greedy.tokens.length).toBeGreaterThan(0);
    expect(greedy.text.length).toBeGreaterThan(0);
    expect(greedy.xrt).toBeGreaterThan(0);

    const beam = asr.transcribe(pcm16, { language: "en", beamSize: 4 });
    expect(beam.numEncoderFrames).toBe(greedy.numEncoderFrames);
    expect(beam.tokens.length).toBeGreaterThan(0);

    const stream = asr.createStream({ language: "zh" });
    for (let off = 0; off < pcm16.length; off += 1600) {
      stream.accept(pcm16.subarray(off, off + 1600));
    }
    const fin = stream.finish();
    expect(fin.numEncoderFrames).toBeGreaterThan(0);
    expect(fin.tokens.length).toBeGreaterThan(0);
    stream.reset();

    asr.dispose();
  });
});
