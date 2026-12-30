//! Stateless 2-layer Conv Decoder, TDT/RNN-T Joiner (with optional tied output embeddings),
//! TDT & RNN-T greedy/beam decoding, and bilingual `zh+en` token-to-text formatting.

use std::collections::BTreeSet;

use crate::format::TzfArchive;
use crate::math::{
    Linear, Weight, exp_fast, ln_fast, log_sum_exp, sigmoid, tanh_add_f32, tanh_fast,
};

const TDT_MAX_SYM: usize = 5;
const RNNT_MAX_SYM: usize = 3;

/// Decoded subword token with encoder frame index and log-probability.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedToken {
    /// Vocabulary token ID (non-zero).
    pub id: u32,
    /// Encoder frame index at the output frame rate (e.g. 25 Hz / 40 ms).
    pub frame: u32,
    /// Token log-probability from the joiner softmax.
    pub logp: f32,
}

#[derive(Debug, Clone)]
struct DecConv2 {
    k2: usize,
    dw_w: Vec<f32>, // dec_dim x k2
    dw_b: Vec<f32>, // dec_dim
    lin_in: Linear,
    lin_out: Linear,
    gate: f32,
}

#[derive(Debug, Clone)]
struct DecLstm {
    hidden: usize,
    w_ih: Weight,   // (4 * hidden) x dec_dim
    w_hh: Weight,   // (4 * hidden) x hidden
    b_ih: Vec<f32>, // 4 * hidden
    b_hh: Vec<f32>, // 4 * hidden
    proj: Linear,   // dec_dim x hidden (no bias)
    gate: f32,
}

impl DecLstm {
    fn step(&self, emb_row: &[f32], h: &mut [f32], c: &mut [f32]) {
        let hs = self.hidden;
        let mut g_ih = vec![0.0f32; 4 * hs];
        let mut g_hh = vec![0.0f32; 4 * hs];
        self.w_ih
            .apply_into(emb_row, 1, Some(&self.b_ih), &mut g_ih);
        self.w_hh.apply_into(h, 1, Some(&self.b_hh), &mut g_hh);
        for j in 0..hs {
            let i_gate = sigmoid(g_ih[j] + g_hh[j]);
            let f_gate = sigmoid(g_ih[hs + j] + g_hh[hs + j]);
            let g_gate = tanh_fast(g_ih[2 * hs + j] + g_hh[2 * hs + j]);
            let o_gate = sigmoid(g_ih[3 * hs + j] + g_hh[3 * hs + j]);
            let nc = f_gate * c[j] + i_gate * g_gate;
            c[j] = nc;
            h[j] = o_gate * tanh_fast(nc);
        }
    }
}

#[derive(Debug, Clone)]
enum OutputHead {
    /// Dedicated output projection matrix (`vocab x jdim`, possibly filtered per language).
    Separate {
        weight: Weight,
        bias: Option<Vec<f32>>,
    },
    /// Tied directly to `decoder.embedding.weight` (`tied_output_embed = 1`, zero duplicate RAM).
    Tied { bias: Option<Vec<f32>> },
}

/// Language metadata parsed from TZF7/TZF8 headers.
#[derive(Debug, Clone)]
pub struct LangRule {
    /// Language code (e.g. `"zh"`, `"en"`).
    pub code: String,
    /// Characters exclusive to this language in the shared block.
    pub own: String,
}

/// Stateless 2-layer Conv Decoder + TDT/RNN-T Joiner.
#[derive(Debug, Clone)]
pub struct Transducer {
    /// Decoder embedding weight (`vocab x dec_dim`), also reused when `tied_output_embed = 1`.
    dec_emb: Weight,
    /// Grouped 1D conv weights (`dec_dim * 4 * k1`, ReLU).
    dec_conv: Vec<f32>,
    /// Optional second gated depthwise+SwiGLU conv stage (`dec_conv2_k > 1`).
    dec_conv2: Option<DecConv2>,
    /// Optional Zipformer v7/v9a recurrent LSTM branch (`decoder.lstm.*`).
    dec_lstm: Option<DecLstm>,
    /// Optional per-language decoder bias vectors (`n_langs x dec_dim`).
    lang_dec: Vec<Vec<f32>>,
    /// Joiner encoder projection (`enc_dim -> jdim`).
    enc_proj: Linear,
    /// Joiner decoder projection (`dec_dim -> jdim`).
    dec_proj: Linear,
    /// Output projection (`jdim -> vocab`, separate or tied to `dec_emb`).
    out_head: OutputHead,
    /// Per-language allowed token IDs (blank `0` at index 0), optional filtered bias, and
    /// precomputed `is_full` flag (`ids == 0..vocab_size`).
    lang_ids: Vec<(Vec<u32>, Option<Vec<f32>>, bool)>,
    /// Optional TDT duration prediction linear (`jdim -> n_durs`).
    dur_proj: Option<Linear>,
    /// Decoder hidden dimension.
    pub dec_dim: usize,
    /// Decoder context window length (in tokens).
    pub context: usize,
    /// Total vocabulary size.
    pub vocab_size: usize,
    /// Whether `joiner.output_linear.weight` is tied to `decoder.embedding.weight`.
    pub tied_output_embed: bool,
    /// Language rules parsed from archive.
    pub langs: Vec<LangRule>,
}

/// Stateful decoder context carried across frames and streaming chunks.
#[derive(Debug, Clone)]
pub struct DecoderState {
    ctx: Vec<i32>,
    lstm_h: Vec<f32>,
    lstm_c: Vec<f32>,
    out: Vec<f32>,
    lang: usize,
    skip: usize,
    run: usize,
}

#[derive(Debug, Clone)]
struct BeamHyp {
    dec: DecoderState,
    logp: f32,
    toks: Vec<DecodedToken>,
    pending: bool,
}

impl Transducer {
    /// Loads the stateless 2-conv decoder and TDT/RNN-T joiner from `ar`.
    pub fn load(ar: &mut TzfArchive<'_>, enc_dim: usize) -> Result<Self, String> {
        let context = ar.cfg_usize("context", 1, 16)?;
        let n_langs = ar.cfg_usize_or("n_langs", 1, 1, 256)?;

        let mut langs = Vec::with_capacity(n_langs);
        for k in 0..n_langs {
            let code = ar
                .text
                .get(&format!("lang.{k}"))
                .cloned()
                .unwrap_or_else(|| {
                    if k == 0 {
                        "zh".into()
                    } else {
                        format!("lang{k}")
                    }
                });
            let own = ar
                .text
                .get(&format!("lang.{k}.own"))
                .cloned()
                .unwrap_or_default();
            langs.push(LangRule { code, own });
        }

        let emb_shape = ar
            .tensor_shape("decoder.embedding.weight")
            .ok_or_else(|| "transducer: missing decoder.embedding.weight".to_string())?
            .to_vec();
        if emb_shape.len() < 2 {
            return Err("transducer: decoder.embedding.weight must be >= 2D".to_string());
        }
        let emb_vocab = emb_shape[0];
        let dec_dim: usize = emb_shape[1..].iter().product();
        if emb_vocab == 0 || dec_dim == 0 || !dec_dim.is_multiple_of(4) {
            return Err(format!(
                "transducer: invalid embedding shape ({emb_vocab} x {dec_dim})"
            ));
        }
        let dec_emb = ar.take_weight("decoder.embedding.weight", Some(emb_vocab), Some(dec_dim))?;

        let dec_conv2_k = ar.cfg_usize_or("dec_conv2_k", 0, 0, 16)?;
        let k1 = if dec_conv2_k > 1 {
            let k = context
                .checked_sub(dec_conv2_k - 1)
                .ok_or_else(|| "transducer: context < dec_conv2_k - 1".to_string())?;
            if k == 0 || !dec_dim.is_multiple_of(2) {
                return Err("transducer: invalid dec_conv2_k / dec_dim".to_string());
            }
            k
        } else {
            context
        };

        let dec_conv = ar.take_f32_vec("decoder.conv.weight", dec_dim * 4 * k1)?;
        let dec_conv2 = if dec_conv2_k > 1 {
            let dw_w = ar.take_f32_vec("decoder.conv2_dw.weight", dec_dim * dec_conv2_k)?;
            let dw_b = ar.take_f32_vec("decoder.conv2_dw.bias", dec_dim)?;
            let lin_in = ar.take_linear("decoder.conv2_in", true, Some(dec_dim), Some(dec_dim))?;
            let lin_out =
                ar.take_linear("decoder.conv2_out", false, Some(dec_dim), Some(dec_dim / 2))?;
            let gate = ar.take_scalar("decoder.conv2_gate.g")?;
            Some(DecConv2 {
                k2: dec_conv2_k,
                dw_w,
                dw_b,
                lin_in,
                lin_out,
                gate,
            })
        } else {
            None
        };

        let dec_lstm = if ar.has_tensor("decoder.lstm.weight_ih_l0") {
            let ih_shape = ar
                .tensor_shape("decoder.lstm.weight_ih_l0")
                .ok_or_else(|| "transducer: missing decoder.lstm.weight_ih_l0".to_string())?
                .to_vec();
            let hidden = ih_shape.first().copied().unwrap_or(0) / 4;
            if hidden == 0 {
                return Err("transducer: invalid decoder.lstm.weight_ih_l0 shape".to_string());
            }
            let w_ih =
                ar.take_weight("decoder.lstm.weight_ih_l0", Some(4 * hidden), Some(dec_dim))?;
            let w_hh =
                ar.take_weight("decoder.lstm.weight_hh_l0", Some(4 * hidden), Some(hidden))?;
            let b_ih = ar.take_f32_vec("decoder.lstm.bias_ih_l0", 4 * hidden)?;
            let b_hh = ar.take_f32_vec("decoder.lstm.bias_hh_l0", 4 * hidden)?;
            let proj = ar.take_linear("decoder.lstm_proj", false, Some(dec_dim), Some(hidden))?;
            let gate = ar.take_scalar("decoder.lstm_gate_m.g")?;
            Some(DecLstm {
                hidden,
                w_ih,
                w_hh,
                b_ih,
                b_hh,
                proj,
                gate,
            })
        } else {
            None
        };

        let lang_dec = if ar.has_tensor("lang_dec.weight") {
            let ld = ar.take_f32("lang_dec.weight")?.1;
            if ld.len() < n_langs * dec_dim {
                return Err("transducer: lang_dec.weight too small".to_string());
            }
            (0..n_langs)
                .map(|k| ld[k * dec_dim..(k + 1) * dec_dim].to_vec())
                .collect()
        } else {
            Vec::new()
        };

        let enc_proj = ar.take_linear("joiner.encoder_proj", true, None, Some(enc_dim))?;
        let jdim = enc_proj.out_dim();
        let dec_proj = ar.take_linear("joiner.decoder_proj", true, Some(jdim), Some(dec_dim))?;

        let tied_cfg = ar.cfg_usize_or("tied_output_embed", 0, 0, 1)? == 1;
        let has_out_weight = ar.has_tensor("joiner.output_linear.weight");
        let tied_output_embed = tied_cfg && !has_out_weight;

        let (vocab_size, out_head, full_bias) = if tied_output_embed {
            if dec_dim != jdim {
                return Err(format!(
                    "transducer: tied_output_embed=1 requires dec_dim ({dec_dim}) == jdim ({jdim})"
                ));
            }
            let bias = if ar.has_tensor("joiner.output_linear.bias") {
                Some(ar.take_f32_vec("joiner.output_linear.bias", emb_vocab)?)
            } else {
                None
            };
            (emb_vocab, OutputHead::Tied { bias: bias.clone() }, bias)
        } else {
            let w = ar.take_weight("joiner.output_linear.weight", None, Some(jdim))?;
            let vocab = w.rows();
            if vocab > emb_vocab {
                return Err(format!(
                    "transducer: joiner vocab ({vocab}) > decoder embedding vocab ({emb_vocab})"
                ));
            }
            let bias = if ar.has_tensor("joiner.output_linear.bias") {
                Some(ar.take_f32_vec("joiner.output_linear.bias", vocab)?)
            } else {
                None
            };
            (
                vocab,
                OutputHead::Separate {
                    weight: w,
                    bias: bias.clone(),
                },
                bias,
            )
        };

        let shared = ar.cfg_usize_or("shared", 0, 0, 1 << 16)?;
        let lang_size = ar.cfg_usize_or("lang_size", 0, 0, 1 << 16)?;
        let first_all = ar.cfg.get("first_block_all").is_none_or(|&v| v != 0);

        let mut lang_ids = Vec::with_capacity(n_langs);
        if shared + lang_size > 0 && shared + n_langs * lang_size <= vocab_size {
            let shared_u = shared as u32;
            let size_u = lang_size as u32;
            for k in 0..(n_langs as u32) {
                let mine: BTreeSet<char> = langs[k as usize].own.chars().collect();
                let theirs: BTreeSet<char> = langs
                    .iter()
                    .flat_map(|l| l.own.chars())
                    .filter(|c| !mine.contains(c))
                    .collect();
                let first = if first_all || k == 0 {
                    shared_u + size_u
                } else {
                    shared_u
                };
                let mut ids: Vec<u32> = (0..first).collect();
                if k != 0 {
                    ids.extend((shared_u + k * size_u)..(shared_u + (k + 1) * size_u));
                }
                if !theirs.is_empty() {
                    ids.retain(|&id| {
                        !ar.pieces
                            .get(id as usize)
                            .is_some_and(|p| p.chars().any(|c| theirs.contains(&c)))
                    });
                }
                if ids.first() != Some(&0) {
                    return Err("transducer: language token table must start with blank 0".into());
                }
                let sub_bias = full_bias
                    .as_ref()
                    .map(|fb| ids.iter().map(|&id| fb[id as usize]).collect());
                let is_full = ids.len() == vocab_size
                    && ids.iter().enumerate().all(|(i, &id)| id as usize == i);
                lang_ids.push((ids, sub_bias, is_full));
            }
        } else {
            // Unified bilingual vocabulary: all tokens 0..vocab_size available for every language
            let ids: Vec<u32> = (0..(vocab_size as u32)).collect();
            for _ in 0..n_langs {
                lang_ids.push((ids.clone(), full_bias.clone(), true));
            }
        }

        let dur_proj = if ar.has_tensor("joiner.duration_linear.weight") {
            let d = ar.take_linear("joiner.duration_linear", true, None, Some(jdim))?;
            if d.out_dim() < 2 {
                return Err("transducer: duration_linear must have >= 2 outputs".to_string());
            }
            Some(d)
        } else {
            None
        };

        Ok(Self {
            dec_emb,
            dec_conv,
            dec_conv2,
            dec_lstm,
            lang_dec,
            enc_proj,
            dec_proj,
            out_head,
            lang_ids,
            dur_proj,
            dec_dim,
            context,
            vocab_size,
            tied_output_embed,
            langs,
        })
    }

    /// Returns `true` if this transducer includes a TDT duration head.
    #[must_use]
    pub fn has_tdt(&self) -> bool {
        self.dur_proj.is_some()
    }

    /// Creates a fresh decoder state initialized with `context` blank tokens (or `-1` left pad +
    /// initial LSTM step on blank `0` for Zipformer v9a LSTM decoders).
    #[must_use]
    pub fn new_state(&self, lang: usize) -> DecoderState {
        let lang_idx = lang.min(self.lang_ids.len().saturating_sub(1));
        let (ctx, mut lstm_h, mut lstm_c) = if let Some(lstm) = &self.dec_lstm {
            let mut c = vec![-1i32; self.context];
            if let Some(last) = c.last_mut() {
                *last = 0;
            }
            let mut h = vec![0.0f32; lstm.hidden];
            let mut cell = vec![0.0f32; lstm.hidden];
            let mut e0 = vec![0.0f32; self.dec_dim];
            self.dec_emb.decode_row_into(0, &mut e0);
            lstm.step(&e0, &mut h, &mut cell);
            (c, h, cell)
        } else {
            (vec![0i32; self.context], Vec::new(), Vec::new())
        };
        let out = self.decoder_out(&ctx, &lstm_h, lang_idx);
        let _ = (&mut lstm_h, &mut lstm_c);
        DecoderState {
            ctx,
            lstm_h,
            lstm_c,
            out,
            lang: lang_idx,
            skip: 0,
            run: 0,
        }
    }

    fn decoder_conv2_pre(&self, ctx: &[i32], c2: &DecConv2, dw: &mut [f32], last_h1: &mut [f32]) {
        let d = self.dec_dim;
        let c = self.context;
        let k2 = c2.k2;
        let k1 = c + 1 - k2;
        let mut rows = vec![0.0f32; c * d];
        for (idx, &tok) in ctx[ctx.len() - c..].iter().enumerate() {
            if tok >= 0 {
                let r = (tok as usize).min(self.dec_emb.rows() - 1);
                self.dec_emb
                    .decode_row_into(r, &mut rows[idx * d..(idx + 1) * d]);
            }
        }
        let mut h1 = vec![0.0f32; k2 * d];
        for t in 0..k2 {
            let h1_t = &mut h1[t * d..(t + 1) * d];
            for o in 0..d {
                let g = o / 4;
                let mut acc = 0.0f32;
                for i in 0..4 {
                    for k in 0..k1 {
                        acc += self.dec_conv[(o * 4 + i) * k1 + k] * rows[(t + k) * d + g * 4 + i];
                    }
                }
                h1_t[o] = acc.max(0.0);
            }
        }
        for o in 0..d {
            let mut acc = c2.dw_b[o];
            for t in 0..k2 {
                acc += c2.dw_w[o * k2 + t] * h1[t * d + o];
            }
            dw[o] = acc;
        }
        last_h1.copy_from_slice(&h1[(k2 - 1) * d..k2 * d]);
    }

    fn decoder_y(&self, ctx: &[i32]) -> Vec<f32> {
        let d = self.dec_dim;
        let c = self.context;
        if let Some(c2) = &self.dec_conv2 {
            let mut dw = vec![0.0f32; d];
            let mut y = vec![0.0f32; d];
            self.decoder_conv2_pre(ctx, c2, &mut dw, &mut y);
            let vg = c2.lin_in.apply(&dw, 1);
            let half = d / 2;
            let mut mid = vec![0.0f32; half];
            for j in 0..half {
                let g = vg[half + j];
                mid[j] = vg[j] * (g * sigmoid(g));
            }
            let res = c2.lin_out.apply(&mid, 1);
            for o in 0..d {
                y[o] += c2.gate * res[o];
            }
            return y;
        }

        let mut rows = vec![0.0f32; c * d];
        for (idx, &tok) in ctx[ctx.len() - c..].iter().enumerate() {
            if tok >= 0 {
                let r = (tok as usize).min(self.dec_emb.rows() - 1);
                self.dec_emb
                    .decode_row_into(r, &mut rows[idx * d..(idx + 1) * d]);
            }
        }
        let mut y = vec![0.0f32; d];
        for o in 0..d {
            let g = o / 4;
            let mut acc = 0.0f32;
            for i in 0..4 {
                for k in 0..c {
                    acc += self.dec_conv[(o * 4 + i) * c + k] * rows[k * d + g * 4 + i];
                }
            }
            y[o] = acc.max(0.0);
        }
        y
    }

    fn decoder_out(&self, ctx: &[i32], lstm_h: &[f32], lang: usize) -> Vec<f32> {
        let mut y = self.decoder_y(ctx);
        if let Some(lstm) = &self.dec_lstm
            && lstm_h.len() == lstm.hidden
        {
            let lp = lstm.proj.apply(lstm_h, 1);
            for (a, &b) in y.iter_mut().zip(&lp) {
                *a += lstm.gate * b;
            }
        }
        if let Some(lv) = self.lang_dec.get(lang) {
            for (a, &b) in y.iter_mut().zip(lv) {
                *a += b;
            }
        }
        self.dec_proj.apply(&y, 1)
    }

    fn advance(&self, dec: &mut DecoderState, id: u32) {
        dec.ctx.push(id as i32);
        if let Some(lstm) = &self.dec_lstm {
            let r = (id as usize).min(self.dec_emb.rows() - 1);
            let mut emb = vec![0.0f32; self.dec_dim];
            self.dec_emb.decode_row_into(r, &mut emb);
            lstm.step(&emb, &mut dec.lstm_h, &mut dec.lstm_c);
        }
        dec.out = self.decoder_out(&dec.ctx, &dec.lstm_h, dec.lang);
    }

    fn advance_batch(&self, decs: &mut [&mut DecoderState], ids: &[u32]) {
        let n = decs.len();
        if n == 0 {
            return;
        }
        let d = self.dec_dim;
        let mut ys = if let Some(c2) = &self.dec_conv2 {
            let mut dws = vec![0.0f32; n * d];
            let mut last_h1s = vec![0.0f32; n * d];
            for (b, (dec, &id)) in decs.iter_mut().zip(ids).enumerate() {
                dec.ctx.push(id as i32);
                self.decoder_conv2_pre(
                    &dec.ctx,
                    c2,
                    &mut dws[b * d..(b + 1) * d],
                    &mut last_h1s[b * d..(b + 1) * d],
                );
            }
            let vg = c2.lin_in.apply(&dws, n);
            let half = d / 2;
            let mut mids = vec![0.0f32; n * half];
            for b in 0..n {
                let vgr = &vg[b * d..(b + 1) * d];
                let mr = &mut mids[b * half..(b + 1) * half];
                for j in 0..half {
                    let g = vgr[half + j];
                    mr[j] = vgr[j] * (g * sigmoid(g));
                }
            }
            let res = c2.lin_out.apply(&mids, n);
            for o in 0..(n * d) {
                last_h1s[o] += c2.gate * res[o];
            }
            last_h1s
        } else {
            let mut ys = Vec::with_capacity(n * d);
            for (dec, &id) in decs.iter_mut().zip(ids) {
                dec.ctx.push(id as i32);
                ys.extend(self.decoder_y(&dec.ctx));
            }
            ys
        };

        if let Some(lstm) = &self.dec_lstm {
            let mut emb = vec![0.0f32; d];
            for (b, (dec, &id)) in decs.iter_mut().zip(ids).enumerate() {
                let r = (id as usize).min(self.dec_emb.rows() - 1);
                self.dec_emb.decode_row_into(r, &mut emb);
                lstm.step(&emb, &mut dec.lstm_h, &mut dec.lstm_c);
                let lp = lstm.proj.apply(&dec.lstm_h, 1);
                let dst = &mut ys[b * d..(b + 1) * d];
                for (a, &v) in dst.iter_mut().zip(&lp) {
                    *a += lstm.gate * v;
                }
            }
        }

        if !self.lang_dec.is_empty() {
            for (b, dec) in decs.iter().enumerate() {
                if let Some(lv) = self.lang_dec.get(dec.lang) {
                    let dst = &mut ys[b * d..(b + 1) * d];
                    for (a, &v) in dst.iter_mut().zip(lv) {
                        *a += v;
                    }
                }
            }
        }
        let o = self.dec_proj.apply(&ys, n);
        let jd = self.dec_proj.out_dim();
        for (b, dec) in decs.iter_mut().enumerate() {
            dec.out.clear();
            dec.out.extend_from_slice(&o[b * jd..(b + 1) * jd]);
        }
    }

    fn apply_output_into(&self, h: &[f32], t: usize, lang: usize, out: &mut [f32]) {
        let (ids, sub_bias, is_full) = &self.lang_ids[lang];
        match &self.out_head {
            OutputHead::Separate { weight, bias } => {
                if *is_full {
                    weight.apply_into(h, t, bias.as_deref(), out);
                } else {
                    weight.apply_subset_into(h, t, ids, sub_bias.as_deref(), out);
                }
            }
            OutputHead::Tied { bias } => {
                if *is_full {
                    self.dec_emb.apply_into(h, t, bias.as_deref(), out);
                } else {
                    self.dec_emb
                        .apply_subset_into(h, t, ids, sub_bias.as_deref(), out);
                }
            }
        }
    }

    fn apply_output(&self, h: &[f32], t: usize, lang: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; t * self.lang_ids[lang].0.len()];
        self.apply_output_into(h, t, lang, &mut out);
        out
    }

    fn joint_rows(&self, ep: &[f32], frame: usize, decs: &[&DecoderState]) -> Vec<f32> {
        let jd = self.enc_proj.out_dim();
        let e = &ep[frame * jd..(frame + 1) * jd];
        let mut h = vec![0.0f32; decs.len() * jd];
        for (b, dec) in decs.iter().enumerate() {
            let hr = &mut h[b * jd..(b + 1) * jd];
            for c in 0..jd {
                hr[c] = tanh_fast(e[c] + dec.out[c]);
            }
        }
        h
    }

    /// Runs greedy decoding (TDT if duration head is present, else RNN-T) continuing from `dec`.
    pub fn greedy(
        &self,
        enc: &[f32],
        t: usize,
        lang: usize,
        dec: &mut DecoderState,
        frame0: u32,
    ) -> Vec<DecodedToken> {
        if t == 0 {
            return Vec::new();
        }
        let lang_idx = lang.min(self.lang_ids.len().saturating_sub(1));
        if dec.lang != lang_idx {
            dec.lang = lang_idx;
            dec.out = self.decoder_out(&dec.ctx, &dec.lstm_h, lang_idx);
        }
        if let Some(dur) = &self.dur_proj {
            return self.greedy_tdt(dur, enc, t, lang_idx, dec, frame0);
        }
        self.greedy_rnnt(enc, t, lang_idx, dec, frame0)
    }

    /// Exact adaptive speculative batched greedy RNN-T decoding: during consecutive blank runs,
    /// `dec.out` is invariant, so we speculate `4..8` frames in one `4x4` SIMD GEMM pass and
    /// immediately discard tail speculations on any non-blank emission (100% bit-exact parity).
    fn greedy_rnnt(
        &self,
        enc: &[f32],
        t: usize,
        lang: usize,
        dec: &mut DecoderState,
        frame0: u32,
    ) -> Vec<DecodedToken> {
        const MAX_SPEC: usize = 8;
        let ep = self.enc_proj.apply(enc, t);
        let jd = self.enc_proj.out_dim();
        let ids = &self.lang_ids[lang].0;
        let vn = ids.len();
        let mut toks = Vec::new();
        let mut h_buf = vec![0.0f32; MAX_SPEC * jd];
        let mut logit_buf = vec![0.0f32; MAX_SPEC * vn];
        let mut i = 0usize;
        let mut blanks_in_row = 0usize;

        while i < t {
            let spec_k = if blanks_in_row < 2 {
                1
            } else if blanks_in_row < 6 {
                4
            } else {
                MAX_SPEC
            }
            .min(t - i);

            for s in 0..spec_k {
                let e = &ep[(i + s) * jd..(i + s + 1) * jd];
                tanh_add_f32(&mut h_buf[s * jd..(s + 1) * jd], e, &dec.out);
            }
            self.apply_output_into(
                &h_buf[..spec_k * jd],
                spec_k,
                lang,
                &mut logit_buf[..spec_k * vn],
            );

            let mut emitted_at: Option<usize> = None;
            for s in 0..spec_k {
                let logit = &logit_buf[s * vn..(s + 1) * vn];
                let (best, best_val) = argmax_val(logit, 0);
                let id = ids[best];
                if id == 0 {
                    blanks_in_row += 1;
                    continue;
                }
                let lse = log_sum_exp(logit, best_val);
                toks.push(DecodedToken {
                    id,
                    frame: frame0 + (i + s) as u32,
                    logp: best_val - lse,
                });
                self.advance(dec, id);
                blanks_in_row = 0;
                emitted_at = Some(i + s);
                break;
            }

            if let Some(frame_idx) = emitted_at {
                // Up to `RNNT_MAX_SYM - 1` additional symbols on the same frame
                let e = &ep[frame_idx * jd..(frame_idx + 1) * jd];
                for _ in 1..RNNT_MAX_SYM {
                    tanh_add_f32(&mut h_buf[..jd], e, &dec.out);
                    self.apply_output_into(&h_buf[..jd], 1, lang, &mut logit_buf[..vn]);
                    let (best, best_val) = argmax_val(&logit_buf[..vn], 0);
                    let id = ids[best];
                    if id == 0 {
                        break;
                    }
                    let lse = log_sum_exp(&logit_buf[..vn], best_val);
                    toks.push(DecodedToken {
                        id,
                        frame: frame0 + frame_idx as u32,
                        logp: best_val - lse,
                    });
                    self.advance(dec, id);
                }
                i = frame_idx + 1;
            } else {
                i += spec_k;
            }
        }
        toks
    }

    fn greedy_tdt(
        &self,
        dur: &Linear,
        enc: &[f32],
        t: usize,
        lang: usize,
        dec: &mut DecoderState,
        frame0: u32,
    ) -> Vec<DecodedToken> {
        let ep = self.enc_proj.apply(enc, t);
        let jd = self.enc_proj.out_dim();
        let ids = &self.lang_ids[lang].0;
        let mut toks = Vec::new();
        let mut h = vec![0.0f32; jd];
        let mut logit = vec![0.0f32; ids.len()];
        let mut dl = vec![0.0f32; dur.out_dim()];
        let mut i = dec.skip;
        while i < t {
            let e = &ep[i * jd..(i + 1) * jd];
            tanh_add_f32(&mut h, e, &dec.out);
            self.apply_output_into(&h, 1, lang, &mut logit);
            dur.apply_into(&h, 1, &mut dl);
            let (best, best_val) = argmax_val(&logit, 0);
            let id = ids[best];
            let mut d;
            if id == 0 {
                d = argmax_val(&dl, 1).0;
                dec.run = 0;
            } else {
                d = argmax_val(&dl, 0).0;
                let lse = log_sum_exp(&logit, best_val);
                toks.push(DecodedToken {
                    id,
                    frame: frame0 + i as u32,
                    logp: best_val - lse,
                });
                self.advance(dec, id);
                dec.run = if d == 0 { dec.run + 1 } else { 0 };
                if dec.run >= TDT_MAX_SYM {
                    d = 1;
                    dec.run = 0;
                }
            }
            i += d;
        }
        dec.skip = i.saturating_sub(t);
        toks
    }

    /// Runs full-utterance decoding (beam search when `beam > 1`, greedy when `beam <= 1`).
    #[must_use]
    pub fn decode(&self, enc: &[f32], t: usize, lang: usize, beam: usize) -> Vec<DecodedToken> {
        if t == 0 {
            return Vec::new();
        }
        let lang_idx = lang.min(self.lang_ids.len().saturating_sub(1));
        if beam <= 1 {
            let mut dec = self.new_state(lang_idx);
            return self.greedy(enc, t, lang_idx, &mut dec, 0);
        }
        if let Some(dur) = &self.dur_proj {
            self.beam_tdt(dur, enc, t, lang_idx, beam)
        } else {
            self.beam_rnnt(enc, t, lang_idx, beam)
        }
    }

    fn beam_rnnt(&self, enc: &[f32], t: usize, lang: usize, beam: usize) -> Vec<DecodedToken> {
        let ep = self.enc_proj.apply(enc, t);
        let ids = &self.lang_ids[lang].0;
        let mut hyps = vec![BeamHyp {
            dec: self.new_state(lang),
            logp: 0.0,
            toks: Vec::new(),
            pending: false,
        }];
        let mut cand: Vec<(f32, usize, usize, f32)> = Vec::with_capacity(beam + 1);
        let mut pend: Vec<u32> = Vec::with_capacity(beam);

        for i in 0..t {
            cand.clear();
            let nh = hyps.len();
            let dec_refs: Vec<&DecoderState> = hyps.iter().map(|h| &h.dec).collect();
            let hrows = self.joint_rows(&ep, i, &dec_refs);
            let lg = self.apply_output(&hrows, nh, lang);
            let vn = ids.len();
            for (hi, hy) in hyps.iter().enumerate() {
                let logit = &lg[hi * vn..(hi + 1) * vn];
                let (_, m) = argmax_val(logit, 0);
                let lse = log_sum_exp(logit, m);
                for (k, &v) in logit.iter().enumerate() {
                    let score = hy.logp + v - lse;
                    let dominates = cand
                        .last()
                        .is_none_or(|last| score.total_cmp(&last.0).is_gt());
                    if cand.len() < beam || dominates {
                        let pos = cand
                            .iter()
                            .position(|c| score.total_cmp(&c.0).is_gt())
                            .unwrap_or(cand.len());
                        cand.insert(pos, (score, hi, k, v - lse));
                        if cand.len() > beam {
                            cand.pop();
                        }
                    }
                }
            }

            let mut next: Vec<BeamHyp> = Vec::with_capacity(cand.len());
            for &(score, hi, k, lp) in &cand {
                let id = ids[k];
                let mut hy = hyps[hi].clone();
                hy.logp = score;
                if id != 0 {
                    hy.toks.push(DecodedToken {
                        id,
                        frame: i as u32,
                        logp: lp,
                    });
                    hy.pending = true;
                }
                merge_hyp(&mut next, hy);
            }

            pend.clear();
            for h in &next {
                if h.pending
                    && let Some(last) = h.toks.last()
                {
                    pend.push(last.id);
                }
            }
            let mut decs: Vec<&mut DecoderState> = next
                .iter_mut()
                .filter(|h| h.pending)
                .map(|h| {
                    h.pending = false;
                    &mut h.dec
                })
                .collect();
            self.advance_batch(&mut decs, &pend);
            hyps = next;
        }
        best_hyp(&hyps)
    }

    fn beam_tdt(
        &self,
        dur: &Linear,
        enc: &[f32],
        t: usize,
        lang: usize,
        beam: usize,
    ) -> Vec<DecodedToken> {
        let ep = self.enc_proj.apply(enc, t);
        let ids = &self.lang_ids[lang].0;
        let vn = ids.len();
        let mut buckets: Vec<Vec<BeamHyp>> = (0..t).map(|_| Vec::new()).collect();
        let mut done: Vec<BeamHyp> = Vec::new();
        buckets[0].push(BeamHyp {
            dec: self.new_state(lang),
            logp: 0.0,
            toks: Vec::new(),
            pending: false,
        });

        let mut lt = Vec::with_capacity(vn);
        let mut ld = Vec::new();
        let mut pend = Vec::with_capacity(beam);
        let mut top: Vec<(f32, usize)> = Vec::with_capacity(beam + 1);
        let mut cand: Vec<(f32, usize, usize)> = Vec::with_capacity(beam + 1);

        for i in 0..t {
            let mut cur = core::mem::take(&mut buckets[i]);
            for _round in 0..=TDT_MAX_SYM {
                if cur.is_empty() {
                    break;
                }
                let keep = beam.min(cur.len());
                for j in 0..keep {
                    let mut best = j;
                    for m in (j + 1)..cur.len() {
                        if cur[m].logp.total_cmp(&cur[best].logp).is_gt() {
                            best = m;
                        }
                    }
                    cur.swap(j, best);
                }
                cur.truncate(keep);

                pend.clear();
                for h in &cur {
                    if h.pending
                        && let Some(last) = h.toks.last()
                    {
                        pend.push(last.id);
                    }
                }
                {
                    let mut decs: Vec<&mut DecoderState> = cur
                        .iter_mut()
                        .filter(|h| h.pending)
                        .map(|h| {
                            h.pending = false;
                            &mut h.dec
                        })
                        .collect();
                    self.advance_batch(&mut decs, &pend);
                }

                let mut stay: Vec<BeamHyp> = Vec::new();
                let nh = cur.len();
                let dec_refs: Vec<&DecoderState> = cur.iter().map(|h| &h.dec).collect();
                let hrows = self.joint_rows(&ep, i, &dec_refs);
                let lgall = self.apply_output(&hrows, nh, lang);
                let ldall = dur.apply(&hrows, nh);
                let dn = dur.out_dim();

                for (hi, hy) in cur.iter().enumerate() {
                    log_softmax_into(&lgall[hi * vn..(hi + 1) * vn], &mut lt);
                    log_softmax_into(&ldall[hi * dn..(hi + 1) * dn], &mut ld);

                    let kk = beam.min(lt.len());
                    top.clear();
                    for (idx, &val) in lt.iter().enumerate() {
                        let dominates = top.last().is_none_or(|&(v, _)| val > v);
                        if top.len() < kk || dominates {
                            let pos = top.iter().position(|&(v, _)| val > v).unwrap_or(top.len());
                            top.insert(pos, (val, idx));
                            if top.len() > kk {
                                top.pop();
                            }
                        }
                    }

                    cand.clear();
                    for &(val, k) in &top {
                        for (d, &l) in ld.iter().enumerate() {
                            if ids[k] == 0 && d == 0 {
                                continue;
                            }
                            let score = hy.logp + val + l;
                            let dominates = cand
                                .last()
                                .is_none_or(|last| score.total_cmp(&last.0).is_gt());
                            if cand.len() < beam || dominates {
                                let pos = cand
                                    .iter()
                                    .position(|c| score.total_cmp(&c.0).is_gt())
                                    .unwrap_or(cand.len());
                                cand.insert(pos, (score, k, d));
                                if cand.len() > beam {
                                    cand.pop();
                                }
                            }
                        }
                    }

                    for &(score, k, d) in &cand {
                        let id = ids[k];
                        let mut nhy = hy.clone();
                        nhy.logp = score;
                        if id != 0 {
                            nhy.toks.push(DecodedToken {
                                id,
                                frame: i as u32,
                                logp: lt[k],
                            });
                            nhy.pending = true;
                        }
                        if d == 0 {
                            merge_hyp(&mut stay, nhy);
                        } else if i + d >= t {
                            merge_hyp(&mut done, nhy);
                        } else {
                            merge_hyp(&mut buckets[i + d], nhy);
                        }
                    }
                }
                cur = stay;
            }
            for mut hy in cur {
                if hy.pending {
                    let id = hy.toks.last().map_or(0, |x| x.id);
                    self.advance(&mut hy.dec, id);
                    hy.pending = false;
                }
                if i + 1 >= t {
                    merge_hyp(&mut done, hy);
                } else {
                    merge_hyp(&mut buckets[i + 1], hy);
                }
            }
        }
        best_hyp(&done)
    }
}

#[inline]
fn argmax_val(v: &[f32], from: usize) -> (usize, f32) {
    let mut best_i = from;
    let mut best_v = v[from];
    for (j, &val) in v.iter().enumerate().skip(from + 1) {
        if val > best_v {
            best_v = val;
            best_i = j;
        }
    }
    (best_i, best_v)
}

#[inline]
fn log_softmax_into(v: &[f32], dst: &mut Vec<f32>) {
    let (_, m) = argmax_val(v, 0);
    let lse = log_sum_exp(v, m);
    dst.clear();
    dst.extend(v.iter().map(|&x| x - lse));
}

#[inline]
fn same_tokens(a: &BeamHyp, b: &BeamHyp) -> bool {
    a.toks.len() == b.toks.len() && a.toks.iter().zip(&b.toks).all(|(x, y)| x.id == y.id)
}

fn merge_hyp(list: &mut Vec<BeamHyp>, hy: BeamHyp) {
    if let Some(existing) = list.iter_mut().find(|o| same_tokens(o, &hy)) {
        let hi = existing.logp.max(hy.logp);
        let lo = existing.logp.min(hy.logp);
        existing.logp = hi + ln_fast(1.0 + exp_fast(lo - hi));
    } else {
        list.push(hy);
    }
}

fn best_hyp(hyps: &[BeamHyp]) -> Vec<DecodedToken> {
    hyps.iter()
        .max_by(|a, b| a.logp.total_cmp(&b.logp))
        .map(|h| h.toks.clone())
        .unwrap_or_default()
}

// --------------------------------------------------------------------------- Bilingual zh+en text formatting

#[inline]
fn is_cjk(c: char) -> bool {
    matches!(
        c as u32,
        0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0x20000..=0x2A6DF
            | 0x3000..=0x303F
            | 0xFF00..=0xFFEF
    )
}

#[inline]
fn is_no_space_before_punct(c: char) -> bool {
    matches!(
        c,
        '.' | ','
            | '!'
            | '?'
            | ';'
            | ':'
            | ')'
            | ']'
            | '}'
            | '%'
            | '，'
            | '。'
            | '！'
            | '？'
            | '；'
            | '：'
            | '、'
            | '）'
            | '》'
            | '」'
            | '』'
            | '】'
            | '”'
            | '’'
    )
}

#[inline]
fn is_open_punct(c: char) -> bool {
    matches!(
        c,
        '(' | '[' | '{' | '（' | '《' | '「' | '『' | '【' | '“' | '‘'
    )
}

#[inline]
fn is_special_piece(p: &str) -> bool {
    matches!(
        p,
        "<blk>" | "<blank>" | "<eou>" | "<unk>" | "<sos>" | "<eos>" | "<sos/eos>" | "<pad>"
    )
}

/// Formats decoded subword pieces into clean bilingual `zh+en` text:
/// - Strips spaces between adjacent CJK characters and CJK punctuation
/// - Preserves English `▁` (`\u{2581}`) word boundaries and code-switching spaces
/// - Removes stray spaces before closing/sentence punctuation.
#[must_use]
pub fn format_bilingual_pieces<'a>(pieces: impl IntoIterator<Item = &'a str>) -> String {
    let mut raw = String::new();
    for piece in pieces {
        if piece.is_empty() || is_special_piece(piece) {
            continue;
        }
        raw.push_str(piece);
    }

    let chars: Vec<char> = raw.chars().collect();
    let mut out = String::with_capacity(raw.len());
    let mut pending_space = false;

    for ch in chars {
        if ch == '▁' || ch == ' ' {
            if !out.is_empty() {
                pending_space = true;
            }
            continue;
        }

        if pending_space {
            let prev = out.chars().next_back();
            let suppress = match prev {
                None => true,
                Some(p) => {
                    is_no_space_before_punct(ch) || is_open_punct(p) || (is_cjk(p) && is_cjk(ch))
                }
            };
            if !suppress {
                out.push(' ');
            }
            pending_space = false;
        }

        out.push(ch);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilingual_text_formatting_handles_zh_en_and_code_switching() {
        assert_eq!(
            format_bilingual_pieces(["▁hello", "▁world", "!"]),
            "hello world!"
        );
        assert_eq!(
            format_bilingual_pieces(["▁你", "▁好", "，", "▁世", "▁界", "。"]),
            "你好，世界。"
        );
        assert_eq!(
            format_bilingual_pieces(["▁我", "▁们", "▁用", "▁Rust", "▁写", "▁代", "▁码", "。"]),
            "我们用 Rust 写代码。"
        );
        assert_eq!(
            format_bilingual_pieces(["<blk>", "▁Chat", "GPT", "▁is", "▁fast", ".", "<eou>"]),
            "ChatGPT is fast."
        );
    }
}
