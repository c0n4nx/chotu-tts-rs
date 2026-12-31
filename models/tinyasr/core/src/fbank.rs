//! Exact 80-bin Kaldi log-mel filterbank (`kaldi-native-fbank` defaults for Zipformer/Zapformer):
//! 16 kHz, 400-sample Povey window (`pow(0.85)`), 160-sample shift, DC offset removal,
//! pre-emphasis `0.97`, 512-point real FFT via 256-point complex FFT, 20–7600 Hz, mirror padding,
//! `snip_edges = false`, streaming-ready, zero `libm`.

use crate::math::{ln_f64, ln_fast, powf_f64, sin_cos_f64};

/// Number of log-mel filterbank bins (`80`).
pub const FBANK_BINS: usize = 80;
/// Expected input audio sample rate (`16_000` Hz).
pub const SAMPLE_RATE: u32 = 16_000;
const WIN_LEN: usize = 400;
const FRAME_SHIFT: usize = 160;
const FFT_SIZE: usize = 512;

#[derive(Debug, Clone)]
struct MelFilter {
    first: usize,
    weights: Vec<f32>,
}

/// Streaming-ready 80-bin Kaldi log-mel filterbank extractor.
#[derive(Debug, Clone)]
pub struct Fbank {
    window: [f32; WIN_LEN],
    mel: Vec<MelFilter>,
    tw: [(f32, f32); FFT_SIZE / 2],
}

#[inline]
fn mel_scale(freq_hz: f64) -> f64 {
    1127.0 * ln_f64(1.0 + freq_hz / 700.0)
}

impl Default for Fbank {
    fn default() -> Self {
        Self::new()
    }
}

impl Fbank {
    /// Initializes Povey window, triangular mel filterbank (20–7600 Hz), and FFT twiddle table.
    #[must_use]
    pub fn new() -> Self {
        let mut window = [0.0f32; WIN_LEN];
        for (i, w) in window.iter_mut().enumerate() {
            let angle = 2.0 * core::f64::consts::PI * (i as f64) / ((WIN_LEN - 1) as f64);
            let (_, c) = sin_cos_f64(angle);
            let hann = (0.5 - 0.5 * c).max(0.0);
            *w = powf_f64(hann, 0.85) as f32;
        }

        let lo = mel_scale(20.0);
        let hi = mel_scale(8000.0 - 400.0);
        let delta = (hi - lo) / ((FBANK_BINS + 1) as f64);
        let mut mel = Vec::with_capacity(FBANK_BINS);
        for b in 0..FBANK_BINS {
            let left = lo + (b as f64) * delta;
            let center = lo + ((b + 1) as f64) * delta;
            let right = lo + ((b + 2) as f64) * delta;
            let mut first = usize::MAX;
            let mut weights = Vec::new();
            for i in 0..(FFT_SIZE / 2) {
                let m = mel_scale((i as f64) * (SAMPLE_RATE as f64) / (FFT_SIZE as f64));
                if m > left && m < right {
                    if first == usize::MAX {
                        first = i;
                    }
                    let w = if m <= center {
                        (m - left) / (center - left)
                    } else {
                        (right - m) / (right - center)
                    };
                    weights.push(w as f32);
                }
            }
            if first == usize::MAX {
                first = 0;
            }
            mel.push(MelFilter { first, weights });
        }

        let mut tw = [(0.0f32, 0.0f32); FFT_SIZE / 2];
        for (k, entry) in tw.iter_mut().enumerate() {
            let a = -2.0 * core::f64::consts::PI * (k as f64) / (FFT_SIZE as f64);
            let (s, c) = sin_cos_f64(a);
            *entry = (c as f32, s as f32);
        }

        Self { window, mel, tw }
    }

    /// Total number of frames for `n` samples (`snip_edges = false`).
    #[inline]
    #[must_use]
    pub const fn num_frames(n: usize) -> usize {
        (n + FRAME_SHIFT / 2) / FRAME_SHIFT
    }

    /// Number of streaming frames whose full window `[160*i - 120, 160*i + 280)` is already
    /// available in the first `n` samples.
    #[inline]
    #[must_use]
    pub const fn num_ready(n: usize) -> usize {
        if n < 280 {
            0
        } else {
            (n - 280) / FRAME_SHIFT + 1
        }
    }

    /// Computes frame `i` (`FBANK_BINS` values) from audio slice `x` starting at global sample
    /// offset `off` (total samples seen so far `n = off + x.len()`, mirrored past either end).
    pub fn frame(&self, x: &[f32], off: usize, i: usize, out: &mut [f32]) {
        let total = off + x.len();
        if total == 0 || x.is_empty() {
            let floor = ln_fast(f32::EPSILON);
            for v in out.iter_mut().take(FBANK_BINS) {
                *v = floor;
            }
            return;
        }
        let n = total as isize;
        let start =
            (i * FRAME_SHIFT) as isize + (FRAME_SHIFT / 2) as isize - (WIN_LEN / 2) as isize;
        let mut w = [0.0f32; WIN_LEN];
        if start >= off as isize && (start as usize + WIN_LEN) <= total {
            let s0 = start as usize - off;
            w.copy_from_slice(&x[s0..s0 + WIN_LEN]);
        } else {
            for (j, v) in w.iter_mut().enumerate() {
                let mut s = start + j as isize;
                while s < 0 || s >= n {
                    s = if s < 0 { -s - 1 } else { 2 * n - 1 - s };
                }
                let idx = (s as usize).saturating_sub(off).min(x.len() - 1);
                *v = x[idx];
            }
        }

        // DC offset removal
        let mut sum = 0.0f32;
        for &v in &w {
            sum += v;
        }
        let mean = sum / (WIN_LEN as f32);
        for v in &mut w {
            *v -= mean;
        }

        // Pre-emphasis (0.97)
        for j in (1..WIN_LEN).rev() {
            w[j] -= 0.97 * w[j - 1];
        }
        w[0] -= 0.97 * w[0];

        // 512-point real FFT via 256-point complex FFT (even in re, odd in im)
        const H: usize = FFT_SIZE / 2;
        let mut re = [0.0f32; H];
        let mut im = [0.0f32; H];
        for k in 0..(WIN_LEN / 2) {
            re[k] = w[2 * k] * self.window[2 * k];
            im[k] = w[2 * k + 1] * self.window[2 * k + 1];
        }
        self.fft_half(&mut re, &mut im);

        let mut pow = [0.0f32; H];
        let x0 = re[0] + im[0];
        pow[0] = x0 * x0;
        for k in 1..(H / 2) {
            let nk = H - k;
            let (zr, zi) = (re[k], im[k]);
            let (znr, zni) = (re[nk], im[nk]);
            let (er, ei) = (0.5 * (zr + znr), 0.5 * (zi - zni));
            let (or, oi) = (0.5 * (zi + zni), 0.5 * (znr - zr));
            let (c, s) = self.tw[k];
            let (tr, ti) = (or * c - oi * s, or * s + oi * c);
            let (ar, ai) = (er + tr, ei + ti);
            let (br, bi) = (er - tr, ti - ei);
            pow[k] = ar * ar + ai * ai;
            pow[nk] = br * br + bi * bi;
        }
        let q = H / 2;
        pow[q] = re[q] * re[q] + im[q] * im[q];

        for (o, m) in out.iter_mut().zip(&self.mel) {
            let mut e = 0.0f32;
            for (&mw, &p) in m.weights.iter().zip(&pow[m.first..]) {
                e += mw * p;
            }
            *o = ln_fast(e.max(f32::EPSILON));
        }
    }

    /// Computes frames `lo..hi` (`(hi - lo) * 80` values) from `x` starting at offset `0`.
    #[must_use]
    pub fn frames(&self, x: &[f32], lo: usize, hi: usize) -> Vec<f32> {
        self.frames_at(x, 0, lo, hi)
    }

    /// Computes frames `lo..hi` from audio slice `x` starting at sample offset `off`.
    #[must_use]
    pub fn frames_at(&self, x: &[f32], off: usize, lo: usize, hi: usize) -> Vec<f32> {
        if hi <= lo {
            return Vec::new();
        }
        let count = hi - lo;
        let mut out = vec![0.0f32; count * FBANK_BINS];
        for (j, f) in out.as_chunks_mut::<FBANK_BINS>().0.iter_mut().enumerate() {
            self.frame(x, off, lo + j, f);
        }
        out
    }

    fn fft_half(&self, re: &mut [f32; FFT_SIZE / 2], im: &mut [f32; FFT_SIZE / 2]) {
        const H: usize = FFT_SIZE / 2;
        let mut j = 0usize;
        for i in 1..H {
            let mut bit = H >> 1;
            while (j & bit) != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2usize;
        while len <= H {
            let step = FFT_SIZE / len;
            let half = len / 2;
            for s in (0..H).step_by(len) {
                for k in 0..half {
                    let (c, d) = self.tw[k * step];
                    let a = s + k;
                    let b = a + half;
                    let xr = re[b] * c - im[b] * d;
                    let xi = re[b] * d + im[b] * c;
                    re[b] = re[a] - xr;
                    im[b] = im[a] - xi;
                    re[a] += xr;
                    im[a] += xi;
                }
            }
            len <<= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::sin_cos_fast;

    #[test]
    fn fbank_silence_and_sine_sanity() {
        let fb = Fbank::new();
        assert_eq!(Fbank::num_frames(16_000), 100);
        assert_eq!(Fbank::num_ready(279), 0);
        assert_eq!(Fbank::num_ready(280), 1);

        // Silence produces finite log-floor values
        let silence = vec![0.0f32; 1600];
        let nf = Fbank::num_frames(silence.len());
        let feats_s = fb.frames(&silence, 0, nf);
        assert_eq!(feats_s.len(), nf * FBANK_BINS);
        assert!(feats_s.iter().all(|v| v.is_finite() && *v < -10.0));

        // 1 kHz sine wave concentrates energy around mel bin ~32-40 (mid-band)
        let sine: Vec<f32> = (0..3200)
            .map(|i| {
                let phase = 2.0 * core::f32::consts::PI * 1000.0 * (i as f32) / 16_000.0;
                0.5 * sin_cos_fast(phase).0
            })
            .collect();
        let nf_sin = Fbank::num_frames(sine.len());
        let feats = fb.frames(&sine, 0, nf_sin);
        let mid_frame = &feats[5 * FBANK_BINS..6 * FBANK_BINS];
        let mut peak_bin = 0usize;
        let mut peak_val = f32::NEG_INFINITY;
        for (b, &v) in mid_frame.iter().enumerate() {
            assert!(v.is_finite());
            if v > peak_val {
                peak_val = v;
                peak_bin = b;
            }
        }
        assert!(
            (25..=45).contains(&peak_bin),
            "1 kHz sine peak bin should be mid-band, got {peak_bin}"
        );
        assert!(
            peak_val > 0.0,
            "1 kHz sine peak log-mel energy should be > 0"
        );
    }

    #[test]
    fn fbank_streaming_matches_batch() {
        let fb = Fbank::new();
        let audio: Vec<f32> = (0..4800)
            .map(|i| {
                let p1 = 2.0 * core::f32::consts::PI * 440.0 * (i as f32) / 16_000.0;
                let p2 = 2.0 * core::f32::consts::PI * 1760.0 * (i as f32) / 16_000.0;
                0.3 * sin_cos_fast(p1).0 + 0.2 * sin_cos_fast(p2).1
            })
            .collect();
        let ready = Fbank::num_ready(audio.len());
        let batch = fb.frames(&audio, 0, ready);

        // Streamed with sliding audio buffer starting at off
        let mut streamed = Vec::new();
        let mut buf = Vec::new();
        let mut off = 0usize;
        let mut nfeat = 0usize;
        for chunk in audio.chunks(320) {
            buf.extend_from_slice(chunk);
            let r = Fbank::num_ready(off + buf.len());
            if r > nfeat {
                streamed.extend_from_slice(&fb.frames_at(&buf, off, nfeat, r));
                nfeat = r;
                let keep_from = (nfeat * FRAME_SHIFT).saturating_sub(120).max(off);
                if keep_from > off {
                    buf.drain(..keep_from - off);
                    off = keep_from;
                }
            }
        }
        assert_eq!(batch.len(), streamed.len());
        for (a, b) in batch.iter().zip(&streamed) {
            assert!((a - b).abs() < 1e-6, "streaming mismatch: {a} vs {b}");
        }
    }
}
