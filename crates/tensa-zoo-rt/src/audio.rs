//! Common pure-Rust audio DSP primitives: 512-point radix-2 RFFT/IRFFT, speech RMS auto-gain
//! (`apply_auto_gain`), and lightweight energy-based leading/trailing silence trimming.

use core::f32::consts::PI;

use crate::math::sin_cos_fast;

/// Standard 512-point FFT length (`2^9`).
pub const N_FFT: usize = 512;
/// Positive real-FFT frequency bins (`N_FFT / 2 + 1 = 257`).
pub const N_BINS: usize = N_FFT / 2 + 1;

/// Precomputed radix-2 twiddle and bit-reversal tables for 512-point FFT.
#[derive(Debug, Clone)]
pub struct Fft512 {
    bitrev: [u16; N_FFT],
    tw_re: [f32; N_FFT / 2],
    tw_im: [f32; N_FFT / 2],
}

impl Default for Fft512 {
    fn default() -> Self {
        Self::new()
    }
}

impl Fft512 {
    /// Precomputes bit-reversal indices and `exp(-i * 2*pi*k / 512)` twiddle factors.
    #[must_use]
    pub fn new() -> Self {
        let mut bitrev = [0u16; N_FFT];
        for (i, slot) in bitrev.iter_mut().enumerate() {
            let mut x = i;
            let mut r = 0usize;
            for _ in 0..9 {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            *slot = r as u16;
        }
        let mut tw_re = [0.0f32; N_FFT / 2];
        let mut tw_im = [0.0f32; N_FFT / 2];
        for k in 0..(N_FFT / 2) {
            let ang = -2.0 * PI * (k as f32) / (N_FFT as f32);
            let (s, c) = sin_cos_fast(ang);
            tw_re[k] = c;
            tw_im[k] = s;
        }
        Self {
            bitrev,
            tw_re,
            tw_im,
        }
    }

    fn fft_inplace(&self, re: &mut [f32; N_FFT], im: &mut [f32; N_FFT], inverse: bool) {
        for (i, &rev) in self.bitrev.iter().enumerate() {
            let j = usize::from(rev);
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let im_sign = if inverse { -1.0f32 } else { 1.0f32 };
        let mut len = 2usize;
        while len <= N_FFT {
            let half = len >> 1;
            let step = N_FFT / len;
            let mut start = 0usize;
            while start < N_FFT {
                let mut tw_idx = 0usize;
                for j in 0..half {
                    let wr = self.tw_re[tw_idx];
                    let wi = self.tw_im[tw_idx] * im_sign;
                    let u_idx = start + j;
                    let v_idx = u_idx + half;
                    let vr = re[v_idx];
                    let vi = im[v_idx];
                    let tr = wr * vr - wi * vi;
                    let ti = wr * vi + wi * vr;
                    let ur = re[u_idx];
                    let ui = im[u_idx];
                    re[u_idx] = ur + tr;
                    im[u_idx] = ui + ti;
                    re[v_idx] = ur - tr;
                    im[v_idx] = ui - ti;
                    tw_idx += step;
                }
                start += len;
            }
            len <<= 1;
        }
        if inverse {
            let inv_n = 1.0 / (N_FFT as f32);
            for i in 0..N_FFT {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }

    /// Forward 512-point real FFT (`[512] -> ([257], [257])`).
    pub fn rfft(
        &self,
        input: &[f32; N_FFT],
        out_re: &mut [f32; N_BINS],
        out_im: &mut [f32; N_BINS],
    ) {
        let mut re = *input;
        let mut im = [0.0f32; N_FFT];
        self.fft_inplace(&mut re, &mut im, false);
        out_re.copy_from_slice(&re[..N_BINS]);
        out_im.copy_from_slice(&im[..N_BINS]);
    }

    /// Inverse 512-point Hermitian-symmetric real FFT (`([257], [257]) -> [512]`).
    pub fn irfft(&self, in_re: &[f32; N_BINS], in_im: &[f32; N_BINS], output: &mut [f32; N_FFT]) {
        let mut re = [0.0f32; N_FFT];
        let mut im = [0.0f32; N_FFT];
        re[..N_BINS].copy_from_slice(in_re);
        im[..N_BINS].copy_from_slice(in_im);
        for k in 1..(N_FFT / 2) {
            re[N_FFT - k] = in_re[k];
            im[N_FFT - k] = -in_im[k];
        }
        self.fft_inplace(&mut re, &mut im, true);
        output.copy_from_slice(&re);
    }
}

/// Applies safe RMS auto-gain to quiet speech (`5e-4 < rms < 0.03`) so low-level microphones
/// (`-48 dBFS`) stay well above log-mel floors. Silence and normal-level speech (`rms >= 0.03`)
/// return `None` (zero allocation, bit-exact passthrough).
#[must_use]
pub fn apply_auto_gain(pcm: &[f32]) -> Option<Vec<f32>> {
    if pcm.is_empty() {
        return None;
    }
    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f32;
    for &s in pcm {
        sum_sq += (s as f64) * (s as f64);
        let a = s.abs();
        if a > peak {
            peak = a;
        }
    }
    let rms = (sum_sq / (pcm.len() as f64)).sqrt() as f32;
    if rms <= 5.0e-4 || rms >= 0.03 || peak <= 1.0e-6 {
        return None;
    }
    let gain = (0.06 / rms).min(0.95 / peak).min(40.0);
    if gain <= 1.05 {
        return None;
    }
    Some(pcm.iter().map(|&s| (s * gain).clamp(-1.0, 1.0)).collect())
}

/// Trims leading and trailing low-energy silence frames with a configurable padding margin.
#[must_use]
pub fn trim_silence(pcm: &[f32], sample_rate: u32, pad_ms: u32) -> &[f32] {
    if pcm.is_empty() || sample_rate == 0 {
        return pcm;
    }
    let frame_len = ((sample_rate as usize) / 50).max(1); // 20 ms
    let mut max_rms = 0.0f32;
    for chunk in pcm.chunks(frame_len) {
        let mut s2 = 0.0f32;
        for &v in chunk {
            s2 += v * v;
        }
        let rms = (s2 / (chunk.len() as f32)).sqrt();
        if rms > max_rms {
            max_rms = rms;
        }
    }
    let thresh = (max_rms * 0.08).max(0.002);
    let mut first_active = None;
    let mut last_active = 0usize;
    for (idx, chunk) in pcm.chunks(frame_len).enumerate() {
        let mut s2 = 0.0f32;
        for &v in chunk {
            s2 += v * v;
        }
        let rms = (s2 / (chunk.len() as f32)).sqrt();
        if rms >= thresh {
            if first_active.is_none() {
                first_active = Some(idx * frame_len);
            }
            last_active = ((idx + 1) * frame_len).min(pcm.len());
        }
    }
    let Some(start) = first_active else {
        return pcm;
    };
    let pad = ((sample_rate as usize) * (pad_ms as usize)) / 1000;
    let s0 = start.saturating_sub(pad);
    let s1 = (last_active + pad).min(pcm.len());
    &pcm[s0..s1]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfft_irfft_roundtrip_and_parseval() {
        let fft = Fft512::new();
        let mut x = [0.0f32; N_FFT];
        for (i, slot) in x.iter_mut().enumerate() {
            let t = i as f32 / N_FFT as f32;
            *slot = (2.0 * PI * 7.0 * t).cos() + 0.5 * (2.0 * PI * 31.0 * t).sin() - 0.25;
        }
        let mut re = [0.0f32; N_BINS];
        let mut im = [0.0f32; N_BINS];
        let mut y = [0.0f32; N_FFT];
        fft.rfft(&x, &mut re, &mut im);
        fft.irfft(&re, &im, &mut y);
        let max_err = x
            .iter()
            .zip(y.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "roundtrip max_err={max_err}");
        assert!((re[7] - 256.0).abs() < 1e-3);
        assert!((im[31] + 128.0).abs() < 1e-3);
    }

    #[test]
    fn auto_gain_and_trim_silence_behave_safely() {
        assert!(apply_auto_gain(&[0.0; 1600]).is_none());
        let quiet: Vec<f32> = (0..1600).map(|i| 0.005 * (i as f32 * 0.1).sin()).collect();
        let boosted = apply_auto_gain(&quiet);
        assert!(boosted.is_some());

        let mut padded = vec![0.0f32; 8000];
        for s in &mut padded[3200..4800] {
            *s = 0.2;
        }
        let trimmed = trim_silence(&padded, 16_000, 40);
        assert!(trimmed.len() < padded.len());
        assert!(trimmed.len() >= 1600);
    }
}
