//! Differentiable training losses for `Chotu-TTS v0.3` Stages 1, 2, and 3.
//!
//! Model-agnostic differentiable spectral, masked regression, and adversarial losses
//! ([`AutogradSpecMelLoss`], [`DiscGenBridgeFn`], [`delta_std_loss`], [`masked_l1`],
//! [`masked_mse`], [`masked_bce_logits`], [`make_unnormalized_mel_fb`]) are reused directly from
//! `tensa-audio-train`. This module defines only the Chotu-specific predictor feature loss.
#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments)]

pub use tensa_audio_train::{
    AutogradSpecMelLoss, DiscGenBridgeFn, Result, delta_std_loss, make_unnormalized_mel_fb,
    masked_bce_logits, masked_l1, masked_mse,
};
use tensa_autograd::Variable;
use tensa_core::DType;
use tensa_tensor::{PrimBackend, Tensor};

use crate::{config::FS, predictor::PredictorOutput};

/// Weights for the Stage 2 / Stage 3 predictor feature loss matching upstream `TrainConfig`,
/// extended with direct vocoder-basis spectral-envelope supervision (`w_env`, `w_denv`) and
/// non-teacher latent norm regularization (`w_latent_non_teacher`).
#[derive(Debug, Clone, Copy)]
pub struct PredictorLossWeights {
    /// Duration log-frame loss weight (`1.0`).
    pub w_dur: f32,
    /// Standardized MCEP L1 weight (`1.5`, matching upstream `TrainConfig`).
    pub w_mcep: f32,
    /// Direct log spectral envelope L1 weight (`mcep @ phi_syn`, `1.5`), mel-frequency weighted
    /// so 0-4 kHz formants dominate over 6-12 kHz noise bins.
    pub w_env: f32,
    /// Temporal-delta log spectral envelope L1 weight (`0.75`), preventing formant over-smoothing.
    pub w_denv: f32,
    /// Dedicated `delta_std_loss` weight on low-order cepstra `c0..c5` (heavily prioritizing
    /// `c0/c1/c2` envelope gain, spectral tilt, and macro formants to eliminate metallic buzz).
    pub w_low_mcep: f32,
    /// Full 48-dim standardized `mcep` temporal-delta + temporal-std sharpening weight (`0.75`).
    pub w_mcep_delta: f32,
    /// Voiced log-F0 delta+std loss weight (`1.0`).
    pub w_lf0: f32,
    /// Energy delta+std loss weight (`0.5`).
    pub w_energy: f32,
    /// BAP L1 weight (`0.75`).
    pub w_bap: f32,
    /// Voicing BCE weight (`0.5`).
    pub w_voi: f32,
    /// Global latent L2 zero-regularizer weight (`0.0` when warm-starting to avoid collapsing
    /// pretrained teacher latent channels).
    pub w_latent: f32,
    /// Teacher latent distillation MSE weight on samples that carry teacher latents (`1.0`).
    pub w_latent_distill: f32,
    /// Bounded latent L2 regularizer applied ONLY to non-teacher samples (`latent_mask == 0`,
    /// default `0.02`), preventing latent norm explosion on new languages without shrinking
    /// distilled teacher latents.
    pub w_latent_non_teacher: f32,
    /// Temporal-delta smoothness regularizer applied ONLY to non-teacher samples
    /// (`latent_mask == 0`, default `0.0`), allowing expressive non-zero vocoder latents on new
    /// languages without frame-to-frame high-frequency grain.
    pub w_latent_delta: f32,
}

impl Default for PredictorLossWeights {
    fn default() -> Self {
        Self {
            w_dur: 1.0,
            w_mcep: 1.5,
            w_env: 1.5,
            w_denv: 0.75,
            w_low_mcep: 2.5,
            w_mcep_delta: 0.75,
            w_lf0: 1.0,
            w_energy: 0.5,
            w_bap: 0.75,
            w_voi: 0.5,
            w_latent: 0.0,
            w_latent_distill: 1.0,
            w_latent_non_teacher: 0.02,
            w_latent_delta: 0.0,
        }
    }
}

/// Scalar loss breakdown from [`predictor_loss`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PredictorLossParts {
    /// Duration loss.
    pub dur: f32,
    /// Standardized MCEP loss.
    pub mcep: f32,
    /// Direct log spectral envelope L1 loss.
    pub env: f32,
    /// Log-F0 loss.
    pub lf0: f32,
    /// Energy loss.
    pub energy: f32,
    /// BAP loss.
    pub bap: f32,
    /// Voicing BCE loss.
    pub voi: f32,
    /// Latent MSE loss.
    pub latent: f32,
}

fn expand_mask<B: PrimBackend>(pred: &Variable<B>, mask: &Variable<B>) -> Result<Variable<B>> {
    if pred.dims().len() == 3 && mask.dims().len() == 2 {
        Ok(mask.unsqueeze(-1)?)
    } else {
        Ok(mask.clone())
    }
}

/// Duration MSE loss on log-frames matching upstream `duration_loss(..., mode="mse")`.
///
/// # Errors
/// Propagates execution errors.
pub fn duration_loss<B: PrimBackend>(
    log_dur: &Variable<B>,
    durs: &Tensor<B>,
    p_mask: &Tensor<B>,
) -> Result<Variable<B>> {
    let tgt = Variable::constant(durs.clamp(1.0, f32::MAX)?.log()?);
    masked_mse(log_dur, &tgt, &Variable::constant(p_mask.clone()))
}

/// Full predictor feature + duration loss matching upstream `_loss_from_outputs`.
///
/// # Errors
/// Propagates execution errors.
pub fn predictor_loss<B: PrimBackend>(
    out: &PredictorOutput<B>,
    durs: &Tensor<B>,
    p_mask: &Tensor<B>,
    f_mask: &Tensor<B>,
    gt_mcep: &Tensor<B>,
    gt_lf0: &Tensor<B>,
    gt_voi: &Tensor<B>,
    gt_bap: &Tensor<B>,
    gt_energy: &Tensor<B>,
    gt_latent: &Tensor<B>,
    latent_mask: &Tensor<B>,
    mcep_std: &Tensor<B>,
    phi_syn: Option<&Tensor<B>>,
    w: PredictorLossWeights,
) -> Result<(Variable<B>, PredictorLossParts)> {
    let fm = Variable::constant(f_mask.clone());
    let l_dur = duration_loss(&out.log_dur, durs, p_mask)?;

    let scale =
        Variable::constant(
            mcep_std
                .clamp(1e-3, f32::MAX)?
                .reshape([1, 1, mcep_std.numel()])?,
        );
    let gt_mcep_v = Variable::constant(gt_mcep.clone());
    let mcep_diff = out.mcep.sub(&gt_mcep_v)?.div(&scale)?;
    let zeros_m = Variable::constant(Tensor::zeros(gt_mcep.device(), gt_mcep.dims(), DType::F32)?);
    let l_mcep = masked_l1(&mcep_diff, &zeros_m, &fm)?;

    let mut mcep_delta_term: Option<Variable<B>> = None;
    if w.w_mcep_delta > 0.0 && out.mcep.dims()[1] > 1 {
        let t_len = out.mcep.dims()[1];
        let p_norm = out.mcep.div(&scale)?;
        let g_norm = gt_mcep_v.div(&scale)?;
        let dm = fm
            .narrow(1, 1, t_len - 1)?
            .mul(&fm.narrow(1, 0, t_len - 1)?)?;
        let dp = p_norm
            .narrow(1, 1, t_len - 1)?
            .sub(&p_norm.narrow(1, 0, t_len - 1)?)?;
        let dg = g_norm
            .narrow(1, 1, t_len - 1)?
            .sub(&g_norm.narrow(1, 0, t_len - 1)?)?;
        let l_md = masked_l1(&dp, &dg, &dm)?;

        let m3 = expand_mask(&p_norm, &fm.clamp(0.0, f32::MAX)?)?;
        let m_sum = m3.sum_dim(1, true)?.clamp(1.0, f32::MAX)?;
        let mean_p = p_norm.mul(&m3)?.sum_dim(1, true)?.div(&m_sum)?;
        let mean_g = g_norm.mul(&m3)?.sum_dim(1, true)?.div(&m_sum)?;
        let var_p = p_norm
            .sub(&mean_p)?
            .square()?
            .mul(&m3)?
            .sum_dim(1, false)?
            .div(&m_sum.squeeze(Some(1))?)?;
        let var_g = g_norm
            .sub(&mean_g)?
            .square()?
            .mul(&m3)?
            .sum_dim(1, false)?
            .div(&m_sum.squeeze(Some(1))?)?;
        let l_ms = var_p
            .add_scalar(1e-6)?
            .sqrt()?
            .sub(&var_g.add_scalar(1e-6)?.sqrt()?)?
            .abs()?
            .mean_all()?;
        mcep_delta_term = Some(
            l_md.mul_scalar(0.6)?
                .add(&l_ms.mul_scalar(0.4)?)?
                .mul_scalar(w.w_mcep_delta)?,
        );
    }

    let mut l_env_val = 0.0_f32;
    let mut env_term: Option<Variable<B>> = None;
    if let Some(phi) = phi_syn
        && (w.w_env > 0.0 || w.w_denv > 0.0)
    {
        let phi_v = Variable::constant(phi.clone());
        let env_p = out.mcep.matmul(&phi_v)?;
        let env_g = gt_mcep_v.matmul(&phi_v)?;
        let n_bins = env_p.dims()[2];
        let mut fw = vec![0.0_f32; n_bins];
        for (k, slot) in fw.iter_mut().enumerate() {
            let f_hz = (FS as f32 * 0.5) * (k as f32) / ((n_bins - 1).max(1) as f32);
            *slot = 1.0 / (700.0 + f_hz);
        }
        let fw_mean = fw.iter().sum::<f32>() / (n_bins.max(1) as f32);
        for slot in &mut fw {
            *slot /= fw_mean.max(1e-12);
        }
        let fw_v = Variable::constant(Tensor::from_slice_f32(env_p.device(), &fw, [1, 1, n_bins])?);
        let env_pw = env_p.mul(&fw_v)?;
        let env_gw = env_g.mul(&fw_v)?;
        let l_env = masked_l1(&env_pw, &env_gw, &fm)?;
        l_env_val = l_env.data().to_vec_f32()?.first().copied().unwrap_or(0.0);
        let mut acc = l_env.mul_scalar(w.w_env)?;
        let t_len = env_p.dims()[1];
        if w.w_denv > 0.0 && t_len > 1 {
            let dm = fm
                .narrow(1, 1, t_len - 1)?
                .mul(&fm.narrow(1, 0, t_len - 1)?)?;
            let dp = env_pw
                .narrow(1, 1, t_len - 1)?
                .sub(&env_pw.narrow(1, 0, t_len - 1)?)?;
            let dg = env_gw
                .narrow(1, 1, t_len - 1)?
                .sub(&env_gw.narrow(1, 0, t_len - 1)?)?;
            let l_denv = masked_l1(&dp, &dg, &dm)?;
            acc = acc.add(&l_denv.mul_scalar(w.w_denv)?)?;
        }
        env_term = Some(acc);
    }

    let mut low_mcep_term: Option<Variable<B>> = None;
    if w.w_low_mcep > 0.0 && out.mcep.dims()[2] >= 6 {
        const COEFF_W: [f32; 6] = [3.0, 2.5, 2.0, 1.0, 1.0, 1.0];
        let w_sum: f32 = COEFF_W.iter().sum();
        let mut acc: Option<Variable<B>> = None;
        for (c, &cw) in COEFF_W.iter().enumerate() {
            let pc = out.mcep.narrow(2, c, 1)?.squeeze(Some(2))?;
            let gc = gt_mcep_v.narrow(2, c, 1)?.squeeze(Some(2))?;
            let lc = delta_std_loss(&pc, &gc, &fm)?.mul_scalar(cw / w_sum)?;
            acc = Some(match acc {
                Some(prev) => prev.add(&lc)?,
                None => lc,
            });
        }
        if let Some(a) = acc {
            low_mcep_term = Some(a.mul_scalar(w.w_low_mcep)?);
        }
    }

    let voi_mask_host: Vec<f32> = f_mask
        .to_vec_f32()?
        .iter()
        .zip(gt_voi.to_vec_f32()?.iter())
        .map(|(&m, &v)| if m > 0.5 && v > 0.35 { 1.0 } else { 0.0 })
        .collect();
    let vm = Variable::constant(Tensor::from_slice_f32(
        f_mask.device(),
        &voi_mask_host,
        f_mask.dims(),
    )?);
    let l_lf0 = delta_std_loss(&out.lf0, &Variable::constant(gt_lf0.clone()), &vm)?;
    let l_energy = delta_std_loss(&out.energy, &Variable::constant(gt_energy.clone()), &fm)?;
    let l_bap = masked_l1(&out.bap, &Variable::constant(gt_bap.clone()), &fm)?;
    let l_voi = masked_bce_logits(&out.voi_logits, &Variable::constant(gt_voi.clone()), &fm)?;
    let zeros_lat = Variable::constant(Tensor::zeros(
        out.latent.device(),
        out.latent.dims(),
        DType::F32,
    )?);
    let l_latent_reg = masked_mse(&out.latent, &zeros_lat, &fm)?;
    let lm = Variable::constant(latent_mask.clone());
    let l_latent_distill = masked_mse(&out.latent, &Variable::constant(gt_latent.clone()), &lm)?;

    let mut total = l_dur
        .mul_scalar(w.w_dur)?
        .add(&l_mcep.mul_scalar(w.w_mcep)?)?
        .add(&l_lf0.mul_scalar(w.w_lf0)?)?
        .add(&l_energy.mul_scalar(w.w_energy)?)?
        .add(&l_bap.mul_scalar(w.w_bap)?)?
        .add(&l_voi.mul_scalar(w.w_voi)?)?;
    if let Some(et) = env_term {
        total = total.add(&et)?;
    }
    if let Some(lm_t) = low_mcep_term {
        total = total.add(&lm_t)?;
    }
    if let Some(md_t) = mcep_delta_term {
        total = total.add(&md_t)?;
    }
    if w.w_latent > 0.0 {
        total = total.add(&l_latent_reg.mul_scalar(w.w_latent)?)?;
    }
    if w.w_latent_distill > 0.0 {
        total = total.add(&l_latent_distill.mul_scalar(w.w_latent_distill)?)?;
    }
    if w.w_latent_non_teacher > 0.0 || w.w_latent_delta > 0.0 {
        let non_t_host: Vec<f32> = f_mask
            .to_vec_f32()?
            .iter()
            .zip(latent_mask.to_vec_f32()?.iter())
            .map(|(&m, &l)| if m > 0.5 && l < 0.5 { 1.0 } else { 0.0 })
            .collect();
        let ntm = Variable::constant(Tensor::from_slice_f32(
            f_mask.device(),
            &non_t_host,
            f_mask.dims(),
        )?);
        if w.w_latent_non_teacher > 0.0 {
            let l_lat_nt = masked_mse(&out.latent, &zeros_lat, &ntm)?;
            total = total.add(&l_lat_nt.mul_scalar(w.w_latent_non_teacher)?)?;
        }
        if w.w_latent_delta > 0.0 && out.latent.dims()[1] > 1 {
            let t_len = out.latent.dims()[1];
            let dm = ntm
                .narrow(1, 1, t_len - 1)?
                .mul(&ntm.narrow(1, 0, t_len - 1)?)?;
            let dlat =
                out.latent
                    .narrow(1, 1, t_len - 1)?
                    .sub(&out.latent.narrow(1, 0, t_len - 1)?)?;
            let zeros_dl =
                Variable::constant(Tensor::zeros(out.latent.device(), dlat.dims(), DType::F32)?);
            let l_lat_dt = masked_l1(&dlat, &zeros_dl, &dm)?;
            total = total.add(&l_lat_dt.mul_scalar(w.w_latent_delta)?)?;
        }
    }

    let s = |v: &Variable<B>| -> Result<f32> {
        Ok(v.data().to_vec_f32()?.first().copied().unwrap_or(0.0))
    };
    let parts = PredictorLossParts {
        dur: s(&l_dur)?,
        mcep: s(&l_mcep)?,
        env: l_env_val,
        lf0: s(&l_lf0)?,
        energy: s(&l_energy)?,
        bap: s(&l_bap)?,
        voi: s(&l_voi)?,
        latent: s(&l_latent_distill)?,
    };
    Ok((total, parts))
}
