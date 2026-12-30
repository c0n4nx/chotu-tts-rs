//! Unified zero-copy binary reader (and serializer) for `TZF7` (stock TinyASR Zapformer v10)
//! and `TZF8` (extended format with `kind = 2` 4D-VQ / 4D-RVQ, dynamic `encoder_embed` channels,
//! quantized `proj.weight`, and `tied_output_embed = 1`).

use std::collections::BTreeMap;

use crate::math::{Linear, Weight, f16_to_f32, f32_to_f16};

/// Format version parsed from the 4-byte magic header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TzfVersion {
    /// Stock TinyASR Zipformer v9a format (`b"TZF3"`).
    Tzf3,
    /// Stock TinyASR Zipformer v9a + per-language decoder bias (`b"TZF4"`).
    Tzf4,
    /// Stock TinyASR Zipformer v9a + Chinese/Indic writing rules (`b"TZF6"`).
    Tzf6,
    /// Stock TinyASR Zapformer v10 / VAD format (`b"TZF7"`).
    Tzf7,
    /// Extended Sona-ASR format (`b"TZF8"`): supports `kind = 2` 4D-VQ/4D-RVQ, dynamic
    /// `encoder_embed` channels, quantized `proj.weight`, and `tied_output_embed = 1`
    /// for both Zapformer v10 and Zipformer v9a architectures.
    Tzf8,
}

/// Zero-copy view of a single tensor payload inside a `TZF7`/`TZF8` byte slice.
#[derive(Debug, Clone, Copy)]
pub enum TensorView<'a> {
    /// `kind = 0`: little-endian raw FP32 bytes.
    F32 {
        /// Raw `<f4` slice (`numel * 4` bytes).
        bytes: &'a [u8],
    },
    /// `kind = 1`: INT8 or INT4 group-quantized tensor.
    Int {
        /// Bit width (`4` or `8`).
        bits: u8,
        /// Quantization group size.
        group: usize,
        /// Padded row width (multiple of `group`).
        row_pad: usize,
        /// Scale type (`0` = f32, `1` = f16).
        scale_type: u8,
        /// Packed quantized payload.
        q_bytes: &'a [u8],
        /// Per-group scales payload.
        scale_bytes: &'a [u8],
    },
    /// `kind = 2`: 4D-VQ (`k2 == 0`) or 4D-RVQ (`k2 > 0`) tensor (`TZF8`).
    Vq4 {
        /// Primary codebook size (`1..=256`).
        k1: usize,
        /// Residual codebook size (`0` or `1..=16`).
        k2: usize,
        /// Scale group size (`0` = per-row, else multiple of 4).
        group: usize,
        /// Padded row width (multiple of 4 and `group`).
        row_pad: usize,
        /// Scale type (`1` = f16, `0` = f32).
        scale_type: u8,
        /// Primary codebook `C1` (`k1 * 4` f16 values).
        c1_bytes: &'a [u8],
        /// Residual codebook `C2` (`k2 * 4` f16 values, empty if `k2 == 0`).
        c2_bytes: &'a [u8],
        /// Primary 1-byte indices (`rows * (row_pad / 4)` bytes).
        idx1_bytes: &'a [u8],
        /// Packed 4-bit residual indices (`(rows * (row_pad / 4)).div_ceil(2)` bytes, empty if `k2 == 0`).
        idx2_bytes: &'a [u8],
        /// Per-row or per-group scales (`rows * n_groups`).
        scale_bytes: &'a [u8],
    },
}

/// Zero-copy parsed `TZF7`/`TZF8` archive referencing the caller's `&[u8]` buffer.
#[derive(Debug)]
pub struct TzfArchive<'a> {
    /// Archive format version.
    pub version: TzfVersion,
    /// Integer configuration settings (`key -> i32`).
    pub cfg: BTreeMap<String, i32>,
    /// Text configuration settings (`key -> String`).
    pub text: BTreeMap<String, String>,
    /// Tensor directory mapping name -> `(shape, zero-copy view)`.
    tensors: BTreeMap<String, (Vec<usize>, TensorView<'a>)>,
    /// Vocabulary pieces (`0..n_pieces`).
    pub pieces: Vec<String>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_slice(&mut self, len: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| "tzf: offset overflow".to_string())?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| "tzf: unexpected end of buffer".to_string())?;
        self.pos = end;
        Ok(slice)
    }

    fn align4(&mut self) -> Result<(), String> {
        let pad = (4 - (self.pos & 3)) & 3;
        if pad != 0 {
            let _ = self.read_slice(pad)?;
        }
        Ok(())
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.read_slice(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        let b = self.read_slice(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.read_slice(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> Result<i32, String> {
        let b = self.read_slice(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn string(&mut self) -> Result<String, String> {
        let len = usize::from(self.u16()?);
        let b = self.read_slice(len)?;
        std::str::from_utf8(b)
            .map(ToOwned::to_owned)
            .map_err(|_| "tzf: invalid utf-8 string".to_string())
    }
}

fn decode_scales(bytes: &[u8], scale_type: u8) -> Result<Vec<f32>, String> {
    match scale_type {
        0 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        1 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
            .collect()),
        _ => Err(format!("tzf: unsupported scale_type {scale_type}")),
    }
}

fn decode_codebook_f16(bytes: &[u8], k: usize) -> Vec<[f32; 4]> {
    let mut cb = Vec::with_capacity(k);
    for entry in bytes.as_chunks::<8>().0 {
        cb.push([
            f16_to_f32(u16::from_le_bytes([entry[0], entry[1]])),
            f16_to_f32(u16::from_le_bytes([entry[2], entry[3]])),
            f16_to_f32(u16::from_le_bytes([entry[4], entry[5]])),
            f16_to_f32(u16::from_le_bytes([entry[6], entry[7]])),
        ]);
    }
    cb
}

impl<'a> TzfArchive<'a> {
    /// Parses a `TZF7` or `TZF8` binary weight archive zero-copy from `bytes`.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, String> {
        let mut r = Cursor::new(bytes);
        let magic = r.read_slice(4)?;
        let version = match magic {
            b"TZF3" => TzfVersion::Tzf3,
            b"TZF4" => TzfVersion::Tzf4,
            b"TZF6" => TzfVersion::Tzf6,
            b"TZF7" => TzfVersion::Tzf7,
            b"TZF8" => TzfVersion::Tzf8,
            _ => {
                return Err("tzf: invalid magic (expected TZF3, TZF4, TZF6, TZF7, or TZF8)".into());
            }
        };

        let n_cfg = r.u32()? as usize;
        let mut cfg = BTreeMap::new();
        for _ in 0..n_cfg {
            let k = r.string()?;
            let v = r.i32()?;
            cfg.insert(k, v);
        }

        let n_text = r.u32()? as usize;
        let mut text = BTreeMap::new();
        for _ in 0..n_text {
            let k = r.string()?;
            let v = r.string()?;
            text.insert(k, v);
        }

        let n_tensors = r.u32()? as usize;
        let mut tensors = BTreeMap::new();
        for _ in 0..n_tensors {
            let name = r.string()?;
            let kind = r.u8()?;
            let ndim = usize::from(r.u8()?);
            let mut shape = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                shape.push(r.u32()? as usize);
            }
            let numel = shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| format!("tzf: tensor '{name}' shape overflow"))?;

            let view = match kind {
                0 => {
                    r.align4()?;
                    let byte_len = numel
                        .checked_mul(4)
                        .ok_or_else(|| format!("tzf: tensor '{name}' byte length overflow"))?;
                    let raw = r.read_slice(byte_len)?;
                    TensorView::F32 { bytes: raw }
                }
                1 => {
                    let bits = r.u8()?;
                    let group = r.u32()? as usize;
                    let scale_type = r.u8()?;
                    if shape.is_empty() || numel == 0 || group == 0 {
                        return Err(format!("tzf: invalid int header for tensor '{name}'"));
                    }
                    if bits != 4 && bits != 8 {
                        return Err(format!("tzf: unsupported bits={bits} for tensor '{name}'"));
                    }
                    if scale_type != 0 && scale_type != 1 {
                        return Err(format!(
                            "tzf: unsupported scale_type={scale_type} for tensor '{name}'"
                        ));
                    }
                    let rows = shape[0];
                    let cols = numel / rows;
                    let row_pad = cols
                        .div_ceil(group)
                        .checked_mul(group)
                        .ok_or_else(|| format!("tzf: row_pad overflow for '{name}'"))?;
                    let total = rows
                        .checked_mul(row_pad)
                        .ok_or_else(|| format!("tzf: total overflow for '{name}'"))?;
                    let q_len = if bits == 8 { total } else { total.div_ceil(2) };
                    r.align4()?;
                    let q_bytes = r.read_slice(q_len)?;
                    r.align4()?;
                    let n_scales = total / group;
                    let s_elem = if scale_type == 1 { 2 } else { 4 };
                    let s_len = n_scales
                        .checked_mul(s_elem)
                        .ok_or_else(|| format!("tzf: scale length overflow for '{name}'"))?;
                    let scale_bytes = r.read_slice(s_len)?;
                    TensorView::Int {
                        bits,
                        group,
                        row_pad,
                        scale_type,
                        q_bytes,
                        scale_bytes,
                    }
                }
                2 => {
                    if version != TzfVersion::Tzf8 {
                        return Err(format!(
                            "tzf: kind=2 (4D-VQ/RVQ) tensor '{name}' requires TZF8"
                        ));
                    }
                    let k1 = usize::from(r.u16()?);
                    let k2 = usize::from(r.u16()?);
                    let group = r.u32()? as usize;
                    let scale_type = r.u8()?;
                    if shape.is_empty() || numel == 0 {
                        return Err(format!("tzf: empty shape for VQ tensor '{name}'"));
                    }
                    if k1 == 0 || k1 > 256 {
                        return Err(format!(
                            "tzf: invalid k1={k1} for VQ tensor '{name}' (expected 1..=256)"
                        ));
                    }
                    if k2 > 16 {
                        return Err(format!(
                            "tzf: invalid k2={k2} for VQ tensor '{name}' (expected 0..=16)"
                        ));
                    }
                    if group != 0 && !group.is_multiple_of(4) {
                        return Err(format!(
                            "tzf: VQ group={group} must be 0 or a multiple of 4 for '{name}'"
                        ));
                    }
                    if scale_type != 0 && scale_type != 1 {
                        return Err(format!(
                            "tzf: unsupported scale_type={scale_type} for VQ tensor '{name}'"
                        ));
                    }
                    let rows = shape[0];
                    let cols = numel / rows;
                    let align_unit = if group == 0 { 4 } else { group };
                    let row_pad = cols
                        .div_ceil(align_unit)
                        .checked_mul(align_unit)
                        .ok_or_else(|| format!("tzf: VQ row_pad overflow for '{name}'"))?;
                    let blocks_per_row = row_pad / 4;
                    let n_blocks = rows
                        .checked_mul(blocks_per_row)
                        .ok_or_else(|| format!("tzf: VQ n_blocks overflow for '{name}'"))?;
                    let n_groups = row_pad.checked_div(group).unwrap_or(1);
                    let n_scales = rows
                        .checked_mul(n_groups)
                        .ok_or_else(|| format!("tzf: VQ n_scales overflow for '{name}'"))?;

                    r.align4()?;
                    let c1_bytes = r.read_slice(k1 * 4 * 2)?;
                    r.align4()?;
                    let c2_bytes = if k2 > 0 {
                        let b = r.read_slice(k2 * 4 * 2)?;
                        r.align4()?;
                        b
                    } else {
                        &[]
                    };
                    let idx1_bytes = r.read_slice(n_blocks)?;
                    r.align4()?;
                    let idx2_bytes = if k2 > 0 {
                        let b = r.read_slice(n_blocks.div_ceil(2))?;
                        r.align4()?;
                        b
                    } else {
                        &[]
                    };
                    let s_elem = if scale_type == 1 { 2 } else { 4 };
                    let scale_bytes = r.read_slice(n_scales * s_elem)?;

                    TensorView::Vq4 {
                        k1,
                        k2,
                        group,
                        row_pad,
                        scale_type,
                        c1_bytes,
                        c2_bytes,
                        idx1_bytes,
                        idx2_bytes,
                        scale_bytes,
                    }
                }
                _ => {
                    return Err(format!("tzf: unsupported tensor kind={kind} for '{name}'"));
                }
            };

            tensors.insert(name, (shape, view));
        }

        let n_pieces = r.u32()? as usize;
        let mut pieces = Vec::with_capacity(n_pieces);
        for _ in 0..n_pieces {
            pieces.push(r.string()?);
        }

        Ok(Self {
            version,
            cfg,
            text,
            tensors,
            pieces,
        })
    }

    /// Reads a required integer config value in `lo..=hi`.
    pub fn cfg_usize(&self, key: &str, lo: usize, hi: usize) -> Result<usize, String> {
        let &v = self
            .cfg
            .get(key)
            .ok_or_else(|| format!("tzf: missing cfg key '{key}'"))?;
        let u = usize::try_from(v)
            .ok()
            .filter(|x| (lo..=hi).contains(x))
            .ok_or_else(|| format!("tzf: cfg '{key}'={v} out of range {lo}..={hi}"))?;
        Ok(u)
    }

    /// Reads an optional integer config value in `lo..=hi`, falling back to `default`.
    pub fn cfg_usize_or(
        &self,
        key: &str,
        default: usize,
        lo: usize,
        hi: usize,
    ) -> Result<usize, String> {
        if self.cfg.contains_key(key) {
            self.cfg_usize(key, lo, hi)
        } else {
            Ok(default)
        }
    }

    /// Returns whether a tensor exists in the archive.
    #[must_use]
    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Returns the shape of a tensor without consuming it.
    #[must_use]
    pub fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors.get(name).map(|(s, _)| s.as_slice())
    }

    /// Returns the number of tensors currently present in the archive.
    #[must_use]
    pub fn num_tensors(&self) -> usize {
        self.tensors.len()
    }

    /// Consumes a tensor and materializes it as a native `Weight` (`F32`, `Int8`, `Int4`, or `Vq4`).
    pub fn take_weight(
        &mut self,
        name: &str,
        expected_rows: Option<usize>,
        expected_cols: Option<usize>,
    ) -> Result<Weight, String> {
        let (shape, view) = self
            .tensors
            .remove(name)
            .ok_or_else(|| format!("tzf: missing tensor '{name}'"))?;
        if shape.is_empty() {
            return Err(format!("tzf: tensor '{name}' has rank 0"));
        }
        let rows = shape[0];
        let cols: usize = shape[1..].iter().product();
        if rows == 0 || cols == 0 {
            return Err(format!("tzf: tensor '{name}' has zero dimension"));
        }
        if let Some(er) = expected_rows
            && rows != er
        {
            return Err(format!(
                "tzf: tensor '{name}' expected {er} rows, got {rows}"
            ));
        }
        if let Some(ec) = expected_cols
            && cols != ec
        {
            return Err(format!(
                "tzf: tensor '{name}' expected {ec} cols, got {cols}"
            ));
        }

        match view {
            TensorView::F32 { bytes } => {
                let data: Vec<f32> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                Ok(Weight::F32 { data, rows, cols })
            }
            TensorView::Int {
                bits,
                group,
                row_pad,
                scale_type,
                q_bytes,
                scale_bytes,
            } => {
                let scales = decode_scales(scale_bytes, scale_type)?;
                if bits == 8 {
                    let q: Vec<i8> = q_bytes.iter().map(|&b| b as i8).collect();
                    Ok(Weight::Int8 {
                        q,
                        scales,
                        rows,
                        cols,
                        row_pad,
                        group,
                    })
                } else {
                    Ok(Weight::Int4 {
                        packed: q_bytes.to_vec(),
                        scales,
                        rows,
                        cols,
                        row_pad,
                        group,
                    })
                }
            }
            TensorView::Vq4 {
                k1,
                k2,
                group,
                row_pad,
                scale_type,
                c1_bytes,
                c2_bytes,
                idx1_bytes,
                idx2_bytes,
                scale_bytes,
            } => {
                let c1 = decode_codebook_f16(c1_bytes, k1);
                let c2 = if k2 > 0 {
                    decode_codebook_f16(c2_bytes, k2)
                } else {
                    Vec::new()
                };
                if idx1_bytes.iter().any(|&i| usize::from(i) >= k1) {
                    return Err(format!(
                        "tzf: VQ tensor '{name}' has idx1 entry >= k1 ({k1})"
                    ));
                }
                if k2 > 0 {
                    let n_blocks = rows * (row_pad / 4);
                    for blk in 0..n_blocks {
                        let byte = idx2_bytes[blk >> 1];
                        let nib = if (blk & 1) == 0 {
                            usize::from(byte & 0x0f)
                        } else {
                            usize::from(byte >> 4)
                        };
                        if nib >= k2 {
                            return Err(format!(
                                "tzf: VQ tensor '{name}' has idx2 nibble {nib} >= k2 ({k2})"
                            ));
                        }
                    }
                }
                let scales = decode_scales(scale_bytes, scale_type)?;
                Ok(Weight::Vq4 {
                    c1,
                    c2,
                    idx1: idx1_bytes.to_vec(),
                    idx2: idx2_bytes.to_vec(),
                    scales,
                    rows,
                    cols,
                    row_pad,
                    group,
                })
            }
        }
    }

    /// Consumes a tensor and unpacks all elements to dense `Vec<f32>` (preserving exact shape).
    pub fn take_f32(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let (shape, view) = self
            .tensors
            .remove(name)
            .ok_or_else(|| format!("tzf: missing tensor '{name}'"))?;
        match view {
            TensorView::F32 { bytes } => {
                let data: Vec<f32> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                Ok((shape, data))
            }
            other => {
                // Re-insert temporarily and decode row by row via Weight
                let rows = *shape
                    .first()
                    .ok_or_else(|| format!("tzf: rank-0 quantized tensor '{name}'"))?;
                let cols: usize = shape[1..].iter().product();
                self.tensors
                    .insert(name.to_string(), (shape.clone(), other));
                let w = self.take_weight(name, Some(rows), Some(cols))?;
                let mut out = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    w.decode_row_into(r, &mut out[r * cols..(r + 1) * cols]);
                }
                Ok((shape, out))
            }
        }
    }

    /// Consumes a tensor and verifies it has exactly `expected_len` elements.
    pub fn take_f32_vec(&mut self, name: &str, expected_len: usize) -> Result<Vec<f32>, String> {
        let (_, v) = self.take_f32(name)?;
        if v.len() != expected_len {
            return Err(format!(
                "tzf: tensor '{name}' expected {expected_len} elements, got {}",
                v.len()
            ));
        }
        Ok(v)
    }

    /// Consumes a 1-element scalar tensor and verifies it is finite.
    pub fn take_scalar(&mut self, name: &str) -> Result<f32, String> {
        let v = self.take_f32_vec(name, 1)?[0];
        if !v.is_finite() {
            return Err(format!("tzf: scalar '{name}' is not finite"));
        }
        Ok(v)
    }

    /// Consumes `{prefix}.weight` and optional `{prefix}.bias` into a `Linear` layer.
    pub fn take_linear(
        &mut self,
        prefix: &str,
        has_bias: bool,
        expected_rows: Option<usize>,
        expected_cols: Option<usize>,
    ) -> Result<Linear, String> {
        let w = self.take_weight(&format!("{prefix}.weight"), expected_rows, expected_cols)?;
        let b = if has_bias {
            Some(self.take_f32_vec(&format!("{prefix}.bias"), w.rows())?)
        } else {
            None
        };
        Ok(Linear { w, b })
    }
}

// --------------------------------------------------------------------------- TZF7/TZF8 Serializer

/// Builder/serializer for `TZF7` and `TZF8` binary archives (used for tests and tooling).
#[derive(Debug, Clone)]
pub struct TzfWriter {
    version: TzfVersion,
    cfg: Vec<(String, i32)>,
    text: Vec<(String, String)>,
    tensors: Vec<(String, Vec<u32>, EncodedTensor)>,
    pieces: Vec<String>,
}

#[derive(Debug, Clone)]
enum EncodedTensor {
    F32(Vec<f32>),
    Int {
        bits: u8,
        group: u32,
        scale_type: u8,
        q_bytes: Vec<u8>,
        scale_bytes: Vec<u8>,
    },
    Vq4 {
        k1: u16,
        k2: u16,
        group: u32,
        scale_type: u8,
        c1_f16: Vec<u16>,
        c2_f16: Vec<u16>,
        idx1: Vec<u8>,
        idx2: Vec<u8>,
        scale_bytes: Vec<u8>,
    },
}

impl TzfWriter {
    /// Creates a new `TzfWriter` targeting `TZF7` or `TZF8`.
    #[must_use]
    pub fn new(version: TzfVersion) -> Self {
        Self {
            version,
            cfg: Vec::new(),
            text: Vec::new(),
            tensors: Vec::new(),
            pieces: Vec::new(),
        }
    }

    /// Adds an integer config entry.
    pub fn add_cfg(&mut self, key: impl Into<String>, val: i32) {
        self.cfg.push((key.into(), val));
    }

    /// Adds a text config entry.
    pub fn add_text(&mut self, key: impl Into<String>, val: impl Into<String>) {
        self.text.push((key.into(), val.into()));
    }

    /// Sets vocabulary pieces.
    pub fn set_pieces(&mut self, pieces: Vec<String>) {
        self.pieces = pieces;
    }

    /// Adds an FP32 (`kind = 0`) tensor.
    pub fn add_f32(&mut self, name: impl Into<String>, shape: &[usize], data: &[f32]) {
        self.tensors.push((
            name.into(),
            shape.iter().map(|&d| d as u32).collect(),
            EncodedTensor::F32(data.to_vec()),
        ));
    }

    /// Adds an INT8 (`kind = 1, bits = 8`) group-quantized tensor with f16 scales.
    pub fn add_int8(
        &mut self,
        name: impl Into<String>,
        shape: &[usize],
        group: usize,
        data: &[f32],
    ) {
        let rows = shape[0];
        let cols: usize = shape[1..].iter().product();
        let row_pad = cols.div_ceil(group) * group;
        let n_groups = row_pad / group;
        let mut q_bytes = vec![0u8; rows * row_pad];
        let mut scale_bytes = Vec::with_capacity(rows * n_groups * 2);
        for r in 0..rows {
            for g in 0..n_groups {
                let c0 = g * group;
                let c1 = (c0 + group).min(cols);
                let mut amax = 0.0f32;
                for c in c0..c1 {
                    amax = amax.max(data[r * cols + c].abs());
                }
                let scale = if amax == 0.0 { 1.0 } else { amax / 127.0 };
                let s_h = f32_to_f16(scale);
                let s_dec = f16_to_f32(s_h).max(1e-8);
                scale_bytes.extend_from_slice(&s_h.to_le_bytes());
                for c in c0..c1 {
                    let q = (data[r * cols + c] / s_dec)
                        .round_ties_even()
                        .clamp(-127.0, 127.0) as i8;
                    q_bytes[r * row_pad + c] = q as u8;
                }
            }
        }
        self.tensors.push((
            name.into(),
            shape.iter().map(|&d| d as u32).collect(),
            EncodedTensor::Int {
                bits: 8,
                group: group as u32,
                scale_type: 1,
                q_bytes,
                scale_bytes,
            },
        ));
    }

    /// Adds an INT4 (`kind = 1, bits = 4`) group-quantized tensor with f16 scales.
    pub fn add_int4(
        &mut self,
        name: impl Into<String>,
        shape: &[usize],
        group: usize,
        data: &[f32],
    ) {
        let rows = shape[0];
        let cols: usize = shape[1..].iter().product();
        let row_pad = cols.div_ceil(group) * group;
        let n_groups = row_pad / group;
        let mut q_bytes = vec![0u8; (rows * row_pad).div_ceil(2)];
        let mut scale_bytes = Vec::with_capacity(rows * n_groups * 2);
        for r in 0..rows {
            for g in 0..n_groups {
                let c0 = g * group;
                let c1 = (c0 + group).min(cols);
                let mut amax = 0.0f32;
                for c in c0..c1 {
                    amax = amax.max(data[r * cols + c].abs());
                }
                let scale = if amax == 0.0 { 1.0 } else { amax / 7.0 };
                let s_h = f32_to_f16(scale);
                let s_dec = f16_to_f32(s_h).max(1e-8);
                scale_bytes.extend_from_slice(&s_h.to_le_bytes());
                for c in c0..c1 {
                    let q = (data[r * cols + c] / s_dec)
                        .round_ties_even()
                        .clamp(-8.0, 7.0) as i32;
                    let nib = (q + 8) as u8;
                    let idx = r * row_pad + c;
                    if (idx & 1) == 0 {
                        q_bytes[idx >> 1] |= nib & 0x0f;
                    } else {
                        q_bytes[idx >> 1] |= (nib & 0x0f) << 4;
                    }
                }
                for c in c1..(c0 + group) {
                    // padding code = 0 -> nibble = 8
                    let idx = r * row_pad + c;
                    if (idx & 1) == 0 {
                        q_bytes[idx >> 1] |= 8;
                    } else {
                        q_bytes[idx >> 1] |= 8 << 4;
                    }
                }
            }
        }
        self.tensors.push((
            name.into(),
            shape.iter().map(|&d| d as u32).collect(),
            EncodedTensor::Int {
                bits: 4,
                group: group as u32,
                scale_type: 1,
                q_bytes,
                scale_bytes,
            },
        ));
    }

    /// Adds a 4D-VQ (`c2` empty) or 4D-RVQ (`c2` non-empty) tensor (`kind = 2`, `TZF8`).
    #[allow(clippy::too_many_arguments)]
    pub fn add_vq4(
        &mut self,
        name: impl Into<String>,
        shape: &[usize],
        group: usize,
        c1: &[[f32; 4]],
        c2: &[[f32; 4]],
        idx1: &[u8],
        idx2: &[u8],
        scales: &[f32],
    ) {
        let mut c1_f16 = Vec::with_capacity(c1.len() * 4);
        for v in c1 {
            for &x in v {
                c1_f16.push(f32_to_f16(x));
            }
        }
        let mut c2_f16 = Vec::with_capacity(c2.len() * 4);
        for v in c2 {
            for &x in v {
                c2_f16.push(f32_to_f16(x));
            }
        }
        let mut scale_bytes = Vec::with_capacity(scales.len() * 2);
        for &s in scales {
            scale_bytes.extend_from_slice(&f32_to_f16(s).to_le_bytes());
        }
        self.tensors.push((
            name.into(),
            shape.iter().map(|&d| d as u32).collect(),
            EncodedTensor::Vq4 {
                k1: c1.len() as u16,
                k2: c2.len() as u16,
                group: group as u32,
                scale_type: 1,
                c1_f16,
                c2_f16,
                idx1: idx1.to_vec(),
                idx2: idx2.to_vec(),
                scale_bytes,
            },
        ));
    }

    /// Serializes the archive into a `Vec<u8>`.
    #[must_use]
    pub fn finish(self) -> Vec<u8> {
        let mut out = Vec::new();
        let magic = match self.version {
            TzfVersion::Tzf3 => b"TZF3",
            TzfVersion::Tzf4 => b"TZF4",
            TzfVersion::Tzf6 => b"TZF6",
            TzfVersion::Tzf7 => b"TZF7",
            TzfVersion::Tzf8 => b"TZF8",
        };
        out.extend_from_slice(magic);

        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u16).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let align4 = |buf: &mut Vec<u8>| {
            let pad = (4 - (buf.len() & 3)) & 3;
            buf.resize(buf.len() + pad, 0);
        };

        out.extend_from_slice(&(self.cfg.len() as u32).to_le_bytes());
        for (k, v) in &self.cfg {
            push_str(&mut out, k);
            out.extend_from_slice(&v.to_le_bytes());
        }

        out.extend_from_slice(&(self.text.len() as u32).to_le_bytes());
        for (k, v) in &self.text {
            push_str(&mut out, k);
            push_str(&mut out, v);
        }

        out.extend_from_slice(&(self.tensors.len() as u32).to_le_bytes());
        for (name, shape, payload) in &self.tensors {
            push_str(&mut out, name);
            match payload {
                EncodedTensor::F32(data) => {
                    out.push(0);
                    out.push(shape.len() as u8);
                    for &d in shape {
                        out.extend_from_slice(&d.to_le_bytes());
                    }
                    align4(&mut out);
                    for &v in data {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                EncodedTensor::Int {
                    bits,
                    group,
                    scale_type,
                    q_bytes,
                    scale_bytes,
                } => {
                    out.push(1);
                    out.push(shape.len() as u8);
                    for &d in shape {
                        out.extend_from_slice(&d.to_le_bytes());
                    }
                    out.push(*bits);
                    out.extend_from_slice(&group.to_le_bytes());
                    out.push(*scale_type);
                    align4(&mut out);
                    out.extend_from_slice(q_bytes);
                    align4(&mut out);
                    out.extend_from_slice(scale_bytes);
                }
                EncodedTensor::Vq4 {
                    k1,
                    k2,
                    group,
                    scale_type,
                    c1_f16,
                    c2_f16,
                    idx1,
                    idx2,
                    scale_bytes,
                } => {
                    out.push(2);
                    out.push(shape.len() as u8);
                    for &d in shape {
                        out.extend_from_slice(&d.to_le_bytes());
                    }
                    out.extend_from_slice(&k1.to_le_bytes());
                    out.extend_from_slice(&k2.to_le_bytes());
                    out.extend_from_slice(&group.to_le_bytes());
                    out.push(*scale_type);
                    align4(&mut out);
                    for &h in c1_f16 {
                        out.extend_from_slice(&h.to_le_bytes());
                    }
                    align4(&mut out);
                    if *k2 > 0 {
                        for &h in c2_f16 {
                            out.extend_from_slice(&h.to_le_bytes());
                        }
                        align4(&mut out);
                    }
                    out.extend_from_slice(idx1);
                    align4(&mut out);
                    if *k2 > 0 {
                        out.extend_from_slice(idx2);
                        align4(&mut out);
                    }
                    out.extend_from_slice(scale_bytes);
                }
            }
        }

        out.extend_from_slice(&(self.pieces.len() as u32).to_le_bytes());
        for p in &self.pieces {
            push_str(&mut out, p);
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tzf7_and_tzf8_roundtrip_all_tensor_kinds() -> Result<(), String> {
        let mut w = TzfWriter::new(TzfVersion::Tzf8);
        w.add_cfg("arch", 1);
        w.add_cfg("tied_output_embed", 1);
        w.add_text("lang.0", "zh");
        w.add_text("lang.1", "en");

        let f32_vals = vec![0.25f32, -0.5, 1.0, 2.0, -3.5, 0.125];
        w.add_f32("t_f32", &[2, 3], &f32_vals);

        let i8_vals: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.05).collect();
        w.add_int8("t_i8", &[4, 8], 4, &i8_vals);

        let i4_vals: Vec<f32> = (0..64).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        w.add_int4("t_i4", &[4, 16], 8, &i4_vals);

        // 2-bit 4D-VQ (k1=4, k2=0, per-row)
        let c1 = vec![
            [0.5, -0.5, 0.25, -0.25],
            [1.0, 0.0, -1.0, 0.5],
            [-0.25, 0.75, 0.5, -0.75],
            [0.125, 0.25, 0.375, 0.5],
        ];
        let idx1_vq = vec![0u8, 1, 2, 3, 1, 0];
        let scales_vq = vec![1.0f32, 0.5, 2.0];
        w.add_vq4("t_vq2", &[3, 8], 0, &c1, &[], &idx1_vq, &[], &scales_vq);

        // 3-bit 4D-RVQ (k1=4, k2=4, group=8)
        let c2 = vec![
            [0.05, 0.0, 0.0, 0.0],
            [0.0, 0.05, 0.0, 0.0],
            [0.0, 0.0, 0.05, 0.0],
            [0.0, 0.0, 0.0, 0.05],
        ];
        // 3 rows x 2 blocks/row = 6 blocks -> 3 bytes for idx2
        let idx2_rvq = vec![0x10u8, 0x32, 0x01]; // blocks: 0, 1, 2, 3, 1, 0
        let scales_rvq = vec![0.5f32, 1.0, 1.5];
        w.add_vq4(
            "t_rvq3",
            &[3, 8],
            8,
            &c1,
            &c2,
            &idx1_vq,
            &idx2_rvq,
            &scales_rvq,
        );
        w.set_pieces(vec!["<blk>".into(), "▁hello".into(), "你".into()]);

        let bytes = w.finish();
        let mut ar = TzfArchive::parse(&bytes)?;
        assert_eq!(ar.version, TzfVersion::Tzf8);
        assert_eq!(ar.cfg_usize("arch", 0, 2)?, 1);
        assert_eq!(ar.cfg_usize("tied_output_embed", 0, 1)?, 1);
        assert_eq!(ar.pieces.len(), 3);

        let (_, dec_f32) = ar.take_f32("t_f32")?;
        assert_eq!(dec_f32, f32_vals);

        let (_, dec_i8) = ar.take_f32("t_i8")?;
        for (a, b) in dec_i8.iter().zip(&i8_vals) {
            assert!((a - b).abs() < 0.02);
        }

        let (_, dec_i4) = ar.take_f32("t_i4")?;
        for (a, b) in dec_i4.iter().zip(&i4_vals) {
            assert!((a - b).abs() < 0.15);
        }

        let (_, dec_vq2) = ar.take_f32("t_vq2")?;
        assert_eq!(dec_vq2.len(), 24);
        assert!((dec_vq2[0] - 0.5).abs() < 1e-3);
        assert!((dec_vq2[8] - -0.125).abs() < 1e-3); // row 1 (scale 0.5) * c1[2][0] (-0.25)

        let (_, dec_rvq3) = ar.take_f32("t_rvq3")?;
        assert_eq!(dec_rvq3.len(), 24);
        // row 0 (scale 0.5), blk 0: (c1[0] + c2[0]) * 0.5 = (0.5 + 0.05) * 0.5 = 0.275
        assert!((dec_rvq3[0] - 0.275).abs() < 2e-3);
        Ok(())
    }

    #[test]
    fn rejects_vq4_in_tzf7_and_corrupt_archives() {
        assert!(TzfArchive::parse(&[]).is_err());
        assert!(TzfArchive::parse(b"TZF7").is_err());
        assert!(TzfArchive::parse(b"NOPE0000").is_err());

        let mut w = TzfWriter::new(TzfVersion::Tzf7);
        w.add_vq4("bad", &[1, 4], 0, &[[0.0; 4]], &[], &[0], &[], &[1.0]);
        let bytes = w.finish();
        assert!(TzfArchive::parse(&bytes).is_err());
    }
}
