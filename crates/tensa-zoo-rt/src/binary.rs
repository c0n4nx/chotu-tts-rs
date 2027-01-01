//! Zero-copy, bounds-checked little-endian binary weight reader shared by compact model formats
//! (`.ctts`, `.tzf`, and future `tensa-zoo` formats).

use crate::math::f16_to_f32;

/// Sequential bounds-checked cursor over an immutable byte buffer.
#[derive(Debug, Clone, Copy)]
pub struct BinaryReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinaryReader<'a> {
    /// Creates a new reader positioned at byte offset `0`.
    #[must_use]
    pub const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    /// Current byte offset inside the underlying slice.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.pos
    }

    /// Number of unread bytes remaining.
    #[must_use]
    pub const fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    /// Reads an exact slice of `len` bytes without copying.
    pub fn take(&mut self, len: usize) -> Result<&'a [u8], &'static str> {
        let end = self.pos.checked_add(len).ok_or("binary: offset overflow")?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or("binary: unexpected end of buffer")?;
        self.pos = end;
        Ok(slice)
    }

    /// Advances the cursor up to 3 bytes so `position()` is 4-byte aligned.
    pub fn align4(&mut self) -> Result<(), &'static str> {
        let pad = (4 - (self.pos & 3)) & 3;
        if pad != 0 {
            let _ = self.take(pad)?;
        }
        Ok(())
    }

    /// Reads one unsigned byte.
    pub fn u8(&mut self) -> Result<u8, &'static str> {
        Ok(self.take(1)?[0])
    }

    /// Reads a little-endian `u16`.
    pub fn u16(&mut self) -> Result<u16, &'static str> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    /// Reads a little-endian `u32`.
    pub fn u32(&mut self) -> Result<u32, &'static str> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Reads a little-endian `i32`.
    pub fn i32(&mut self) -> Result<i32, &'static str> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Reads a little-endian `f32`.
    pub fn f32(&mut self) -> Result<f32, &'static str> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Reads `n` little-endian `f32` values into a newly allocated `Vec<f32>`.
    pub fn vec_f32(&mut self, n: usize) -> Result<Vec<f32>, &'static str> {
        let byte_len = n.checked_mul(4).ok_or("binary: size overflow")?;
        let bytes = self.take(byte_len)?;
        let mut out = Vec::with_capacity(n);
        for &c in bytes.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(c));
        }
        Ok(out)
    }

    /// Reads `n` IEEE-754 `f16` values (little-endian `u16`) and widens them to `f32`.
    pub fn vec_f16_as_f32(&mut self, n: usize) -> Result<Vec<f32>, &'static str> {
        let byte_len = n.checked_mul(2).ok_or("binary: size overflow")?;
        let bytes = self.take(byte_len)?;
        let mut out = Vec::with_capacity(n);
        for &c in bytes.as_chunks::<2>().0 {
            out.push(f16_to_f32(u16::from_le_bytes(c)));
        }
        Ok(out)
    }

    /// Reads a `u16`-length-prefixed UTF-8 string.
    pub fn string_u16(&mut self) -> Result<String, &'static str> {
        let len = usize::from(self.u16()?);
        let b = self.take(len)?;
        core::str::from_utf8(b)
            .map(ToOwned::to_owned)
            .map_err(|_| "binary: invalid utf-8 string")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::f32_to_f16;

    #[test]
    fn reader_decodes_primitives_and_rejects_truncation() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&42u32.to_le_bytes());
        buf.extend_from_slice(&(-7i32).to_le_bytes());
        buf.extend_from_slice(&1.5f32.to_le_bytes());
        buf.extend_from_slice(&f32_to_f16(2.25).to_le_bytes());
        buf.extend_from_slice(&3u16.to_le_bytes());
        buf.extend_from_slice(b"zoo");
        buf.push(0); // pad to 4-byte boundary

        let mut r = BinaryReader::new(&buf);
        assert_eq!(r.u32().ok(), Some(42));
        assert_eq!(r.i32().ok(), Some(-7));
        assert_eq!(r.f32().ok(), Some(1.5));
        assert_eq!(r.vec_f16_as_f32(1).ok(), Some(vec![2.25]));
        assert_eq!(r.string_u16().ok().as_deref(), Some("zoo"));
        assert!(r.align4().is_ok());
        assert_eq!(r.remaining(), 0);
        assert!(r.u8().is_err());
    }
}
