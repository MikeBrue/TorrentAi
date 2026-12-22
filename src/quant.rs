//! GGML block dequantization for the stored precisions used by the pinned GGUF files.
//! Weights stay quantized on disk and in RAM. Rows are expanded only while a matmul runs.

use anyhow::{bail, Result};

pub const GGML_F32: u32 = 0;
pub const GGML_F16: u32 = 1;
pub const GGML_Q8_0: u32 = 8;
pub const GGML_Q4_K: u32 = 12;
pub const GGML_Q5_K: u32 = 13;
pub const GGML_Q6_K: u32 = 14;

pub fn type_name(ty: u32) -> &'static str {
    match ty {
        GGML_F32 => "F32",
        GGML_F16 => "F16",
        GGML_Q8_0 => "Q8_0",
        GGML_Q4_K => "Q4_K",
        GGML_Q5_K => "Q5_K",
        GGML_Q6_K => "Q6_K",
        _ => "unknown",
    }
}

pub fn block_size(ty: u32) -> Result<usize> {
    Ok(match ty {
        GGML_F32 | GGML_F16 => 1,
        GGML_Q8_0 => 32,
        GGML_Q4_K | GGML_Q5_K | GGML_Q6_K => 256,
        _ => bail!("unsupported ggml type {ty}"),
    })
}

pub fn type_bytes(ty: u32, elements: u64) -> Result<u64> {
    let n = elements as usize;
    let bytes = match ty {
        GGML_F32 => n * 4,
        GGML_F16 => n * 2,
        GGML_Q8_0 => {
            if n % 32 != 0 {
                bail!("Q8_0 length {n} is not a multiple of 32");
            }
            (n / 32) * 34
        }
        GGML_Q4_K => {
            if n % 256 != 0 {
                bail!("Q4_K length {n} is not a multiple of 256");
            }
            (n / 256) * 144
        }
        GGML_Q5_K => {
            if n % 256 != 0 {
                bail!("Q5_K length {n} is not a multiple of 256");
            }
            (n / 256) * 176
        }
        GGML_Q6_K => {
            if n % 256 != 0 {
                bail!("Q6_K length {n} is not a multiple of 256");
            }
            (n / 256) * 210
        }
        _ => bail!("unsupported ggml type {ty}"),
    };
    Ok(bytes as u64)
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut mant = frac;
            let mut e = 127 - 15 + 1;
            while mant & 0x400 == 0 {
                mant <<= 1;
                e -= 1;
            }
            mant &= 0x3ff;
            (sign << 31) | ((e as u32) << 23) | (mant << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Dequantize `n` values from a tensor row that starts at a block boundary.
pub fn dequant_row(ty: u32, data: &[u8], n: usize, out: &mut [f32]) -> Result<()> {
    if out.len() < n {
        bail!("dequant output too small");
    }
    match ty {
        GGML_F32 => {
            if data.len() < n * 4 {
                bail!("short F32 row");
            }
            for i in 0..n {
                out[i] = f32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        GGML_F16 => {
            if data.len() < n * 2 {
                bail!("short F16 row");
            }
            for i in 0..n {
                let h = u16::from_le_bytes(data[i * 2..i * 2 + 2].try_into().unwrap());
                out[i] = f16_to_f32(h);
            }
        }
        GGML_Q8_0 => dequant_q8_0(data, n, out)?,
        GGML_Q4_K => dequant_q4_k(data, n, out)?,
        GGML_Q5_K => dequant_q5_k(data, n, out)?,
        GGML_Q6_K => dequant_q6_k(data, n, out)?,
        _ => bail!("unsupported ggml type {ty}"),
    }
    Ok(())
}

fn dequant_q8_0(data: &[u8], n: usize, out: &mut [f32]) -> Result<()> {
    if n % 32 != 0 || data.len() < (n / 32) * 34 {
        bail!("short Q8_0 row");
    }
    for b in 0..(n / 32) {
        let base = b * 34;
        let d = f16_to_f32(u16::from_le_bytes(data[base..base + 2].try_into().unwrap()));
        for i in 0..32 {
            let q = data[base + 2 + i] as i8;
            out[b * 32 + i] = d * q as f32;
        }
    }
    Ok(())
}

fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

fn dequant_q4_k(data: &[u8], n: usize, out: &mut [f32]) -> Result<()> {
    if n % 256 != 0 || data.len() < (n / 256) * 144 {
        bail!("short Q4_K row");
    }
    for b in 0..(n / 256) {
        let blk = &data[b * 144..(b + 1) * 144];
        let d = f16_to_f32(u16::from_le_bytes(blk[0..2].try_into().unwrap()));
        let min = f16_to_f32(u16::from_le_bytes(blk[2..4].try_into().unwrap()));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let mut y = b * 256;
        let mut is = 0usize;
        let mut qoff = 0usize;
        for _ in 0..4 {
            let (sc, m) = get_scale_min_k4(is, scales);
            let d1 = d * sc as f32;
            let m1 = min * m as f32;
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc2 as f32;
            let m2 = min * m2 as f32;
            for l in 0..32 {
                out[y + l] = d1 * (qs[qoff + l] & 0x0f) as f32 - m1;
            }
            for l in 0..32 {
                out[y + 32 + l] = d2 * (qs[qoff + l] >> 4) as f32 - m2;
            }
            y += 64;
            qoff += 32;
            is += 2;
        }
    }
    Ok(())
}

fn dequant_q5_k(data: &[u8], n: usize, out: &mut [f32]) -> Result<()> {
    if n % 256 != 0 || data.len() < (n / 256) * 176 {
        bail!("short Q5_K row");
    }
    for b in 0..(n / 256) {
        let blk = &data[b * 176..(b + 1) * 176];
        let d = f16_to_f32(u16::from_le_bytes(blk[0..2].try_into().unwrap()));
        let min = f16_to_f32(u16::from_le_bytes(blk[2..4].try_into().unwrap()));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let mut y = b * 256;
        let mut is = 0usize;
        let mut qoff = 0usize;
        let mut u = 1u8;
        for _ in 0..4 {
            let (sc, m) = get_scale_min_k4(is, scales);
            let d1 = d * sc as f32;
            let m1 = min * m as f32;
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc2 as f32;
            let m2 = min * m2 as f32;
            for l in 0..32 {
                let hi = if qh[l] & u != 0 { 16 } else { 0 };
                out[y + l] = d1 * ((qs[qoff + l] & 0x0f) + hi) as f32 - m1;
            }
            let u2 = u << 1;
            for l in 0..32 {
                let hi = if qh[l] & u2 != 0 { 16 } else { 0 };
                out[y + 32 + l] = d2 * ((qs[qoff + l] >> 4) + hi) as f32 - m2;
            }
            y += 64;
            qoff += 32;
            is += 2;
            u <<= 2;
        }
    }
    Ok(())
}

fn dequant_q6_k(data: &[u8], n: usize, out: &mut [f32]) -> Result<()> {
    if n % 256 != 0 || data.len() < (n / 256) * 210 {
        bail!("short Q6_K row");
    }
    for b in 0..(n / 256) {
        let blk = &data[b * 210..(b + 1) * 210];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes(blk[208..210].try_into().unwrap()));
        for half in 0..2 {
            let ql = &ql[half * 64..];
            let qh = &qh[half * 32..];
            let sc = &sc[half * 8..];
            let y = b * 256 + half * 128;
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0x0f) | (((qh[l] >> 0) & 3) << 4)) as i8 - 32;
                let q2 = ((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
                out[y + l] = d * (sc[is] as i8) as f32 * q1 as f32;
                out[y + l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                out[y + l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                out[y + l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_block_roundtrip_scale() {
        let mut block = vec![0u8; 34];
        // f16 1.0 = 0x3c00
        block[0] = 0x00;
        block[1] = 0x3c;
        block[2] = 3; // first quant
        let mut out = [0f32; 32];
        dequant_row(GGML_Q8_0, &block, 32, &mut out).unwrap();
        assert!((out[0] - 3.0).abs() < 1e-5);
        assert_eq!(out[1], 0.0);
    }

    #[test]
    fn f16_one() {
        assert!((f16_to_f32(0x3c00) - 1.0).abs() < 1e-6);
    }
}
