// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use sha2::{Digest, Sha256};

pub(crate) fn digest(data: &[u8]) -> [u8; 32] {
    #[cfg(target_arch = "aarch64")]
    {
        if hw_available() {

            return unsafe { aarch64::digest(data) };
        }
    }
    Sha256::digest(data).into()
}

pub(crate) fn hw_available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("sha2")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use core::arch::aarch64::*;
    use core::arch::asm;

    const H0: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    const K32: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    #[target_feature(enable = "sha2")]
    pub(super) unsafe fn digest(data: &[u8]) -> [u8; 32] {
        let mut state = H0;
        let full = data.len() / 64 * 64;

        unsafe { compress(&mut state, &data[..full]) };
        let rest = &data[full..];
        let mut tail = [0u8; 128];
        tail[..rest.len()].copy_from_slice(rest);
        tail[rest.len()] = 0x80;
        let tail_len = if rest.len() + 1 + 8 <= 64 { 64 } else { 128 };
        let bits = (data.len() as u64).wrapping_mul(8);
        tail[tail_len - 8..tail_len].copy_from_slice(&bits.to_be_bytes());

        unsafe { compress(&mut state, &tail[..tail_len]) };
        let mut out = [0u8; 32];
        for (chunk, word) in out.chunks_exact_mut(4).zip(state) {
            chunk.copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    #[target_feature(enable = "sha2")]
    unsafe fn compress(state: &mut [u32; 8], blocks: &[u8]) {
        debug_assert_eq!(blocks.len() % 64, 0);

        unsafe {
            let mut abcd = vld1q_u32(state[0..4].as_ptr());
            let mut efgh = vld1q_u32(state[4..8].as_ptr());
            for block in blocks.chunks_exact(64) {
                let abcd_orig = abcd;
                let efgh_orig = efgh;
                let mut s0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block[0..16].as_ptr())));
                let mut s1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block[16..32].as_ptr())));
                let mut s2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block[32..48].as_ptr())));
                let mut s3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block[48..64].as_ptr())));

                let mut tmp;
                let mut abcd_prev;
                macro_rules! rounds4 {
                    ($s:expr, $t:expr) => {
                        tmp = vaddq_u32($s, vld1q_u32(K32[$t..$t + 4].as_ptr()));
                        abcd_prev = abcd;
                        abcd = sha256h(abcd_prev, efgh, tmp);
                        efgh = sha256h2(efgh, abcd_prev, tmp);
                    };
                }
                rounds4!(s0, 0);
                rounds4!(s1, 4);
                rounds4!(s2, 8);
                rounds4!(s3, 12);
                for t in (16..64).step_by(16) {
                    s0 = sha256su1(sha256su0(s0, s1), s2, s3);
                    rounds4!(s0, t);
                    s1 = sha256su1(sha256su0(s1, s2), s3, s0);
                    rounds4!(s1, t + 4);
                    s2 = sha256su1(sha256su0(s2, s3), s0, s1);
                    rounds4!(s2, t + 8);
                    s3 = sha256su1(sha256su0(s3, s0), s1, s2);
                    rounds4!(s3, t + 12);
                }
                abcd = vaddq_u32(abcd, abcd_orig);
                efgh = vaddq_u32(efgh, efgh_orig);
            }
            vst1q_u32(state[0..4].as_mut_ptr(), abcd);
            vst1q_u32(state[4..8].as_mut_ptr(), efgh);
        }
    }

    #[inline(always)]
    unsafe fn sha256h(mut abcd: uint32x4_t, efgh: uint32x4_t, wk: uint32x4_t) -> uint32x4_t {

        unsafe {
            asm!(
                "SHA256H {:q}, {:q}, {:v}.4S",
                inout(vreg) abcd, in(vreg) efgh, in(vreg) wk,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        abcd
    }

    #[inline(always)]
    unsafe fn sha256h2(mut efgh: uint32x4_t, abcd: uint32x4_t, wk: uint32x4_t) -> uint32x4_t {

        unsafe {
            asm!(
                "SHA256H2 {:q}, {:q}, {:v}.4S",
                inout(vreg) efgh, in(vreg) abcd, in(vreg) wk,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        efgh
    }

    #[inline(always)]
    unsafe fn sha256su0(mut w0_3: uint32x4_t, w4_7: uint32x4_t) -> uint32x4_t {

        unsafe {
            asm!(
                "SHA256SU0 {:v}.4S, {:v}.4S",
                inout(vreg) w0_3, in(vreg) w4_7,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        w0_3
    }

    #[inline(always)]
    unsafe fn sha256su1(mut tw0_3: uint32x4_t, w8_11: uint32x4_t, w12_15: uint32x4_t) -> uint32x4_t {

        unsafe {
            asm!(
                "SHA256SU1 {:v}.4S, {:v}.4S, {:v}.4S",
                inout(vreg) tw0_3, in(vreg) w8_11, in(vreg) w12_15,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        tw0_3
    }
}

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    use super::*;

    #[test]
    fn matches_sha2_crate() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut bytes = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u8
        };
        let data: Vec<u8> = (0..70_000).map(|_| bytes()).collect();
        for len in (0..=300).chain([511, 512, 513, 2_303, 4_096, 65_535, 70_000]) {
            let expected: [u8; 32] = Sha256::digest(&data[..len]).into();
            assert_eq!(digest(&data[..len]), expected, "len {len}");
        }

        assert_eq!(
            hex::encode(digest(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn reports_hardware_on_aarch64_with_sha2() {
        #[cfg(target_arch = "aarch64")]
        assert_eq!(hw_available(), std::arch::is_aarch64_feature_detected!("sha2"));
        #[cfg(not(target_arch = "aarch64"))]
        assert!(!hw_available());
    }
}
