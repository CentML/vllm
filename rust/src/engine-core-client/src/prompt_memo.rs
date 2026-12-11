// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Prefix memo for prompt block hashes. A multi-turn request repeats its
//! conversation so far, so most of its blocks hash as in an earlier request.
//! Prompts are fingerprinted every `MEMO_CHECKPOINT` tokens; a fingerprint hit
//! is reused only after an exact token comparison, so reuse never changes a
//! hash.

use std::collections::HashMap;
use std::sync::Arc;

use indexmap::IndexMap;

pub(crate) const MEMO_CHECKPOINT: usize = 1024;
pub(crate) const MAX_ENTRIES: usize = 512;
pub(crate) const MAX_CACHED_TOKENS: usize = 16 * 1024 * 1024;
pub(crate) type Hash = [u8; 32];
type FastDigest = [u64; 2];

#[derive(Clone, Eq, Hash, PartialEq)]
pub(crate) struct MemoKey {
    scope: Option<Arc<str>>,
    pub(crate) tokens: usize,
    digest: FastDigest,
}

pub(crate) struct MemoEntry {
    pub(crate) tokens: Vec<u32>,
    pub(crate) hashes: Vec<Hash>,
    pub(crate) keys: Vec<MemoKey>,
}

#[derive(Default)]
pub(crate) struct Memo {
    pub(crate) entries: IndexMap<u64, Arc<MemoEntry>>,
    pub(crate) prefixes: HashMap<MemoKey, u64>,
    pub(crate) tokens: usize,
    next_id: u64,
}

impl Memo {

    pub(crate) fn find(&mut self, keys: &[MemoKey]) -> Option<(usize, Arc<MemoEntry>)> {
        for key in keys.iter().rev() {
            if let Some(&id) = self.prefixes.get(key) {
                let entry = self.entries.shift_remove(&id)?;
                self.entries.insert(id, Arc::clone(&entry));
                return Some((key.tokens, entry));
            }
        }
        None
    }

    pub(crate) fn insert(&mut self, entry: Arc<MemoEntry>) -> Vec<Arc<MemoEntry>> {
        let id = self.next_id;
        self.next_id += 1;
        for key in &entry.keys {
            self.prefixes.insert(key.clone(), id);
        }
        self.tokens += entry.tokens.len();
        self.entries.insert(id, entry);
        let mut evicted = Vec::new();
        while self.entries.len() > MAX_ENTRIES || self.tokens > MAX_CACHED_TOKENS {
            if let Some((old_id, old)) = self.entries.shift_remove_index(0) {
                self.tokens -= old.tokens.len();
                for key in &old.keys {
                    if self.prefixes.get(key) == Some(&old_id) {
                        self.prefixes.remove(key);
                    }
                }
                evicted.push(old);
            }
        }
        evicted
    }
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

pub(crate) fn memo_keys(tokens: &[u32], scope: Option<&str>) -> Vec<MemoKey> {
    let scope = scope.map(Arc::from);
    let mut h0: u64 = 0x243f_6a88_85a3_08d3;
    let mut h1: u64 = 0x1319_8a2e_0370_7344;
    let mut keys = Vec::with_capacity(tokens.len() / MEMO_CHECKPOINT);
    for (index, checkpoint) in tokens.chunks_exact(MEMO_CHECKPOINT).enumerate() {
        let mut chunks = checkpoint.chunks_exact(4);
        for c in chunks.by_ref() {
            let w0 = (c[0] as u64) | ((c[1] as u64) << 32);
            let w1 = (c[2] as u64) | ((c[3] as u64) << 32);
            h0 = h0.wrapping_add(w0).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            h0 ^= h0 >> 29;
            h1 = h1.wrapping_add(w1 ^ h0).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
            h1 ^= h1 >> 32;
        }
        keys.push(MemoKey {
            scope: scope.clone(),
            tokens: (index + 1) * MEMO_CHECKPOINT,
            digest: [mix64(h0 ^ ((index as u64).wrapping_add(1))), mix64(h1 ^ h0)],
        });
    }
    keys
}
