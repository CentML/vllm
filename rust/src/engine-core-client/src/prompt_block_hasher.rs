// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Prompt block hashes computed in the frontend, so that the engine doesn't
//! hash long prompts on its input thread.
//!
//! Each hash must be byte-identical to the engine's own, because the engine
//! chains the hashes of blocks completed by outputs onto them, and because KV
//! connectors and KV-event consumers compare them across instances.
//!
//! Original Python definitions:
//! - `hash_block_tokens`, `generate_block_hash_extra_keys` and
//!   `get_request_block_hasher`:
//!   <https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_utils.py>
//! - `sha256` and `sha256_cbor`:
//!   <https://github.com/vllm-project/vllm/blob/main/vllm/utils/hashing.py>

use sha2::{Digest, Sha256};

use crate::protocol::handshake::PrefixHashConfig;
use crate::protocol::request::{BlockHash, EngineCoreRequest};

/// Python's C pickler starts a new frame once one reaches 64 KiB, which this
/// encoder doesn't reproduce, so longer keys are left to the engine.
const PICKLE_FRAME_SIZE_TARGET: usize = 64 * 1024;

/// How the engine serializes `(parent_hash, tuple(block_tokens), extra_keys)`
/// before hashing it with SHA-256.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeyEncoding {
    /// `sha256`: `pickle.dumps(key, protocol=5)`.
    Pickle,
    /// `sha256_cbor`: `cbor2.dumps(key, canonical=True)`.
    Cbor,
}

/// A Python value in a block's extra keys, limited to the kinds this frontend
/// encodes.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ExtraKey<'a> {
    None,
    Int(u32),
    Str(&'a str),
    Tuple(Vec<ExtraKey<'a>>),
}

/// The request-level inputs to `generate_block_hash_extra_keys` that this
/// frontend encodes.
struct RequestExtraKeys<'a> {
    /// `("lora", lora_name, lora_path)`, on every block.
    lora: Option<ExtraKey<'a>>,
    /// A non-empty cache salt, keyed on the first block only.
    cache_salt: Option<&'a str>,
}

impl<'a> RequestExtraKeys<'a> {
    /// The extra keys of the block starting at `start`: a tuple of the LoRA
    /// and cache-salt keys, or `None` without either.
    fn for_block(&self, start: usize) -> ExtraKey<'a> {
        let cache_salt = self
            .cache_salt
            .filter(|_| start == 0)
            .map(|salt| ExtraKey::Tuple(vec![ExtraKey::Str("cache_salt"), ExtraKey::Str(salt)]));
        let keys: Vec<_> = self.lora.iter().cloned().chain(cache_salt).collect();
        if keys.is_empty() {
            ExtraKey::None
        } else {
            ExtraKey::Tuple(keys)
        }
    }
}

/// Computes the hashes of a prompt's full blocks the way the engine would.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PromptBlockHasher {
    encoding: KeyEncoding,
    block_size: usize,
    none_hash: Vec<u8>,
    num_lookahead_tokens: usize,

    memo: HashMemoHandle,

    fast: bool,
}

pub(crate) const FAST_BLOCK_HASH_ENV: &str = "VLLM_RS_FAST_BLOCK_HASH";

fn fast_block_hash_enabled() -> bool {
    matches!(
        std::env::var(FAST_BLOCK_HASH_ENV).ok().as_deref().map(str::trim),
        Some("1" | "true" | "TRUE" | "True")
    )
}

pub(crate) const PROMPT_HASH_MEMO_ENV: &str = "VLLM_RS_PROMPT_HASH_MEMO";

fn prompt_hash_memo_capacity() -> usize {
    std::env::var(PROMPT_HASH_MEMO_ENV)
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(0)
}

#[derive(Debug)]
struct HashMemo {

    generation_capacity: usize,
    current: std::collections::HashMap<u64, Vec<MemoEntry>, IdentityBuildHasher>,
    current_len: usize,
    previous: std::collections::HashMap<u64, Vec<MemoEntry>, IdentityBuildHasher>,
}

#[derive(Debug)]
struct MemoEntry {
    parent: Box<[u8]>,

    tokens: Box<[u32]>,
    hash: Vec<u8>,
}

type IdentityBuildHasher = std::hash::BuildHasherDefault<IdentityHasher>;

#[derive(Debug, Default)]
struct IdentityHasher(u64);

impl std::hash::Hasher for IdentityHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 << 8) | u64::from(byte);
        }
    }
    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}

fn memo_fingerprint(parent: &[u8], tokens: &[u32]) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    #[inline(always)]
    fn mix(h: u64, word: u64) -> u64 {
        (h.rotate_left(5) ^ word).wrapping_mul(K)
    }
    let mut lanes = [tokens.len() as u64, 1, 2, 3];
    for chunk in parent.chunks(8) {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        lanes[0] = mix(lanes[0], u64::from_le_bytes(word));
    }
    let mut octets = tokens.chunks_exact(8);
    for t in &mut octets {
        lanes[0] = mix(lanes[0], u64::from(t[0]) | (u64::from(t[1]) << 32));
        lanes[1] = mix(lanes[1], u64::from(t[2]) | (u64::from(t[3]) << 32));
        lanes[2] = mix(lanes[2], u64::from(t[4]) | (u64::from(t[5]) << 32));
        lanes[3] = mix(lanes[3], u64::from(t[6]) | (u64::from(t[7]) << 32));
    }
    for &token in octets.remainder() {
        lanes[0] = mix(lanes[0], u64::from(token));
    }
    let h = mix(mix(mix(lanes[0], lanes[1]), lanes[2]), lanes[3]);

    let mut z = h;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

impl HashMemo {
    fn new(capacity: usize) -> Self {
        Self {
            generation_capacity: capacity.div_ceil(2).max(1),
            current: Default::default(),
            current_len: 0,
            previous: Default::default(),
        }
    }

    fn get(&mut self, fingerprint: u64, parent: &[u8], tokens: &[u32]) -> Option<Vec<u8>> {
        let matches = |entry: &MemoEntry| &*entry.parent == parent && &*entry.tokens == tokens;
        if let Some(bucket) = self.current.get(&fingerprint)
            && let Some(entry) = bucket.iter().find(|entry| matches(entry))
        {
            return Some(entry.hash.clone());
        }
        let bucket = self.previous.get_mut(&fingerprint)?;
        let at = bucket.iter().position(matches)?;
        let entry = bucket.swap_remove(at);
        let hash = entry.hash.clone();
        self.insert_entry(fingerprint, entry);
        Some(hash)
    }

    fn insert_entry(&mut self, fingerprint: u64, entry: MemoEntry) {
        if self.current_len >= self.generation_capacity {
            self.previous = std::mem::take(&mut self.current);
            self.current_len = 0;
        }
        self.current.entry(fingerprint).or_default().push(entry);
        self.current_len += 1;
    }
}

#[derive(Debug, Clone, Default)]
struct HashMemoHandle(Option<std::sync::Arc<parking_lot::Mutex<HashMemo>>>);

impl PartialEq for HashMemoHandle {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for HashMemoHandle {}

impl PromptBlockHasher {
    /// Return a hasher for the engine's config, or `None` when this frontend
    /// can't reproduce its hashes, in which case the engine hashes prompts.
    pub(crate) fn new(config: &PrefixHashConfig) -> Option<Self> {
        // TODO: support `xxhash` and `xxhash_cbor` (XXH3-128 over the same
        // encodings).
        let encoding = match config.hash_algo.as_str() {
            "sha256" => KeyEncoding::Pickle,
            "sha256_cbor" => KeyEncoding::Cbor,
            _ => return None,
        };
        let block_size = usize::try_from(config.hash_block_size).ok()?;
        let num_lookahead_tokens = usize::try_from(config.num_lookahead_tokens).ok()?;
        let none_hash = config.none_hash.0.clone();
        // Both encodings below write the parent hash with a 1-byte length.
        let supported = block_size > 0 && none_hash.len() < 256;
        supported.then_some(Self {
            encoding,
            block_size,
            none_hash,
            num_lookahead_tokens,
            memo: HashMemoHandle::default(),
            fast: false,
        })
        .map(|hasher| {
            hasher
                .with_memo_capacity(prompt_hash_memo_capacity())
                .with_fast_hash(fast_block_hash_enabled())
        })
    }

    pub(crate) fn with_fast_hash(mut self, enabled: bool) -> Self {
        self.fast = enabled;
        self
    }

    fn sha256(&self, key: &[u8]) -> Vec<u8> {
        if self.fast {
            crate::sha256_hw::digest(key).to_vec()
        } else {
            Sha256::digest(key).to_vec()
        }
    }

    pub(crate) fn with_memo_capacity(mut self, capacity: usize) -> Self {
        self.memo = HashMemoHandle((capacity > 0).then(|| {
            std::sync::Arc::new(parking_lot::Mutex::new(HashMemo::new(capacity)))
        }));
        self
    }

    /// Return the request's prompt block hashes, or `None` if the engine has to
    /// compute them because they need inputs this frontend doesn't encode.
    pub(crate) fn hash_request(&self, request: &EngineCoreRequest) -> Option<Vec<BlockHash>> {
        // TODO: encode multimodal extra keys, `("mm", identifier, offset)` per
        // item overlapping the block, and the prompt-embeds keys of mixed-mode
        // requests once this frontend supports prompt embeds.
        let unsupported = request.mm_features.as_ref().is_some_and(|features| !features.is_empty())
            || request.prompt_embeds.is_some()
            || request.prompt_is_token_ids.is_some();
        if unsupported {
            return None;
        }
        let lora = request.lora_request.as_ref();
        // Python adds no cache-salt key for an empty salt.
        let cache_salt = request.cache_salt.as_deref().filter(|salt| !salt.is_empty());
        let strings = (lora.into_iter())
            .flat_map(|lora| [lora.lora_name.as_str(), lora.lora_path.as_str()])
            .chain(cache_salt);
        if self.encoding == KeyEncoding::Pickle && may_share_pickled_objects(strings) {
            return None;
        }
        let keys = RequestExtraKeys {
            lora: lora.map(|lora| {
                ExtraKey::Tuple(vec![
                    ExtraKey::Str("lora"),
                    ExtraKey::Str(&lora.lora_name),
                    ExtraKey::Str(&lora.lora_path),
                ])
            }),
            cache_salt,
        };
        let token_ids = request.prompt_token_ids.as_ref()?.to_u32_vec()?;
        self.hash_prompt(&token_ids, &keys)
    }

    /// Hash each full block of `token_ids` whose lookahead tokens are also in
    /// the prompt, chained from the engine's `NONE_HASH`. Returns `None` for a
    /// key this frontend can't encode exactly.
    fn hash_prompt(
        &self,
        token_ids: &[u32],
        keys: &RequestExtraKeys<'_>,
    ) -> Option<Vec<BlockHash>> {
        let lookahead = self.num_lookahead_tokens;
        let num_blocks = token_ids.len().saturating_sub(lookahead) / self.block_size;
        if let Some(memo) = &self.memo.0
            && keys.lora.is_none()
            && keys.cache_salt.is_none()
        {
            return self.hash_prompt_memo(memo, token_ids, keys, num_blocks);
        }
        let mut key = Vec::new();
        let mut parent = self.none_hash.clone();
        (0..num_blocks)
            .map(|index| {
                parent = self.hash_block(&mut key, &parent, token_ids, index, keys)?;
                Some(BlockHash(parent.clone()))
            })
            .collect()
    }

    fn hash_block(
        &self,
        key: &mut Vec<u8>,
        parent: &[u8],
        token_ids: &[u32],
        index: usize,
        keys: &RequestExtraKeys<'_>,
    ) -> Option<Vec<u8>> {
        let lookahead = self.num_lookahead_tokens;
        let start = index * self.block_size;
        let end = start + self.block_size;
        let mut extra_keys = keys.for_block(start);

        if lookahead > 0 {
            let tokens = token_ids[end..end + lookahead].iter().map(|&t| ExtraKey::Int(t));
            extra_keys = ExtraKey::Tuple([extra_keys].into_iter().chain(tokens).collect());
        }
        key.clear();
        let block = &token_ids[start..end];
        match self.encoding {
            KeyEncoding::Pickle => encode_pickle_key(key, parent, block, &extra_keys, self.fast)?,
            KeyEncoding::Cbor => encode_cbor_key(key, parent, block, &extra_keys, self.fast),
        }
        Some(self.sha256(key))
    }

    fn hash_prompt_memo(
        &self,
        memo: &parking_lot::Mutex<HashMemo>,
        token_ids: &[u32],
        keys: &RequestExtraKeys<'_>,
        num_blocks: usize,
    ) -> Option<Vec<BlockHash>> {
        let lookahead = self.num_lookahead_tokens;
        let window = |index: usize| {
            let start = index * self.block_size;
            &token_ids[start..start + self.block_size + lookahead]
        };
        let mut hashes: Vec<BlockHash> = Vec::with_capacity(num_blocks);
        let mut parent = self.none_hash.clone();

        {
            let mut memo = memo.lock();
            while hashes.len() < num_blocks {
                let tokens = window(hashes.len());
                let fingerprint = memo_fingerprint(&parent, tokens);
                let Some(hash) = memo.get(fingerprint, &parent, tokens) else {
                    break;
                };
                parent.clone_from(&hash);
                hashes.push(BlockHash(hash));
            }
        }
        let first_new = hashes.len();
        let mut key = Vec::new();
        let mut new_entries = Vec::with_capacity(num_blocks - first_new);
        for index in first_new..num_blocks {
            let hash = self.hash_block(&mut key, &parent, token_ids, index, keys)?;
            let tokens = window(index);
            new_entries.push((
                memo_fingerprint(&parent, tokens),
                MemoEntry {
                    parent: parent.clone().into_boxed_slice(),
                    tokens: tokens.into(),
                    hash: hash.clone(),
                },
            ));
            parent.clone_from(&hash);
            hashes.push(BlockHash(hash));
        }
        if !new_entries.is_empty() {
            let mut memo = memo.lock();
            for (fingerprint, entry) in new_entries {
                memo.insert_entry(fingerprint, entry);
            }
        }
        Some(hashes)
    }
}

/// Whether pickle may write one of these strings as a reference to an
/// identical object earlier in the key instead of writing it again: pickle's
/// memo is by object identity, CPython shares the empty and single-Latin-1-
/// character strings, and a string could also be the very object of a key
/// literal. Conservative; requests where this matters are left to the engine.
fn may_share_pickled_objects<'a>(strings: impl Iterator<Item = &'a str>) -> bool {
    let shared_by_cpython = |s: &str| {
        let mut chars = s.chars();
        match (chars.next(), chars.next()) {
            (None, _) => true,
            (Some(c), None) => u32::from(c) < 0x100,
            _ => false,
        }
    };
    let strings: Vec<_> = strings.collect();
    strings.iter().enumerate().any(|(i, s)| {
        ["lora", "cache_salt"].contains(s) || (shared_by_cpython(s) && strings[i + 1..].contains(s))
    })
}

const MEMOIZE: u8 = 0x94;

/// Write `pickle.dumps((parent, tuple(block), extra_keys), protocol=5)`, as
/// CPython's C pickler writes it.
fn encode_pickle_key(
    out: &mut Vec<u8>,
    parent: &[u8],
    block: &[u32],
    extra_keys: &ExtraKey<'_>,
    chunked: bool,
) -> Option<()> {
    // PROTO 5, then FRAME with the length of everything after it.
    out.extend_from_slice(&[0x80, 0x05, 0x95]);
    let frame_len_at = out.len();
    out.extend_from_slice(&[0; 8]);
    // SHORT_BINBYTES parent.
    out.push(b'C');
    out.push(u8::try_from(parent.len()).ok()?);
    out.extend_from_slice(parent);
    out.push(MEMOIZE);
    write_pickle_tuple(out, block.len(), |out| {
        if chunked {
            write_pickle_ints_chunked(out, block)
        } else {
            block.iter().try_for_each(|&token| write_pickle_int(out, token))
        }
    })?;
    write_pickle_value(out, extra_keys)?;
    // TUPLE3 for the key itself, then STOP.
    out.extend_from_slice(&[0x87, MEMOIZE, b'.']);
    let frame_len = out.len() - frame_len_at - 8;
    if frame_len >= PICKLE_FRAME_SIZE_TARGET {
        return None;
    }
    out[frame_len_at..frame_len_at + 8].copy_from_slice(&(frame_len as u64).to_le_bytes());
    Some(())
}

/// Write a non-empty tuple whose items `write_items` writes.
fn write_pickle_tuple(
    out: &mut Vec<u8>,
    len: usize,
    write_items: impl FnOnce(&mut Vec<u8>) -> Option<()>,
) -> Option<()> {
    if len == 0 {
        // EMPTY_TUPLE, which pickle doesn't memoize.
        out.push(b')');
        return Some(());
    }
    // Tuples of up to three items have dedicated opcodes; longer ones use MARK.
    if len > 3 {
        out.push(b'(');
    }
    write_items(out)?;
    out.push(match len {
        1 => 0x85, // TUPLE1
        2 => 0x86, // TUPLE2
        3 => 0x87, // TUPLE3
        _ => b't', // TUPLE
    });
    out.push(MEMOIZE);
    Some(())
}

fn write_pickle_int(out: &mut Vec<u8>, value: u32) -> Option<()> {
    match value {
        // BININT1, BININT2, BININT (signed).
        0..=0xff => out.extend_from_slice(&[b'K', value as u8]),
        0x100..=0xffff => {
            out.push(b'M');
            out.extend_from_slice(&(value as u16).to_le_bytes());
        }
        0x1_0000..=0x7fff_ffff => {
            out.push(b'J');
            out.extend_from_slice(&value.to_le_bytes());
        }
        // Larger ints are pickled with LONG1, which no real token id needs.
        _ => return None,
    }
    Some(())
}

const CHUNK_TOKENS: usize = 64;

fn write_pickle_ints_chunked(out: &mut Vec<u8>, tokens: &[u32]) -> Option<()> {
    let mut buf = [0u8; CHUNK_TOKENS * 5];
    for chunk in tokens.chunks(CHUNK_TOKENS) {
        let mut n = 0;
        for &token in chunk {
            match token {
                0..=0xff => {
                    buf[n] = b'K';
                    buf[n + 1] = token as u8;
                    n += 2;
                }
                0x100..=0xffff => {
                    buf[n] = b'M';
                    buf[n + 1..n + 3].copy_from_slice(&(token as u16).to_le_bytes());
                    n += 3;
                }
                0x1_0000..=0x7fff_ffff => {
                    buf[n] = b'J';
                    buf[n + 1..n + 5].copy_from_slice(&token.to_le_bytes());
                    n += 5;
                }
                _ => return None,
            }
        }
        out.extend_from_slice(&buf[..n]);
    }
    Some(())
}

fn write_cbor_ints_chunked(out: &mut Vec<u8>, tokens: &[u32]) {
    let mut buf = [0u8; CHUNK_TOKENS * 5];
    for chunk in tokens.chunks(CHUNK_TOKENS) {
        let mut n = 0;
        for &token in chunk {
            match token {
                0..=23 => {
                    buf[n] = token as u8;
                    n += 1;
                }
                24..=0xff => {
                    buf[n] = 24;
                    buf[n + 1] = token as u8;
                    n += 2;
                }
                0x100..=0xffff => {
                    buf[n] = 25;
                    buf[n + 1..n + 3].copy_from_slice(&(token as u16).to_be_bytes());
                    n += 3;
                }
                _ => {
                    buf[n] = 26;
                    buf[n + 1..n + 5].copy_from_slice(&token.to_be_bytes());
                    n += 5;
                }
            }
        }
        out.extend_from_slice(&buf[..n]);
    }
}

fn write_pickle_value(out: &mut Vec<u8>, value: &ExtraKey<'_>) -> Option<()> {
    match value {
        ExtraKey::None => out.push(b'N'),
        ExtraKey::Int(value) => write_pickle_int(out, *value)?,
        ExtraKey::Str(s) => {
            // SHORT_BINUNICODE or BINUNICODE, of the UTF-8 bytes.
            match u8::try_from(s.len()) {
                Ok(len) => out.extend_from_slice(&[0x8c, len]),
                Err(_) => {
                    out.push(b'X');
                    out.extend_from_slice(&u32::try_from(s.len()).ok()?.to_le_bytes());
                }
            }
            out.extend_from_slice(s.as_bytes());
            out.push(MEMOIZE);
        }
        ExtraKey::Tuple(items) => write_pickle_tuple(out, items.len(), |out| {
            items.iter().try_for_each(|item| write_pickle_value(out, item))
        })?,
    }
    Some(())
}

const CBOR_BYTES: u8 = 0x40;
const CBOR_TEXT: u8 = 0x60;
const CBOR_ARRAY: u8 = 0x80;
const CBOR_NULL: u8 = 0xf6;

/// Write `cbor2.dumps((parent, tuple(block), extra_keys), canonical=True)`.
fn encode_cbor_key(
    out: &mut Vec<u8>,
    parent: &[u8],
    block: &[u32],
    extra_keys: &ExtraKey<'_>,
    chunked: bool,
) {
    out.push(CBOR_ARRAY | 3);
    write_cbor_head(out, CBOR_BYTES, parent.len() as u64);
    out.extend_from_slice(parent);
    write_cbor_head(out, CBOR_ARRAY, block.len() as u64);
    if chunked {
        write_cbor_ints_chunked(out, block);
    } else {
        for &token in block {
            write_cbor_head(out, 0x00, token.into());
        }
    }
    write_cbor_value(out, extra_keys);
}

fn write_cbor_value(out: &mut Vec<u8>, value: &ExtraKey<'_>) {
    match value {
        ExtraKey::None => out.push(CBOR_NULL),
        ExtraKey::Int(value) => write_cbor_head(out, 0x00, (*value).into()),
        ExtraKey::Str(s) => {
            write_cbor_head(out, CBOR_TEXT, s.len() as u64);
            out.extend_from_slice(s.as_bytes());
        }
        ExtraKey::Tuple(items) => {
            write_cbor_head(out, CBOR_ARRAY, items.len() as u64);
            items.iter().for_each(|item| write_cbor_value(out, item));
        }
    }
}

/// Write a CBOR item head in its shortest form, as canonical encoding requires.
fn write_cbor_head(out: &mut Vec<u8>, major: u8, value: u64) {
    match value {
        0..=23 => out.push(major | value as u8),
        24..=0xff => out.extend_from_slice(&[major | 24, value as u8]),
        0x100..=0xffff => {
            out.push(major | 25);
            out.extend_from_slice(&(value as u16).to_be_bytes());
        }
        0x1_0000..=0xffff_ffff => {
            out.push(major | 26);
            out.extend_from_slice(&(value as u32).to_be_bytes());
        }
        _ => {
            out.push(major | 27);
            out.extend_from_slice(&value.to_be_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde::Deserialize;

    use super::*;
    use crate::protocol::lora::LoraRequest;

    const SHA256_NONE_HASH: &str =
        "066b1e8987e027138e98701c46128929378935f9b6cd1549105ae6b4f0d71198";
    const SHA256_CBOR_NONE_HASH: &str =
        "9bd96a485ad84efdafb72ee48a1d7a69bcead0f8f0433173941b276b9581eef0";

    fn hasher(hash_algo: &str, block_size: u64, lookahead: u64) -> PromptBlockHasher {
        let none_hash = match hash_algo {
            "sha256" => SHA256_NONE_HASH,
            _ => SHA256_CBOR_NONE_HASH,
        };
        PromptBlockHasher::new(&PrefixHashConfig {
            hash_algo: hash_algo.to_string(),
            hash_block_size: block_size,
            none_hash: BlockHash(hex::decode(none_hash).unwrap()),
            num_lookahead_tokens: lookahead,
        })
        .unwrap()
    }

    fn request(prompt_token_ids: Vec<u32>) -> EngineCoreRequest {
        EngineCoreRequest {
            prompt_token_ids: Some(prompt_token_ids.into()),
            ..EngineCoreRequest::default()
        }
    }

    fn lora_request(lora_name: &str, lora_path: &str) -> LoraRequest {
        LoraRequest {
            lora_name: lora_name.to_string(),
            lora_int_id: 1,
            lora_path: lora_path.to_string(),
            base_model_name: None,
            load_inplace: false,
            is_3d_lora_weight: false,
        }
    }

    /// Prompt block hashes from the Python engine, kept current by
    /// `tests/v1/core/test_prompt_block_hash_vectors.py` in the repo root, which
    /// fails if the engine's hashing changes.
    const PYTHON_VECTORS: &str = include_str!("tests/prompt_block_hash_vectors.json");

    #[derive(Deserialize)]
    struct Vectors {
        none_hashes: HashMap<String, String>,
        cases: Vec<VectorCase>,
    }

    #[derive(Deserialize)]
    struct VectorCase {
        name: String,
        hash_algo: String,
        block_size: u64,
        num_lookahead_tokens: u64,
        lora: Option<VectorLora>,
        cache_salt: Option<String>,
        prompt_token_ids: Vec<u32>,
        block_hashes: Vec<String>,
    }

    #[derive(Deserialize)]
    struct VectorLora {
        name: String,
        path: String,
    }

    /// Plain, LoRA, cache-salt and lookahead requests at several block sizes,
    /// against `Request.block_hashes` from the real `get_request_block_hasher`
    /// with `sha256` and `sha256_cbor`.
    #[test]
    fn prompt_block_hashes_match_python_engine() {
        let vectors: Vectors = serde_json::from_str(PYTHON_VECTORS).unwrap();
        // The vectors chain from the engine's default-seed `NONE_HASH`.
        assert_eq!(vectors.none_hashes["sha256"], SHA256_NONE_HASH);
        assert_eq!(vectors.none_hashes["sha256_cbor"], SHA256_CBOR_NONE_HASH);
        assert!(!vectors.cases.is_empty());
        for case in vectors.cases {
            let request = EngineCoreRequest {
                lora_request: case.lora.map(|lora| lora_request(&lora.name, &lora.path)),
                cache_salt: case.cache_salt,
                ..request(case.prompt_token_ids)
            };
            let hashes = hasher(&case.hash_algo, case.block_size, case.num_lookahead_tokens)
                .hash_request(&request)
                .unwrap_or_else(|| panic!("{} {}: not hashed", case.hash_algo, case.name));
            let hashes: Vec<_> = hashes.iter().map(|hash| hex::encode(&hash.0)).collect();
            assert_eq!(
                hashes, case.block_hashes,
                "{} {}",
                case.hash_algo, case.name
            );
        }
    }

    #[test]
    fn memo_matches_python_engine_vectors() {
        let vectors: Vectors = serde_json::from_str(PYTHON_VECTORS).unwrap();
        for case in vectors.cases {
            let request = EngineCoreRequest {
                lora_request: case.lora.map(|lora| lora_request(&lora.name, &lora.path)),
                cache_salt: case.cache_salt,
                ..request(case.prompt_token_ids)
            };
            let memo_hasher = hasher(&case.hash_algo, case.block_size, case.num_lookahead_tokens)
                .with_memo_capacity(1024);
            for round in 0..2 {
                let hashes = memo_hasher.hash_request(&request).unwrap();
                let hashes: Vec<_> = hashes.iter().map(|hash| hex::encode(&hash.0)).collect();
                assert_eq!(hashes, case.block_hashes, "{} {} round {round}", case.hash_algo, case.name);
            }
        }
    }

    #[test]
    fn memo_matches_plain_hashing_across_turns_and_evictions() {
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 150_000) as u32
        };
        for (algo, block_size, lookahead, capacity) in [
            ("sha256", 16, 0, 1024),
            ("sha256", 16, 1, 1024),
            ("sha256_cbor", 16, 1, 1024),
            ("sha256", 64, 1, 7),
            ("sha256", 16, 2, 3),
        ] {
            let plain = hasher(algo, block_size, lookahead);
            let memo = hasher(algo, block_size, lookahead).with_memo_capacity(capacity);
            let mut conversations: Vec<Vec<u32>> = (0..4).map(|_| Vec::new()).collect();
            for turn in 0..40 {
                let conversation = &mut conversations[turn % 4];
                let grow = 1 + (next() as usize % 90);
                conversation.extend((0..grow).map(|_| next()));

                if turn % 7 == 3 && conversation.len() > 5 {
                    let at = next() as usize % conversation.len();
                    conversation[at] = next();
                }
                for prompt in [conversation.clone(), conversation[..conversation.len() / 2].to_vec()] {
                    let request = request(prompt);
                    assert_eq!(
                        memo.hash_request(&request),
                        plain.hash_request(&request),
                        "{algo} bs {block_size} la {lookahead} cap {capacity} turn {turn}"
                    );
                }
            }
        }
    }

    #[test]
    fn fast_hash_matches_plain_hashing() {
        let vectors: Vectors = serde_json::from_str(PYTHON_VECTORS).unwrap();
        for case in vectors.cases {
            let request = EngineCoreRequest {
                lora_request: case.lora.map(|lora| lora_request(&lora.name, &lora.path)),
                cache_salt: case.cache_salt,
                ..request(case.prompt_token_ids)
            };
            for memo in [0, 1024] {
                let hw = hasher(&case.hash_algo, case.block_size, case.num_lookahead_tokens)
                    .with_fast_hash(true)
                    .with_memo_capacity(memo);
                let hashes = hw.hash_request(&request).unwrap();
                let hashes: Vec<_> = hashes.iter().map(|hash| hex::encode(&hash.0)).collect();
                assert_eq!(hashes, case.block_hashes, "{} {} memo {memo}", case.hash_algo, case.name);
            }
        }
        let mut seed = 0x1234_5678_9abc_def1_u64;
        let tokens: Vec<u32> = (0..20_000)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed % 248_000) as u32
            })
            .collect();
        for (algo, block_size, lookahead) in [("sha256", 640, 1), ("sha256_cbor", 640, 1), ("sha256", 16, 0)] {
            let plain = hasher(algo, block_size, lookahead);
            let hw = hasher(algo, block_size, lookahead).with_fast_hash(true).with_memo_capacity(4096);
            for len in [0, 641, 6_401, 12_345, 20_000] {
                let request = request(tokens[..len].to_vec());
                assert_eq!(hw.hash_request(&request), plain.hash_request(&request), "{algo} {len}");
                assert_eq!(hw.hash_request(&request), plain.hash_request(&request), "{algo} {len} again");
            }
        }
    }

    #[test]
    fn hash_timing_72k_tokens() {
        let mut seed = 0x5eed_0072_0000_0001_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 248_000) as u32
        };
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let hw = hasher("sha256", 640, 1).with_fast_hash(true).with_memo_capacity(65_536);
        let (mut cold, mut cached) = (Vec::new(), Vec::new());
        for _ in 0..21 {
            let request = request((0..72_000).map(|_| next()).collect());
            let t = std::time::Instant::now();
            let n = hw.hash_request(&request).unwrap().len();
            cold.push(t.elapsed().as_secs_f64() * 1e6);
            let t = std::time::Instant::now();
            assert_eq!(hw.hash_request(&request).unwrap().len(), n);
            cached.push(t.elapsed().as_secs_f64() * 1e6);
        }
        let tokens: Vec<u32> = (0..72_000).map(|_| next()).collect();
        let parent = vec![7u8; 32];
        let mut key = Vec::new();
        let (mut encode, mut digest) = (Vec::new(), Vec::new());
        for _ in 0..21 {
            let t = std::time::Instant::now();
            let mut bytes = 0;
            for block in tokens.chunks_exact(640) {
                key.clear();
                encode_pickle_key(&mut key, &parent, block, &ExtraKey::Tuple(vec![ExtraKey::None, ExtraKey::Int(5)]), true)
                    .unwrap();
                bytes += key.len();
            }
            encode.push(t.elapsed().as_secs_f64() * 1e6);
            let t = std::time::Instant::now();
            for _ in 0..tokens.len() / 640 {
                std::hint::black_box(crate::sha256_hw::digest(std::hint::black_box(&key)));
            }
            digest.push(t.elapsed().as_secs_f64() * 1e6);
            assert!(bytes > 0);
        }
        println!(
            "R6F_HASH_TIMING blocks=112 key_bytes={} cold_us={:.1} cached_us={:.1} encode_us={:.1} digest_us={:.1} hw={}",
            key.len(),
            median(cold),
            median(cached),
            median(encode),
            median(digest),
            crate::sha256_hw::hw_available()
        );
    }

    #[test]
    fn chunked_encoders_match_per_token_encoders() {
        let mut seed = 0x0bad_5eed_1234_5678_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let edges = [0, 1, 23, 24, 255, 256, 65_535, 65_536, 0x7fff_ffff, 0x8000_0000, u32::MAX];
        for len in [0, 1, 63, 64, 65, 127, 128, 640, 1000] {
            for round in 0..20 {
                let tokens: Vec<u32> = (0..len)
                    .map(|i| match (round + i) % 5 {
                        0 => edges[next() as usize % edges.len()],
                        1 => (next() % 256) as u32,
                        2 => (next() % 65_536) as u32,
                        3 => (next() % 0x8000_0000) as u32,
                        _ => (next() % 248_000) as u32,
                    })
                    .collect();
                let mut plain = Vec::new();
                let plain_ok = tokens.iter().try_for_each(|&t| write_pickle_int(&mut plain, t));
                let mut chunked = Vec::new();
                let chunked_ok = write_pickle_ints_chunked(&mut chunked, &tokens);
                assert_eq!(plain_ok, chunked_ok, "pickle ok len {len} round {round}");
                if plain_ok.is_some() {
                    assert_eq!(plain, chunked, "pickle len {len} round {round}");
                }
                let mut plain = Vec::new();
                tokens.iter().for_each(|&t| write_cbor_head(&mut plain, 0x00, t.into()));
                let mut chunked = Vec::new();
                write_cbor_ints_chunked(&mut chunked, &tokens);
                assert_eq!(plain, chunked, "cbor len {len} round {round}");
            }
        }
    }

    #[test]
    fn memo_is_bypassed_for_lora_and_cache_salt() {
        let plain = hasher("sha256", 4, 0);
        let memo = hasher("sha256", 4, 0).with_memo_capacity(64);
        let tokens: Vec<u32> = (0..33).collect();
        let salted = EngineCoreRequest {
            cache_salt: Some("salt-1".to_string()),
            ..request(tokens.clone())
        };
        let lora = EngineCoreRequest {
            lora_request: Some(lora_request("adapter-x", "/path/x")),
            ..request(tokens.clone())
        };
        for request in [&salted, &lora, &request(tokens)] {
            assert_eq!(memo.hash_request(request), plain.hash_request(request));
            assert_eq!(memo.hash_request(request), plain.hash_request(request));
        }
    }

    #[test]
    fn prompt_without_a_full_block_has_no_hashes() {
        assert_eq!(
            hasher("sha256", 16, 0).hash_request(&request(vec![1; 15])),
            Some(vec![])
        );
        // The lookahead tokens of the only full block are missing.
        assert_eq!(
            hasher("sha256", 16, 2).hash_request(&request(vec![1; 17])),
            Some(vec![])
        );
    }

    #[test]
    fn token_id_beyond_i32_is_left_to_the_engine() {
        let tokens = vec![1, 0x8000_0000];
        assert_eq!(
            hasher("sha256", 2, 0).hash_request(&request(tokens.clone())),
            None
        );
        // CBOR encodes every u32 directly.
        assert!(hasher("sha256_cbor", 2, 0).hash_request(&request(tokens)).is_some());
    }

    #[test]
    fn key_longer_than_a_pickle_frame_is_left_to_the_engine() {
        let tokens = vec![70_000; 16 * 1024];
        assert_eq!(
            hasher("sha256", 16 * 1024, 0).hash_request(&request(tokens.clone())),
            None
        );
        assert!(hasher("sha256_cbor", 16 * 1024, 0).hash_request(&request(tokens)).is_some());
    }

    #[test]
    fn unsupported_configs_are_left_to_the_engine() {
        let config = |hash_algo: &str, hash_block_size| PrefixHashConfig {
            hash_algo: hash_algo.to_string(),
            hash_block_size,
            none_hash: BlockHash(vec![0; 32]),
            num_lookahead_tokens: 0,
        };
        assert!(PromptBlockHasher::new(&config("xxhash", 16)).is_none());
        assert!(PromptBlockHasher::new(&config("sha256", 0)).is_none());
    }

    #[test]
    fn unsupported_requests_are_left_to_the_engine() {
        let pickle = hasher("sha256", 2, 0);
        let base = request(vec![1, 2, 3, 4]);
        // Python adds no cache-salt key for an empty salt.
        let empty_salt = EngineCoreRequest {
            cache_salt: Some(String::new()),
            ..base.clone()
        };
        assert_eq!(pickle.hash_request(&empty_salt), pickle.hash_request(&base));
        let mixed = EngineCoreRequest {
            prompt_is_token_ids: Some(vec![true; 4]),
            ..base.clone()
        };
        assert_eq!(pickle.hash_request(&mixed), None);
        // Pickle might write these strings as references to an earlier object:
        // repeated shared strings, or one that could be a key literal.
        let lora = |lora_name: &str, lora_path: &str, cache_salt: Option<&str>| EngineCoreRequest {
            lora_request: Some(lora_request(lora_name, lora_path)),
            cache_salt: cache_salt.map(str::to_string),
            ..base.clone()
        };
        for request in [
            lora("a", "a", None),
            lora("", "", None),
            lora("x", "/p", Some("x")),
            lora("lora", "/p", None),
            lora("adapter", "/p", Some("cache_salt")),
        ] {
            assert_eq!(pickle.hash_request(&request), None, "{request:?}");
        }
        // Equal strings that CPython doesn't share are distinct objects.
        assert!(pickle.hash_request(&lora("adapter", "/p", Some("adapter"))).is_some());
        assert!(pickle.hash_request(&lora("a", "b", None)).is_some());
        // CBOR has no memo.
        let cbor = hasher("sha256_cbor", 2, 0);
        assert!(cbor.hash_request(&lora("a", "a", None)).is_some());
    }
}
