// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Lock-free POSIX SHM early-verify token ring + 1-byte atomic wake flag
//! between C++/Python `EngineCore` (producer) and Rust `vllm-rs` (consumer).
//!
//! Mirrors `extensions/q36_ops/csrc/host-runtime/early_shm.h` bit-for-bit.

use std::collections::HashMap;
use std::ffi::CString;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::thread::JoinHandle;
use std::time::{SystemTime, UNIX_EPOCH};

use tracing::{debug, info, warn};

use crate::EngineId;
use crate::client::imp::ClientInner;
use crate::protocol::handshake::EarlyVerifyShmConfig;
use crate::transport::ConnectedEngine;

const EARLY_SHM_MAGIC: u32 = 0x5633_3645;
const EARLY_SHM_VERSION: u32 = 1;
const EARLY_SHM_RING_CAP: u32 = 4096;
const EARLY_SHM_MAX_TOKENS: usize = 8;
const EARLY_SHM_MAX_REQ_ID: usize = 136;

#[repr(C, align(64))]
struct EarlyShmWakeLine {
    wake_flag: AtomicU8,
    closed_flag: AtomicU8,
    _pad: [u8; 62],
}

#[repr(C, align(64))]
struct EarlyShmRingHeader {
    magic: u32,
    version: u32,
    capacity: u32,
    engine_index: u32,
    tail: AtomicU32,
    dropped: AtomicU32,
    _pad: [u32; 10],
}

#[repr(C, align(64))]
struct EarlyShmConsumerHeader {
    head: AtomicU32,
    _pad: [u32; 15],
}

#[repr(C, align(64))]
struct EarlyShmEntry {
    seq: u32,
    gen_offset: u32,
    req_id_len: u16,
    num_tokens: u8,
    flags: u8,
    token_ids: [i32; EARLY_SHM_MAX_TOKENS],
    pad_align: u32,
    timestamp: f64,
    req_id: [u8; EARLY_SHM_MAX_REQ_ID],
}

#[repr(C)]
struct EarlyShmRegion {
    wake: EarlyShmWakeLine,
    prod: EarlyShmRingHeader,
    cons: EarlyShmConsumerHeader,
    entries: [EarlyShmEntry; EARLY_SHM_RING_CAP as usize],
}

const _: () = {
    assert!(std::mem::size_of::<EarlyShmWakeLine>() == 64);
    assert!(std::mem::size_of::<EarlyShmRingHeader>() == 64);
    assert!(std::mem::size_of::<EarlyShmConsumerHeader>() == 64);
    assert!(std::mem::size_of::<EarlyShmEntry>() == 192);
    assert!(std::mem::offset_of!(EarlyShmRegion, prod) == 64);
    assert!(std::mem::offset_of!(EarlyShmRegion, cons) == 128);
    assert!(std::mem::offset_of!(EarlyShmRegion, entries) == 192);
    assert!(std::mem::offset_of!(EarlyShmEntry, token_ids) == 12);
    assert!(std::mem::offset_of!(EarlyShmEntry, timestamp) == 48);
    assert!(std::mem::offset_of!(EarlyShmEntry, req_id) == 56);
};

#[cfg(target_os = "linux")]
fn futex_wait_timeout(addr: &AtomicU32, expected: u32, timeout_ms: i64) {
    let ts = libc::timespec {
        tv_sec: timeout_ms / 1000,
        tv_nsec: (timeout_ms % 1000) * 1_000_000,
    };

    unsafe {
        libc::syscall(
            libc::SYS_futex,
            addr as *const AtomicU32 as *const u32,
            libc::FUTEX_WAIT,
            expected,
            &ts as *const libc::timespec,
            std::ptr::null::<u32>(),
            0u32,
        );
    }
}

#[cfg(not(target_os = "linux"))]
fn futex_wait_timeout(_addr: &AtomicU32, _expected: u32, timeout_ms: i64) {
    std::thread::sleep(std::time::Duration::from_millis(timeout_ms.max(1) as u64));
}

struct MappedShm {
    ptr: *mut EarlyShmRegion,
    len: usize,
}

unsafe impl Send for MappedShm {}
unsafe impl Sync for MappedShm {}

impl MappedShm {
    fn open(cfg: &EarlyVerifyShmConfig) -> Option<Self> {
        if cfg.version != EARLY_SHM_VERSION
            || cfg.ring_capacity != EARLY_SHM_RING_CAP
            || cfg.entry_size != std::mem::size_of::<EarlyShmEntry>() as u32
        {
            warn!(
                shm = %cfg.shm_name,
                version = cfg.version,
                cap = cfg.ring_capacity,
                entry = cfg.entry_size,
                "early-verify SHM ABI mismatch; falling back to ZMQ"
            );
            return None;
        }
        let cname = CString::new(cfg.shm_name.as_str()).ok()?;
        let len = std::mem::size_of::<EarlyShmRegion>();
        unsafe {
            let fd = libc::shm_open(cname.as_ptr(), libc::O_RDWR, 0);
            if fd < 0 {
                warn!(
                    shm = %cfg.shm_name,
                    errno = std::io::Error::last_os_error().raw_os_error(),
                    "failed to open early-verify SHM segment; falling back to ZMQ"
                );
                return None;
            }
            let ptr = libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            );
            libc::close(fd);
            if ptr == libc::MAP_FAILED {
                warn!(shm = %cfg.shm_name, "mmap failed for early-verify SHM; falling back to ZMQ");
                return None;
            }
            let region = ptr as *mut EarlyShmRegion;
            let prod = &(*region).prod;
            if prod.magic != EARLY_SHM_MAGIC
                || prod.version != EARLY_SHM_VERSION
                || prod.capacity != EARLY_SHM_RING_CAP
            {
                libc::munmap(ptr, len);
                warn!(shm = %cfg.shm_name, "invalid early-verify SHM header; falling back to ZMQ");
                return None;
            }
            Some(Self { ptr: region, len })
        }
    }

    #[inline]
    fn region(&self) -> &EarlyShmRegion {
        unsafe { &*self.ptr }
    }

    #[inline]
    pub fn signal_wake(&self) {
        self.region().wake.wake_flag.store(1, Ordering::Release);
    }
}

impl Drop for MappedShm {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}

pub(crate) struct EarlyTokenBatch {
    pub engine_index: u32,
    pub request_id: String,
    pub gen_offset: usize,
    pub token_ids: Vec<u32>,
    pub timestamp: f64,
}

pub(crate) struct EarlyWakeMap {
    engines: HashMap<EngineId, Arc<MappedShm>>,
}

impl EarlyWakeMap {
    #[inline]
    pub fn signal_wake(&self, engine_id: &EngineId) {
        if let Some(shm) = self.engines.get(engine_id) {
            shm.signal_wake();
        }
    }

    pub fn is_empty(&self) -> bool {
        self.engines.is_empty()
    }
}

pub(crate) struct EarlyShmConsumerPool {
    stop: Arc<AtomicBool>,
    threads: Vec<JoinHandle<()>>,
}

impl EarlyShmConsumerPool {
    pub fn attach(
        engines: &[ConnectedEngine],
        inner: Arc<ClientInner>,
    ) -> (EarlyWakeMap, Self) {
        let stop = Arc::new(AtomicBool::new(false));
        let mut wake_engines = HashMap::new();
        let mut threads = Vec::new();

        for engine in engines {
            let Some(cfg) = engine.ready_response.early_verify_shm.as_ref() else {
                continue;
            };
            let Some(mapped) = MappedShm::open(cfg) else {
                continue;
            };
            let mapped = Arc::new(mapped);
            wake_engines.insert(engine.engine_id.clone(), Arc::clone(&mapped));

            let engine_index = engine
                .engine_id
                .engine_index()
                .unwrap_or(cfg.engine_index);
            let stop_flag = Arc::clone(&stop);
            let inner_clone = Arc::clone(&inner);
            let shm_name = cfg.shm_name.clone();

            match std::thread::Builder::new()
                .name(format!("vllm-early-shm-{engine_index}"))
                .spawn(move || {
                    run_shm_consumer_loop(engine_index, mapped, stop_flag, inner_clone);
                }) {
                Ok(handle) => {
                    info!(
                        engine_index,
                        shm = %shm_name,
                        "attached lock-free early-verify SHM ring + atomic wake flag"
                    );
                    threads.push(handle);
                }
                Err(err) => {
                    warn!(engine_index, %err, "failed to spawn early-verify SHM consumer thread");
                }
            }
        }

        (EarlyWakeMap { engines: wake_engines }, Self { stop, threads })
    }
}

impl Drop for EarlyShmConsumerPool {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
    }
}

fn wall_timestamp_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn run_shm_consumer_loop(
    engine_index: u32,
    mapped: Arc<MappedShm>,
    stop: Arc<AtomicBool>,
    inner: Arc<ClientInner>,
) {
    let region = mapped.region();
    let mask = EARLY_SHM_RING_CAP - 1;
    let mut head = region.cons.head.load(Ordering::Relaxed);
    let mut batch: Vec<EarlyTokenBatch> = Vec::with_capacity(64);

    while !stop.load(Ordering::Acquire) {
        let tail = region.prod.tail.load(Ordering::Acquire);
        if head == tail {
            if region.wake.closed_flag.load(Ordering::Acquire) != 0 {
                debug!(engine_index, "early-verify SHM producer closed; exiting consumer thread");
                break;
            }
            let mut woke = false;
            for _ in 0..64 {
                std::hint::spin_loop();
                if region.prod.tail.load(Ordering::Acquire) != head {
                    woke = true;
                    break;
                }
            }
            if !woke {
                futex_wait_timeout(&region.prod.tail, head, 5);
            }
            continue;
        }

        batch.clear();
        let ts_fallback = wall_timestamp_secs();
        while head != tail {
            let slot = (head & mask) as usize;
            let entry = &region.entries[slot];
            let rlen = (entry.req_id_len as usize).min(EARLY_SHM_MAX_REQ_ID);
            let ntok = (entry.num_tokens as usize).min(EARLY_SHM_MAX_TOKENS);
            if rlen > 0 && ntok > 0 {
                if let Ok(req_id) = std::str::from_utf8(&entry.req_id[..rlen]) {
                    let mut token_ids = Vec::with_capacity(ntok);
                    for &t in &entry.token_ids[..ntok] {
                        if t >= 0 {
                            token_ids.push(t as u32);
                        }
                    }
                    if !token_ids.is_empty() {
                        batch.push(EarlyTokenBatch {
                            engine_index,
                            request_id: req_id.to_owned(),
                            gen_offset: entry.gen_offset as usize,
                            token_ids,
                            timestamp: ts_fallback,
                        });
                    }
                }
            }
            head = head.wrapping_add(1);
        }
        region.cons.head.store(head, Ordering::Release);

        if !batch.is_empty() {
            inner.send_early_token_batches(&mut batch);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn early_shm_abi_sizes_and_offsets() {
        assert_eq!(std::mem::size_of::<EarlyShmWakeLine>(), 64);
        assert_eq!(std::mem::size_of::<EarlyShmRingHeader>(), 64);
        assert_eq!(std::mem::size_of::<EarlyShmConsumerHeader>(), 64);
        assert_eq!(std::mem::size_of::<EarlyShmEntry>(), 192);
        assert_eq!(std::mem::offset_of!(EarlyShmRegion, prod), 64);
        assert_eq!(std::mem::offset_of!(EarlyShmRegion, cons), 128);
        assert_eq!(std::mem::offset_of!(EarlyShmRegion, entries), 192);
    }
}
