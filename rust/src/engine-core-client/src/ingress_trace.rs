// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use parking_lot::Mutex;

pub const INGRESS_TRACE_DIR_ENV: &str = "VLLM_RS_INGRESS_TRACE_DIR";

const UNKNOWN: u8 = 0;
const OFF: u8 = 1;
const ON: u8 = 2;

static STATE: AtomicU8 = AtomicU8::new(UNKNOWN);
static BUFFER: OnceLock<Mutex<String>> = OnceLock::new();

#[inline]
pub fn enabled() -> bool {
    match STATE.load(Ordering::Relaxed) {
        ON => true,
        OFF => false,
        _ => init(),
    }
}

#[cold]
fn init() -> bool {
    static INIT: OnceLock<bool> = OnceLock::new();
    let on = *INIT.get_or_init(|| {
        let Some(dir) = std::env::var_os(INGRESS_TRACE_DIR_ENV).filter(|d| !d.is_empty()) else {
            return false;
        };
        let dir = std::path::PathBuf::from(dir);
        if std::fs::create_dir_all(&dir).is_err() {
            return false;
        }
        let path = dir.join(format!("rs-{}.csv", std::process::id()));
        let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(&path) else {
            return false;
        };
        let _ = file.write_all(b"rid,stage,unix_us\n");
        BUFFER.get_or_init(|| Mutex::new(String::with_capacity(1 << 16)));
        let spawned = std::thread::Builder::new()
            .name("vllm-ingress-trace".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(Duration::from_millis(200));
                    let chunk = {
                        let mut buffer = BUFFER.get().expect("set before spawn").lock();
                        if buffer.is_empty() {
                            continue;
                        }
                        std::mem::replace(&mut *buffer, String::with_capacity(1 << 16))
                    };
                    let _ = file.write_all(chunk.as_bytes());
                }
            })
            .is_ok();
        spawned
    });
    STATE.store(if on { ON } else { OFF }, Ordering::Relaxed);
    on
}

#[inline]
pub fn now_us() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_micros() as u64).unwrap_or(0)
}

#[inline]
pub fn record_at(request_id: &str, stage: &str, unix_us: u64) {
    if !enabled() {
        return;
    }
    if let Some(buffer) = BUFFER.get() {
        let mut buffer = buffer.lock();
        let _ = writeln!(buffer, "{request_id},{stage},{unix_us}");
    }
}

#[inline]
pub fn record(request_id: &str, stage: &str) {
    if enabled() {
        record_at(request_id, stage, now_us());
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct EarlyStamps {

    pub h2_us: u64,

    pub task_us: u64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DecodeStamps {

    pub dec0_us: u64,

    pub dec1_us: u64,
}
