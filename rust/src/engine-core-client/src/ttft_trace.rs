// SPDX-License-Identifier: Apache-2.0

use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::sync::LazyLock;

use parking_lot::Mutex;

struct TraceSink {
    writer: Mutex<BufWriter<std::fs::File>>,
    lines: std::sync::atomic::AtomicU64,
}

static SINK: LazyLock<Option<TraceSink>> = LazyLock::new(|| {
    let path = std::env::var("VLLM_TTFT_TRACE_FILE").ok()?;
    if path.is_empty() {
        return None;
    }
    let file = OpenOptions::new().create(true).append(true).open(&path).ok()?;
    Some(TraceSink {
        writer: Mutex::new(BufWriter::with_capacity(64 * 1024, file)),
        lines: std::sync::atomic::AtomicU64::new(0),
    })
});

fn sink() -> Option<&'static TraceSink> {
    SINK.as_ref()
}

#[inline]
pub fn enabled() -> bool {
    sink().is_some()
}

#[inline]
pub fn mono_secs() -> f64 {
    #[cfg(unix)]
    {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };

        unsafe {
            libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
        }
        ts.tv_sec as f64 + (ts.tv_nsec as f64) * 1e-9
    }
    #[cfg(not(unix))]
    {
        0.0
    }
}

#[inline]
pub fn mark(req_id: &str, stage: &'static str, extra: usize) {
    let Some(s) = sink() else {
        return;
    };
    let t = mono_secs();
    let mut w = s.writer.lock();
    let _ = writeln!(w, "{{\"rid\":\"{req_id}\",\"s\":\"{stage}\",\"t\":{t:.6},\"n\":{extra}}}");
    let count = s.lines.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if count.is_multiple_of(256) {
        let _ = w.flush();
    }
}
