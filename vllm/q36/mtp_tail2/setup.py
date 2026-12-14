# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from vllm.q36.flags_r5_mtp import setup_mode

_SPEC: Any = None
_PENDING: Pending | None = None
_SIDE: dict = {}
_STATS = {"armed": 0, "fused": 0, "flushed": 0, "side": 0}

@dataclass
class Pending:
    pu: dict
    pu_launch: Callable[[], Any]
    na: dict | None = None
    na_launch: Callable[[], Any] | None = None
    pub: dict | None = None
    pub_launch: Callable[[], Any] | None = None
    commit: Callable[[], Any] | None = None
    why: list = field(default_factory=list)

def register_spec(spec: Any) -> None:
    global _SPEC
    _SPEC = spec

def enabled() -> bool:
    return setup_mode() != 0

def stats() -> dict:
    return dict(_STATS)

def pending() -> Pending | None:
    return _PENDING

def _capturing() -> bool:
    try:
        from vllm.q36.launch_graph import whole_step

        return whole_step.is_capturing()
    except Exception:  # noqa: BLE001
        return False

def _spec_ready() -> bool:
    s = _SPEC
    if s is None or getattr(s, "pcp_manager", None) is not None:
        return False
    try:
        return bool(s._q36_begin())
    except Exception:  # noqa: BLE001
        return False

def arm_post_update(args: dict, launch: Callable[[], Any]) -> bool:

    global _PENDING
    if not enabled():
        return False
    if _LATE[0] is not None:
        _LATE[0] = None
        _STATS["late_dropped"] = _STATS.get("late_dropped", 0) + 1
    if _PENDING is not None:

        _PENDING = None
        _STATS["discarded"] = _STATS.get("discarded", 0) + 1
        _log_once("discard", "q36 r5 mtp-setup: dropped the kept work of a failed whole-step capture")
    if not _capturing() or not _spec_ready():
        return False
    if args["draft_tokens"] is not None or args["idx_mapping"].shape[0] == 0:
        return False
    for name in ("idx_mapping", "sampled_tokens", "num_sampled", "num_rejected", "query_start_loc"):
        t = args[name]
        if t is None or not t.is_cuda:
            return False
    _PENDING = Pending(pu=args, pu_launch=launch)
    _STATS["armed"] += 1
    return True

def defer_num_accepted(idx_mapping: torch.Tensor, num_sampled: torch.Tensor, num_accepted: torch.Tensor,
                       launch: Callable[[], Any]) -> bool:

    p = _PENDING
    if p is None or p.na is not None or p.pub is not None:
        return False
    if not (
        isinstance(num_sampled, torch.Tensor)
        and num_sampled.data_ptr() == p.pu["num_sampled"].data_ptr()
        and idx_mapping.shape[0] == p.pu["idx_mapping"].shape[0]
        and num_accepted.dtype == torch.int32
        and num_accepted.is_contiguous()
    ):
        return False
    p.na = dict(idx=idx_mapping, num_accepted=num_accepted)
    p.na_launch = launch
    return True

def defer_publish(args: dict, launch: Callable[[], Any], commit: Callable[[], Any] | None) -> bool:

    p = _PENDING
    if p is None:
        return False
    ok = (
        p.pub is None
        and args["num_sampled"] is not None
        and args["rows"] == p.pu["idx_mapping"].shape[0]
        and (args["block"] == 0 or args["num_computed"].data_ptr() == p.pu["num_computed_tokens"].data_ptr())
    )
    if not ok:
        flush()
        return False
    p.pub = args
    p.pub_launch = launch
    p.commit = commit
    return True

def _log_once(key: str, msg: str, *args) -> None:
    if _STATS.get("log_" + key):
        return
    _STATS["log_" + key] = 1
    from vllm.logger import init_logger

    init_logger(__name__).info(msg, *args)

def flush() -> None:

    global _PENDING
    p, _PENDING = _PENDING, None
    if p is None:
        return
    _STATS["flushed"] += 1
    _log_once("flush", "q36 r5 mtp-setup: kept post-verify work launched in the stock order (first time; stats %s)",
              _STATS)
    p.pu_launch()
    if p.na_launch is not None:
        p.na_launch()
    if p.pub_launch is not None:
        p.pub_launch()
    if p.commit is not None:
        p.commit()

def take() -> Pending | None:

    global _PENDING
    p, _PENDING = _PENDING, None
    return p

def after_fused(p: Pending) -> None:

    _STATS["fused"] += 1
    _log_once("fused", "q36 r5 mtp-setup: post-update + GDN publish + begin as one launch (mode %d, commit %s)",
              setup_mode(), "none" if p.commit is None else ("side branch" if setup_mode() == 1 else "in chain"))
    if p.commit is None:
        return
    if setup_mode() == 1 and torch.cuda.is_current_stream_capturing():
        cur = torch.cuda.current_stream()
        side = _SIDE.get("stream")
        if side is None:
            side = _SIDE["stream"] = torch.cuda.Stream(device=cur.device)
        fork = torch.cuda.Event()
        fork.record(cur)
        side.wait_event(fork)
        if _commit_late():

            _LATE[0] = (side, p.commit)
            from vllm.q36.decode_step import mtp_prep as _mp

            _mp._AFTER[0] = late_commit
            _STATS["late"] = _STATS.get("late", 0) + 1
            return
        with torch.cuda.stream(side):
            p.commit()
        done = torch.cuda.Event()
        done.record(side)
        _SIDE.setdefault("joins", []).append(done)
        _STATS["side"] += 1
    else:
        p.commit()

_LATE: list = [None]

def _commit_late() -> bool:
    from vllm.q36.flags_r6_mtp import R6_MTP_COMMIT_LATE

    return bool(R6_MTP_COMMIT_LATE)

def late_commit() -> None:

    item = _LATE[0]
    if item is None:
        return
    _LATE[0] = None
    from vllm.q36.decode_step import mtp_prep as _mp

    _mp._AFTER[0] = None
    if not torch.cuda.is_current_stream_capturing():

        _STATS["late_dropped"] = _STATS.get("late_dropped", 0) + 1
        return
    side, commit = item
    with torch.cuda.stream(side):
        commit()
    done = torch.cuda.Event()
    done.record(side)
    _SIDE.setdefault("joins", []).append(done)
    _STATS["side"] += 1

def join() -> None:

    global _PENDING
    late_commit()
    if _PENDING is not None:
        _PENDING = None
        raise RuntimeError("q36 r5 mtp-setup: propose ended with a kept post-update not launched")
    joins = _SIDE.get("joins")
    if not joins:
        return
    cur = torch.cuda.current_stream()
    for ev in joins:
        cur.wait_event(ev)
    joins.clear()
