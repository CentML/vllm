# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

SERVING = dict(temperature=1.0, top_k=32, top_p=0.9, presence_penalty=1.0, repetition_penalty=1.0)

DECODE_COUNTS_SHORT = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128, 192)

DECODE_COUNTS_MAX_SEQS = (224, 256)

def decode_counts_short(max_reqs: int) -> tuple[int, ...]:

    from vllm.q36 import flags_dense_gemm as DG

    if not DG.WARMUP_MAX_SEQS:
        return DECODE_COUNTS_SHORT
    extra = [d for d in DECODE_COUNTS_MAX_SEQS if d < max_reqs] + [max_reqs - 1]
    return tuple(sorted(set(DECODE_COUNTS_SHORT) | {d for d in extra if d > DECODE_COUNTS_SHORT[-1]}))

def host_tier_only(core: Any) -> bool:

    from vllm.q36 import flags_dense_gemm as DG

    if not DG.WARMUP_MAX_SEQS:
        return False
    ktc = getattr(core.vllm_config, "kv_transfer_config", None)
    extra = getattr(ktc, "kv_connector_extra_config", None) or {}
    return bool(extra.get("q36_host_tier"))

DECODE_COUNTS_LONG = (1, 2, 4, 8, 16, 24, 32)
LONG_CTX = 40000
PREFILL_LEN = 6000
PREFILL_HIT_EXTRA = 700

PREFILL_SWEEP = tuple(sorted({int(24 * 1.12**i) for i in range(64)}))
SHORT_PROMPTS = (1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 64, 100)

def _tokens(seed: int, n: int) -> list[int]:
    return [(seed * 1000003 + i * 7919) % 90000 + 1000 for i in range(n)]

class _Warmup:
    def __init__(self, core: Any):
        self.core = core
        self.sched = core.scheduler
        cfg = core.vllm_config
        self.max_reqs = int(cfg.scheduler_config.max_num_seqs)
        self.max_len = int(cfg.model_config.max_model_len)

        self.vocab = int(cfg.model_config.get_vocab_size())
        self.n = 0
        self.steps = 0
        self.phase_times: list[tuple[str, float]] = []

    def params(self, max_tokens: int, *, seed: int | None = None, greedy: bool = False) -> Any:
        from vllm import SamplingParams

        if greedy:
            return SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
        return SamplingParams(**SERVING, seed=seed, max_tokens=max_tokens, ignore_eos=True)

    def add(self, prompt: list[int], params: Any) -> str:
        import numpy as np

        from vllm.v1.engine import EngineCoreRequest

        self.n += 1
        rid = f"_q36_warmup_{self.n}_"
        ids = np.asarray(prompt, dtype=np.int64)
        if ids.size and int(ids.max()) >= self.vocab:
            ids %= self.vocab
        ecr = EngineCoreRequest(
            request_id=rid,
            prompt_token_ids=ids.astype(np.int32),
            mm_features=None,
            sampling_params=params,
            pooling_params=None,
            arrival_time=time.time(),
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
        )
        req, _ = self.core.preprocess_add_request(ecr)
        self.core.add_request(req)
        return rid

    def busy(self) -> bool:
        c = self.core
        return bool(self.sched.has_requests() or c.batch_queue or getattr(c, "deferred_step", None))

    def step(self) -> None:
        c = self.core
        _outputs, executed = c.step_fn()
        c.post_step(executed)
        self.steps += 1

    def until(self, pred: Callable[[], bool], what: str, max_steps: int = 50000) -> None:
        for _ in range(max_steps):
            if pred():
                return
            if not self.busy():
                break
            self.step()
        if not pred():
            raise RuntimeError(f"q36 serving warm-up: {what} not reached after {self.steps} steps")

    def decoding(self, ids: list[str], tokens: int = 2) -> Callable[[], bool]:
        reqs = self.sched.requests

        def pred() -> bool:
            return all(r in reqs and reqs[r].num_output_tokens >= tokens for r in ids)

        return pred

    def finished(self, ids: list[str]) -> Callable[[], bool]:
        reqs = self.sched.requests
        return lambda: not any(r in reqs for r in ids)

    def drain(self) -> None:
        self.until(lambda: not self.busy(), "drain")

    def run_to_end(self, ids: list[str], what: str) -> None:
        self.until(self.finished(ids), what)

    def abort(self, ids: list[str]) -> None:
        live = [r for r in ids if r in self.sched.requests]
        if live:
            self.core.abort_requests(live)
        self.drain()

    def smoke_like(self) -> None:

        s = 11
        for n, max_tokens, kw in (
            (1, 1, dict(seed=1234)),
            (1, 64, dict(seed=1234)),
            (2, 64, dict(seed=1234)),
            (1, 32, dict(greedy=True)),
            (2, 32, dict(greedy=True)),
            (1, 1, {}),
            (1, 1, dict(greedy=True)),
        ):
            ids = []
            for _ in range(n):
                s += 1
                ids.append(self.add(_tokens(s, 40 + s % 7), self.params(max_tokens, **kw)))
            self.run_to_end(ids, f"smoke-like {n}x{max_tokens} {kw}")

        for n_tok in SHORT_PROMPTS:
            s += 1
            a = self.add(_tokens(s, n_tok), self.params(4, seed=1234 if n_tok % 2 else None))
            self.run_to_end([a], f"{n_tok}-token prompt")

    def mixed(self, decoders: int, ctx: int, seed: int) -> None:

        decoders = min(decoders, self.max_reqs - 1)
        if decoders < 1:
            return
        if ctx + 2048 + 16 >= self.max_len or PREFILL_LEN + PREFILL_HIT_EXTRA + 8 >= self.max_len:
            return
        dec_params = self.params(2048, seed=None)
        shared = _tokens(seed, ctx) if ctx > 64 else []
        ids = []
        if shared:

            ids.append(self.add(shared + _tokens(seed + 1, 16), dec_params))
            self.until(self.decoding(ids), f"long context {ctx} prefilled")
        for i in range(len(ids), decoders):
            ids.append(self.add(shared + _tokens(seed + 2 + i, 48), dec_params))
        self.until(self.decoding(ids, 3), f"{decoders} decoders decoding")
        p1 = _tokens(seed + 5000, PREFILL_LEN)
        a = self.add(p1, self.params(2))
        self.run_to_end([a], f"prefill beside {decoders} decoders")
        b = self.add(p1 + _tokens(seed + 6000, PREFILL_HIT_EXTRA), self.params(2))
        self.run_to_end([b], f"prefix-hit prefill beside {decoders} decoders")
        self.abort(ids)

    def prefill_sweep(self, seed: int) -> None:

        budget = int(self.core.vllm_config.scheduler_config.max_num_batched_tokens)
        for i, n in enumerate(PREFILL_SWEEP):
            n = min(n, budget - 64, self.max_len - 16)
            if n < 8:
                continue
            a = self.add(_tokens(seed + i, n), self.params(2))
            self.run_to_end([a], f"prefill of {n} tokens")

    def run(self) -> None:
        t = time.perf_counter()
        self.smoke_like()
        self.phase_times.append(("smoke-like", time.perf_counter() - t))
        t = time.perf_counter()
        self.prefill_sweep(50000)
        self.phase_times.append(("prefill sweep", time.perf_counter() - t))
        t = time.perf_counter()
        seed = 100000
        for d in decode_counts_short(self.max_reqs):
            seed += 10000
            self.mixed(d, 48, seed)
        self.phase_times.append(("mixed, short contexts", time.perf_counter() - t))
        t = time.perf_counter()
        for d in DECODE_COUNTS_LONG:
            seed += 10000
            self.mixed(d, LONG_CTX, seed)
        self.phase_times.append(("mixed, long contexts", time.perf_counter() - t))
        self.drain()

def maybe_run(core: Any) -> None:

    from vllm.q36 import flags_decode_residuals as DR

    if not DR.SERVING_WARMUP:
        return
    cfg = core.vllm_config
    why = None
    if cfg.parallel_config.data_parallel_size > 1 or cfg.parallel_config.pipeline_parallel_size > 1:
        why = "data / pipeline parallel"
    elif core.is_pooling_model or core.is_mm_encoder_only:
        why = "not a generative model"
    elif core.scheduler.get_kv_connector() is not None and not host_tier_only(core):
        why = "KV connector"
    if why is not None:
        logger.warning("q36 serving warm-up skipped: %s", why)
        return
    t0 = time.perf_counter()
    mc = cfg.model_config
    geom = (
        mc.get_num_attention_heads(cfg.parallel_config),
        mc.get_num_kv_heads(cfg.parallel_config),
        mc.get_head_size(),
        str(cfg.cache_config.cache_dtype),
    )
    if geom[:3] == (16, 2, 256) and geom[3].startswith("fp8"):

        from vllm.q36.decode_residuals.trtllm_warm import warm_decode_variants

        core.collective_rpc(warm_decode_variants)
    from vllm.q36.decode_residuals.trtllm_warm import warm_bf16_gemms

    core.collective_rpc(warm_bf16_gemms)
    w = _Warmup(core)
    w.run()
    with_tier = core.scheduler.get_kv_connector() is not None
    ok = core.reset_prefix_cache(reset_connector=True) if with_tier else core.reset_prefix_cache()
    if core.collect_stats:
        core.scheduler.make_stats()
    logger.info(
        "q36 serving warm-up: %d requests, %d engine steps in %.1f s (%s); prefix cache reset: %s",
        w.n, w.steps, time.perf_counter() - t0, ", ".join(f"{p} {s:.1f} s" for p, s in w.phase_times), ok,
    )
    from vllm.q36 import flags_launch_graph as LG

    if LG.RESET_FAST_LAUNCH_GAP:
        from vllm.q36.launch_graph.launch_gap import reset_worker

        core.collective_rpc(reset_worker)
