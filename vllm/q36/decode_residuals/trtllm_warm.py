# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import itertools
import time

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

def warm_decode_variants(_worker=None, *, num_qo_heads: int = 16, num_kv_heads: int = 2, head_dim: int = 256,
                         page: int = 128, max_q: int = 6) -> dict:
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache

    from vllm.q36.attention_kv import fi_hooks, split_planner

    fi_hooks._install_sm_override()
    dev = torch.device("cuda", torch.cuda.current_device())
    fp8 = torch.float8_e4m3fn
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    group = num_qo_heads // num_kv_heads
    ws = torch.zeros(256 << 20, dtype=torch.uint8, device=dev)
    counter = torch.zeros(1 << 20, dtype=torch.uint8, device=dev)
    kv_len = 3 * page - 5
    t0 = time.perf_counter()
    launches = 0
    for n in (1, 8, 23, 48, 96, 192):
        npg = -(-kv_len // page)
        pool = torch.zeros(n * npg + 1, num_kv_heads, page, 2 * head_dim, dtype=fp8, device=dev)
        kv = pool.split(head_dim, dim=-1)
        bt = torch.arange(n * npg, dtype=torch.int32, device=dev).view(n, npg)
        seq = torch.full((n,), kv_len, dtype=torch.int32, device=dev)
        for q, varlen in itertools.product(range(1, max_q + 1), (False, True)):
            T = n * q
            query = torch.zeros(T, num_qo_heads, head_dim, dtype=fp8, device=dev)
            out = torch.empty(T, num_qo_heads, head_dim, dtype=torch.bfloat16, device=dev)
            cu = torch.arange(0, T + 1, q, dtype=torch.int32, device=dev) if varlen else None
            grid = split_planner.cdiv(q * group, split_planner.gen_tile_q(q, group)) * num_kv_heads * n

            for sm_count, max_seq in ((None, kv_len), (grid, 262144), (8 * grid, 262144), (40 * grid, 262144)):
                tile = split_planner.gen_tile_q(q, group)
                if sm_count is not None and (
                    sm_count > 40 * sms
                    or sm_count * tile * (4 * head_dim + 8) > ws.numel() - split_planner.WORKSPACE_HEADER_BYTES
                ):
                    continue
                fi_hooks.set_decode_sm_count(sm_count)
                try:
                    trtllm_batch_decode_with_kv_cache(
                        query=query, kv_cache=kv, workspace_buffer=ws, block_tables=bt, seq_lens=seq,
                        max_seq_len=max_seq, bmm1_scale=0.0625, bmm2_scale=1.0, out=out, kv_layout="HND",
                        backend="trtllm-gen", q_len_per_req=None if varlen else q, max_q_len=q if varlen else None,
                        cum_seq_lens_q=cu, multi_ctas_kv_counter_buffer=counter,
                    )
                    launches += 1
                finally:
                    fi_hooks.set_decode_sm_count(None)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    logger.info("q36 serving warm-up: %d trtllm-gen decode launches (q 1..%d, uniform / varlen, splits) in %.2f s",
                launches, max_q, dt)
    return {"launches": launches, "seconds": dt}

def _gemm_rows(n_out: int, max_rows: int) -> list[int]:

    if n_out > 32768:
        return list(range(1, min(1280, max_rows) + 1))
    return list(range(1, max_rows + 1))

def warm_bf16_gemms(worker) -> dict:

    import torch.nn.functional as F

    runner = worker.model_runner
    max_rows = int(runner.vllm_config.scheduler_config.max_num_batched_tokens)
    roots = [getattr(runner, "model", None), getattr(getattr(runner, "speculator", None), "model", None)]
    shapes: dict[tuple[int, int], torch.Tensor] = {}
    for root in roots:
        if root is None:
            continue
        for name, m in root.named_modules():
            w = getattr(m, "weight", None)
            qm = getattr(m, "quant_method", None)
            if (
                not isinstance(w, torch.Tensor)
                or w.dim() != 2
                or w.dtype != torch.bfloat16
                or not w.is_cuda
                or qm is None
                or not type(qm).__name__.startswith("Unquantized")
                or type(m).__name__ == "VocabParallelEmbedding"
            ):
                continue
            shapes.setdefault(tuple(w.shape), w)
    t0 = time.perf_counter()
    calls = 0
    for (n_out, k), w in sorted(shapes.items()):
        rows = _gemm_rows(n_out, max_rows)
        x = torch.zeros(rows[-1], k, dtype=torch.bfloat16, device=w.device)
        for m in rows:
            F.linear(x[:m], w)
            calls += 1
        torch.cuda.synchronize()
        del x
    dt = time.perf_counter() - t0
    logger.info("q36 serving warm-up: BF16 GEMM sweep over %d weight shapes %s, %d calls in %.2f s",
                len(shapes), sorted(shapes), calls, dt)
    return {"shapes": sorted(shapes), "calls": calls, "seconds": dt}
