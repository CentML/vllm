# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import os
import threading
from dataclasses import dataclass

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

SF_VEC = 32

MX107_TACTICS: tuple = (
    ((128, 64), (1, 1), False, 128),
    ((128, 64), (1, 1), True, 128),
    ((128, 64), (2, 1), True, 128),
    ((128, 128), (1, 1), False, 128),
    ((128, 128), (1, 1), True, 128),
    ((128, 128), (1, 2), False, 128),
    ((128, 128), (2, 1), True, 128),
    ((128, 192), (1, 1), False, 128),
    ((128, 192), (1, 1), True, 128),
    ((128, 192), (2, 1), True, 128),
    ((128, 256), (1, 1), False, 128),
    ((256, 64), (2, 1), False, 256),
    ((256, 64), (2, 1), True, 256),
    ((256, 64), (2, 2), False, 256),
    ((256, 64), (2, 2), True, 256),
    ((256, 64), (4, 1), True, 256),
    ((256, 128), (2, 1), False, 256),
    ((256, 128), (2, 1), True, 256),
    ((256, 128), (2, 2), False, 256),
    ((256, 192), (2, 1), False, 256),
    ((256, 192), (2, 1), True, 256),
    ((256, 192), (2, 2), False, 256),
    ((256, 192), (2, 2), True, 256),
    ((256, 256), (2, 1), False, 256),
    ((256, 256), (2, 1), True, 256),
    ((256, 256), (2, 2), False, 256),
    ((256, 256), (2, 2), True, 256),
    ((256, 256), (4, 1), False, 256),
    ((512, 64), (4, 1), True, 256),
    ((512, 192), (2, 1), False, 256),
    ((512, 192), (2, 1), True, 256),
)

CUTLASS_TILES = ("128x64x128", "128x256x128", "128x128x256", "128x256x256")
CUTLASS_CLUSTERS = ((1, 1), (1, 2), (2, 1), (2, 2), (1, 4), (2, 4), (4, 2), (4, 4))
CUTLASS_BEST_FIRST = (22, 20, 29, 4, 18)
CUTLASS_ORDER = CUTLASS_BEST_FIRST + tuple(i for i in range(32) if i not in CUTLASS_BEST_FIRST)

def cute_config_name(t) -> str:
    (tm, tn), (cm, cn), swap, inst_m = t
    return f"t{tm}x{tn}_c{cm}x{cn}_s{int(swap)}_i{inst_m}"

def _parse_cute_config(cfg: str):
    parts = cfg.split("_")
    tm, tn = (int(v) for v in parts[0][1:].split("x"))
    cm, cn = (int(v) for v in parts[1][1:].split("x"))
    swap = parts[2] == "s1"
    inst_m = int(parts[3][1:])
    cap = int(parts[4][3:]) if len(parts) > 4 and parts[4].startswith("cap") else 0
    return ((tm, tn), (cm, cn), swap, inst_m), cap

def cutlass_config_name(base: int) -> str:
    cm, cn = CUTLASS_CLUSTERS[base % 8]
    return f"{CUTLASS_TILES[base // 8]}_c{cm}x{cn}"

def _cdiv(a: int, b: int) -> int:
    return -(-a // b)

_lock = threading.Lock()

@functools.cache
def sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count

@functools.cache
def _hw_max_active_clusters(cluster_size: int) -> int:
    from flashinfer.cute_dsl.utils import get_max_active_clusters

    return int(get_max_active_clusters(cluster_size))

_WORKSPACE: dict[int, torch.Tensor] = {}
WORKSPACE_BYTES = 32 << 20

def workspace(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _WORKSPACE.get(idx)
    if ws is None:
        ws = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=device)
        _WORKSPACE[idx] = ws
    return ws

def _alpha(device: torch.device) -> torch.Tensor:
    from flashinfer.gemm.gemm_base import _prepare_alpha_for_launch

    return _prepare_alpha_for_launch(None, device)

@dataclass(frozen=True)
class Candidate:
    name: str

    @property
    def family(self) -> str:
        return self.name.split(":", 1)[0]

    def valid(self, m: int, n: int, k: int) -> bool:
        raise NotImplementedError

    def ctas(self, m: int, n: int, k: int) -> int | None:

        return None

    def prepare(self, device: torch.device) -> None:
        pass

    def run(self, xq: torch.Tensor, xsf: torch.Tensor, w_kn: torch.Tensor, wsf: torch.Tensor,
            out: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

@functools.cache
def _sm107_valid_set(n: int, k: int) -> frozenset:

    import cutlass
    from flashinfer.gemm.kernels.utils import _get_sm107_mxfp8_tactics

    return frozenset(tuple(t) for t in _get_sm107_mxfp8_tactics(128, n, k, cutlass.BFloat16))

_CUTE_FNS: dict[tuple, object] = {}

def _cute_key_files() -> tuple:
    from flashinfer.gemm import gemm_mm_fp4_cute_dsl
    from flashinfer.gemm.kernels import dense_blockscaled_gemm_sm100, epilogue_utils

    from vllm.q36.dense_gemm import sm107_kernel

    return (sm107_kernel.__file__, dense_blockscaled_gemm_sm100.__file__, epilogue_utils.__file__,
            gemm_mm_fp4_cute_dsl.__file__, __file__)

@dataclass(frozen=True)
class CuteSm107(Candidate):
    tactic: tuple = ()
    pdl: bool = True
    cap: int = 0

    @staticmethod
    def make(tactic, pdl: bool, cap: int = 0) -> CuteSm107:
        name = f"{'c7p' if pdl else 'c7n'}:{cute_config_name(tactic)}" + (f"_cap{cap}" if cap else "")
        return CuteSm107(name=name, tactic=tuple(tactic), pdl=pdl, cap=cap)

    @property
    def cluster_size(self) -> int:
        return self.tactic[1][0] * self.tactic[1][1]

    def max_active_clusters(self) -> int:
        hw = _hw_max_active_clusters(self.cluster_size)
        if self.cap:
            return max(1, min(hw, self.cap // self.cluster_size))
        return hw

    def valid(self, m: int, n: int, k: int) -> bool:
        if self.cap and self.cap < self.cluster_size:
            return False
        return m > 0 and self.tactic in _sm107_valid_set(n, k)

    def ctas(self, m: int, n: int, k: int) -> int:
        (tm, tn), (cm, cn), swap, inst_m = self.tactic
        km, kn = (n, m) if swap else (m, n)
        cta_m = tm // (2 if inst_m == 256 else 1)
        clusters = _cdiv(_cdiv(km, cta_m), cm) * _cdiv(_cdiv(kn, tn), cn)
        return min(clusters, self.max_active_clusters()) * self.cluster_size

    def _fn(self):
        key = (self.tactic, self.pdl, self.max_active_clusters(), torch.cuda.current_device())
        fn = _CUTE_FNS.get(key)
        if fn is None:
            with _lock:
                fn = _CUTE_FNS.get(key)
                if fn is None:
                    fn = self._compile(key[2])
                    _CUTE_FNS[key] = fn
        return fn

    def _compile(self, mac: int):
        import cutlass
        from flashinfer.gemm.gemm_mm_fp4_cute_dsl import _make_blockscaled_gemm_compile_fn
        from flashinfer.gemm.kernels.utils import _SM107_MXFP8_MMA_INST_SHAPE_K, _SM107_MXFP8_MMA_TILER_K

        from vllm.q36.dense_gemm.sm107_kernel import Sm107BlockScaledPersistentDenseGemmKernel as Kernel

        (tm, tn), cluster, swap, inst_m = self.tactic
        weight_operand = ("a" if swap else "b") if self.pdl else ""
        gemm = Kernel(SF_VEC, (inst_m, tn, _SM107_MXFP8_MMA_INST_SHAPE_K), (tm, tn, _SM107_MXFP8_MMA_TILER_K),
                      cluster, q36_pdl=self.pdl, q36_weight=weight_operand)
        compile_fn = _make_blockscaled_gemm_compile_fn(
            gemm, ab_cutlass_dtype=cutlass.Float8E4M3FN, sf_dtype=cutlass.Float8E8M0FNU,
            c_cutlass_dtype=cutlass.BFloat16, ab_assumed_align=16, swap_ab=swap, sf_m=1, sf_n=1, sf_k=1,
            batch_size=1, max_active_clusters=mac)
        if os.environ.get("VLLM_Q36_DENSE_NO_DISK_CACHE", "") not in ("", "0"):
            return compile_fn()
        try:
            from flashinfer.jit.cute_dsl_core import build_and_load_cute_dsl_kernel

            kname = f"q36mx107_{cute_config_name(self.tactic)}_pdl{int(self.pdl)}_mac{mac}_bf16"
            return build_and_load_cute_dsl_kernel("q36_dense_mxfp8_sm107", kname, compile_fn,
                                                  extra_key_files=_cute_key_files())
        except Exception as e:  # noqa: BLE001 - the disk cache is an optimization
            logger.warning_once("q36 dense-gemm: CuTe DSL disk cache unavailable (%s); compiling in process", e)
            return compile_fn()

    def prepare(self, device: torch.device) -> None:
        self._fn()
        _alpha(device)

    def run(self, xq, xsf, w_kn, wsf, out):
        m, k = xq.shape
        n = w_kn.shape[1]
        swap = self.tactic[2]
        if swap:
            ka, kb, asf, bsf, km, kn = w_kn.t(), xq, wsf, xsf, n, m
            launch_out = out.as_strided(out.shape, (1, out.shape[0]))
        else:
            ka, kb, asf, bsf, km, kn = xq, w_kn.t(), xsf, wsf, m, n
            launch_out = out
        self._fn()(ka, kb, launch_out, (km + 127) // 128, (kn + 127) // 128, (k // SF_VEC + 3) // 4,
                   asf.data_ptr(), bsf.data_ptr(), _alpha(out.device))
        return out

@functools.cache
def _cutlass_runner():
    from flashinfer.gemm.gemm_base import get_gemm_sm100_module_cutlass_mxfp8

    return get_gemm_sm100_module_cutlass_mxfp8().cutlass_mxfp8_gemm_runner()

@dataclass(frozen=True)
class Cutlass(Candidate):
    base: int = 0

    @staticmethod
    def make(base: int) -> Cutlass:
        return Cutlass(name=f"cl:{cutlass_config_name(base)}", base=base)

    @property
    def tactic(self) -> int:
        return CUTLASS_ORDER.index(self.base)

    def valid(self, m: int, n: int, k: int) -> bool:

        return m > 0 and n % 32 == 0 and k % 128 == 0

    def prepare(self, device: torch.device) -> None:
        _cutlass_runner()
        workspace(device)

    def run(self, xq, xsf, w_kn, wsf, out):
        _cutlass_runner().forward([xq, w_kn, xsf.view(torch.uint8), wsf.view(torch.uint8), out.dtype, out,
                                   workspace(out.device)], tactic=self.tactic)
        return out

def from_name(name: str) -> Candidate | None:
    fam, _, cfg = name.partition(":")
    try:
        if fam in ("c7p", "c7n"):
            tactic, cap = _parse_cute_config(cfg)
            return CuteSm107.make(tactic, fam == "c7p", cap)
        if fam == "cl":
            tile, cl = cfg.split("_c")
            cm, cn = (int(v) for v in cl.split("x"))
            return Cutlass.make(CUTLASS_TILES.index(tile) * 8 + CUTLASS_CLUSTERS.index((cm, cn)))
    except (ValueError, IndexError):
        return None
    return None

def cute_candidates(pdl: bool, cap: int = 0) -> list[CuteSm107]:
    return [CuteSm107.make(t, pdl, cap) for t in MX107_TACTICS]

def cutlass_candidates() -> list[Cutlass]:
    return [Cutlass.make(b) for b in CUTLASS_ORDER]

def heuristic_cute(m: int, n: int, k: int, pdl: bool, cap: int = 0) -> CuteSm107 | None:

    from flashinfer.gemm.kernels.utils import _select_sm107_mm_mxfp8_cute_dsl_tactic

    t = _select_sm107_mm_mxfp8_cute_dsl_tactic(m, n, k, sm_count(torch.cuda.current_device()))
    if t is None:
        return None
    (tm, tn), (cm, cn), swap, inst_m = t
    c = CuteSm107.make(((int(tm), int(tn)), (int(cm), int(cn)), bool(swap), int(inst_m)), pdl, cap)
    return c if c.valid(m, n, k) else None

def measure_ctas(fn) -> int | None:

    try:
        from vllm.q36.launch_graph import ops_loaded
        from vllm.q36.launch_graph.audit import graph_json

        if not ops_loaded():
            return None
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
            fn()
        torch.cuda.current_stream().wait_stream(s)
        best = 0
        stack = list(graph_json(g).get("nodes", []))
        while stack:
            node = stack.pop()
            stack.extend(node.get("child", {}).get("nodes", []) if isinstance(node.get("child"), dict) else [])
            grid = node.get("grid")
            if grid:
                best = max(best, int(grid[0]) * int(grid[1]) * int(grid[2]))
        del g
        return best or None
    except Exception as e:  # noqa: BLE001
        logger.debug("q36 dense-gemm: grid measurement failed: %s", e)
        return None
