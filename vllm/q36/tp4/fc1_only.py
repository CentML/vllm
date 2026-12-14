# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.q36.tp4 import comm

logger = init_logger(__name__)

_CU_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "tvm_ffi_utils.h"
#include "flashinfer/trtllm/batched_gemm/KernelRunner.h"
#include "flashinfer/trtllm/batched_gemm/trtllmGen_bmm_export/trtllm/gen/DtypeDecl.h"

namespace flashinfer {
namespace trtllm_cubin_loader {
std::string getCubin(const std::string& path, const std::string& /*sha256*/) {
  const char* root = std::getenv("Q36_FI_CUBIN_ROOT");
  std::string full = (root && *root) ? (std::string(root) + "/" + path) : path;
  std::ifstream f(full, std::ios::binary);
  if (!f) throw std::runtime_error("q36_tp4_fc1: cubin not found: " + full);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
}  // namespace trtllm_cubin_loader
}  // namespace flashinfer

namespace {
namespace btg = batchedGemm::trtllm::gen;
using Runner = tensorrt_llm::kernels::TrtllmGenBatchedGemmRunner;
using Opts = tensorrt_llm::kernels::TrtllmGenBatchedGemmRunnerOptions;

struct RunnerEntry {
  std::unique_ptr<Runner> runner;
  int32_t default_cfg = -1;
  int32_t sf_layout_b = 0;  // 0=Linear, 1=R8c4, 2=R128c4
};

RunnerEntry& get_runner(bool fp8_w, int32_t tile, int32_t t, int32_t inter, int32_t hidden, int32_t ne,
                        int32_t max_ctas) {
  static std::mutex mu;
  static std::unordered_map<int64_t, std::unique_ptr<RunnerEntry>> cache;
  const int64_t key = (int64_t(fp8_w) << 40) | (int64_t(tile) << 32) | (int64_t(inter) << 16) | int64_t(ne);
  std::lock_guard<std::mutex> g(mu);
  auto it = cache.find(key);
  if (it != cache.end()) return *it->second;

  Opts o{};
  o.dtypeA = fp8_w ? btg::Dtype::MxE4m3 : btg::Dtype::MxE2m1;
  o.dtypeB = btg::Dtype::MxE4m3;
  o.dtypeC = btg::Dtype::MxE4m3;
  o.actType = tensorrt_llm::kernels::ActType::SwiGlu;
  o.fusedAct = true;
  o.routeAct = true;
  o.staticBatch = false;
  o.transposeMmaOutput = true;
  o.tileSize = tile;
  o.epilogueTileM = 128;
  o.useShuffledMatrix = true;

  auto e = std::make_unique<RunnerEntry>();
  e->runner = std::make_unique<Runner>(o);
  std::vector<int32_t> empty;
  e->default_cfg =
      static_cast<int32_t>(e->runner->getDefaultValidConfigIndex(t, 2 * inter, hidden, empty, t, ne, max_ctas));
  auto lay = e->runner->getSfLayoutB(e->default_cfg);
  e->sf_layout_b = (lay == btg::SfLayout::R8c4) ? 1 : (lay == btg::SfLayout::R128c4 ? 2 : 0);
  auto* ptr = e.get();
  cache.emplace(key, std::move(e));
  return *ptr;
}

int64_t fc1_sf_layout(bool fp8_w, int64_t tile, int64_t t, int64_t inter, int64_t hidden, int64_t ne,
                      int64_t max_ctas) {
  auto& e = get_runner(fp8_w, int32_t(tile), int32_t(t), int32_t(inter), int32_t(hidden), int32_t(ne),
                       int32_t(max_ctas));
  return e.sf_layout_b;
}

void fc1_run(bool fp8_w, int64_t tile, int64_t t, int64_t inter, int64_t hidden, int64_t ne, int64_t max_ctas,
             tvm::ffi::TensorView xq, tvm::ffi::TensorView xsf, tvm::ffi::TensorView w13, tvm::ffi::TensorView w13_sf,
             tvm::ffi::TensorView g1, tvm::ffi::TensorView g1_sf, tvm::ffi::TensorView perm2tok,
             tvm::ffi::TensorView total_padded, tvm::ffi::TensorView cta_batch, tvm::ffi::TensorView cta_limit,
             tvm::ffi::TensorView non_exiting, tvm::ffi::TensorView workspace, int64_t stream_ptr, int64_t device,
             bool pdl) {
  auto& e = get_runner(fp8_w, int32_t(tile), int32_t(t), int32_t(inter), int32_t(hidden), int32_t(ne),
                       int32_t(max_ctas));
  CUstream stream = reinterpret_cast<CUstream>(stream_ptr);
  std::vector<int32_t> empty;
  e.runner->run(int32_t(t), int32_t(2 * inter), int32_t(hidden), empty, int32_t(t), int32_t(ne), int32_t(max_ctas),
                xq.data_ptr(), xsf.data_ptr(), w13.data_ptr(), w13_sf.data_ptr(),
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                g1.data_ptr(), g1_sf.data_ptr(),
                static_cast<const int32_t*>(perm2tok.data_ptr()),
                static_cast<const int32_t*>(total_padded.data_ptr()),
                static_cast<const int32_t*>(cta_batch.data_ptr()),
                static_cast<const int32_t*>(cta_limit.data_ptr()),
                static_cast<const int32_t*>(non_exiting.data_ptr()),
                nullptr, workspace.data_ptr(), stream, int(device), e.default_cfg, pdl);
}
}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(fc1_sf_layout, fc1_sf_layout);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fc1_run, fc1_run);
"""

_MOD: Any = None

@functools.cache
def ensure_fc1() -> bool:
    global _MOD
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import gen_jit_spec
    from flashinfer.jit.fused_moe import trtllm_gen_fused_moe_build_inputs

    try:
        import flashinfer_cubin

        os.environ.setdefault("Q36_FI_CUBIN_ROOT", str(Path(flashinfer_cubin.__file__).parent / "cubins"))
        sources, cflags, include_paths = trtllm_gen_fused_moe_build_inputs(
            "q36_tp4_fc1_sm107_v2", enable_rubin=True
        )
        bmm_srcs = [
            s for s in sources
            if not any(x in Path(s).name for x in ("binding", "routing", "moe_runner", "moe_dev", "moe_kernel"))
        ]

        for s in sources:
            if s not in bmm_srcs:
                try:
                    if "trtllm_cubin_loader" in Path(s).read_text(errors="ignore") and "getCubin(" in Path(s).read_text(errors="ignore"):
                        bmm_srcs.append(s)
                except OSError:
                    pass

        if not any("cubin" in Path(s).name.lower() for s in bmm_srcs):
            for p in jit_env.FLASHINFER_CSRC_DIR.rglob("*.c*"):
                if p.suffix in (".cu", ".cpp", ".cc") and "cubin_loader" in p.name:
                    bmm_srcs.append(p)
        assert bmm_srcs, f"no batched_gemm runner in {sources}"
        gen_dir = Path(os.environ.get("FLASHINFER_WORKSPACE_BASE", str(jit_env.FLASHINFER_WORKSPACE_DIR))) / "q36_tp4_fc1"
        gen_dir.mkdir(parents=True, exist_ok=True)
        cu_path = gen_dir / "q36_tp4_fc1_only.cu"
        if not cu_path.exists() or cu_path.read_text() != _CU_SRC:
            cu_path.write_text(_CU_SRC)
        spec = gen_jit_spec(
            "q36_tp4_fc1_sm107_v2",
            bmm_srcs + [cu_path],
            extra_cuda_cflags=cflags,
            extra_include_paths=include_paths,
        )
        _MOD = spec.build_and_load()

        lay = int(_MOD.fc1_sf_layout(False, 8, 6, 128, 2048, 257, 48))
        logger.info("q36 TP4 FC1-only trtllm-gen runner ready for 4-in-1 fc2_push.cu (sf_layout=%d)", lay)
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("q36 TP4 FC1-only runner unavailable (%s); falling back to DABodyRunner + ar_moe_combine", e)
        return False

class Fc1Workspace:

    def __init__(self, max_tiles: int, inter: int, device: torch.device):
        self.max_tiles = max_tiles
        self.inter = inter
        rows = max_tiles * 8
        self.g1 = torch.empty((rows, inter), dtype=torch.uint8, device=device)
        sf_rows = ((rows + 127) // 128) * 128
        self.g1_sf = torch.empty((sf_rows * (inter // 32),), dtype=torch.uint8, device=device)
        self.ws = torch.empty((4 << 20), dtype=torch.uint8, device=device)

_WS_CACHE: dict[tuple[int, int, int], Fc1Workspace] = {}

_FC2_SMEM_MAX = 227 * 1024
_FC2_SMEM_HEAD = 2688

def fc2_push_smem(max_tiles: int, fp8: bool) -> int:
    row_bytes = 128 if fp8 else 64
    return (_FC2_SMEM_HEAD + ((max_tiles * 4 + 15) & ~15) + max_tiles * 16 * row_bytes + max_tiles * 4 * 64
            + max_tiles * 8 * 16 * 2)

def _tile_cap_ok(max_tiles: int, fp8: bool) -> bool:

    from vllm.q36 import flags_r5_c4 as F5

    if F5.R5_FC2_TILE_FIT.get():
        return fc2_push_smem(max_tiles, fp8) <= _FC2_SMEM_MAX
    return max_tiles <= (38 if fp8 else 49)

def run_fc1_for_push(
    w: Any,
    rb: Any,
    x_out: torch.Tensor,
    w_gate: torch.Tensor,
    t: int,
    top_k: int,
    pdl: bool,
):

    from vllm.q36.tp4.norm import Q36Fc2PushOut

    assert ensure_fc1() and _MOD is not None
    fp8 = w.quant == "mxfp8"
    ne = int(w.num_experts)
    inter = int(w.inter)
    hidden = int(w.hidden)
    max_tiles = min(t * top_k, ne - 1) + (t + 7) // 8
    if not _tile_cap_ok(max_tiles, fp8) or rb.tile != 8:
        return None
    dev = x_out.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    key = (dev_idx, max_tiles, inter)
    fws = _WS_CACHE.get(key)
    if fws is None:
        fws = Fc1Workspace(max_tiles, inter, dev)
        _WS_CACHE[key] = fws
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    _MOD.fc1_run(
        fp8, 8, t, inter, hidden, ne, max_tiles,
        rb.xq[:t].view(torch.uint8), rb.xsf.view(torch.uint8),
        w.w13.view(torch.uint8), w.w13_sf.view(torch.uint8),
        fws.g1, fws.g1_sf,
        rb.perm2tok, rb.total_padded, rb.cta_batch, rb.cta_limit, rb.non_exiting,
        fws.ws, stream_ptr, dev_idx, pdl,
    )
    return Q36Fc2PushOut(
        fp8=fp8, g1=fws.g1, g1_sf=fws.g1_sf, w2=w.w2, w2_sf=w.w2_sf,
        exp2perm=rb.exp2perm, expw=rb.expw, cta_batch=rb.cta_batch, non_exiting=rb.non_exiting,
        x=x_out, w_gate=w_gate, m=t, top_k=top_k, max_tiles=max_tiles, act_sf_layout=comm.SF_LINEAR,
    )
