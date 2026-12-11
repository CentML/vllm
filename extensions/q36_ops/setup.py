# SPDX-License-Identifier: Apache-2.0

import json
import os
import sys
import traceback
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension

HERE = Path(__file__).resolve().parent
CSRC = HERE / "csrc"
SHARED_INCLUDE = CSRC / "include"
SOURCE_SUFFIXES = (".cu", ".cpp", ".cc")
ARCH = os.environ.get("Q36_OPS_ARCH", "107a")

NVCC_FLAGS = [
    "-O3",
    "-DNDEBUG",
    "-std=c++20",
    "-lineinfo",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    f"-gencode=arch=compute_{ARCH},code=sm_{ARCH}",

    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT16_OPERATORS__",
    "-U__CUDA_NO_BFLOAT162_OPERATORS__",
    "-U__CUDA_NO_BFLOAT162_CONVERSIONS__",
]
CXX_FLAGS = ["-O3", "-DNDEBUG", "-std=c++20"]

def area_dirs() -> list[Path]:
    only = {a.strip() for a in os.environ.get("Q36_OPS_ONLY", "").split(",") if a.strip()}
    dirs = []
    for d in sorted(p for p in CSRC.iterdir() if p.is_dir()):
        if d == SHARED_INCLUDE or d.name.startswith((".", "_")):
            continue
        if only and d.name not in only:
            continue
        dirs.append(d)
    unknown = only - {d.name for d in dirs}
    if unknown:
        sys.exit(f"Q36_OPS_ONLY names unknown areas: {sorted(unknown)} (have: "
                 f"{sorted(p.name for p in CSRC.iterdir() if p.is_dir())})")
    return dirs

def make_extension(area: Path):
    cfg = {}
    if (area / "build.json").exists():
        cfg = json.loads((area / "build.json").read_text())
    excluded = set()
    for pattern in cfg.get("exclude", []):
        excluded.update(area.glob(pattern))
    sources = sorted(
        p for p in area.rglob("*")
        if p.suffix in SOURCE_SUFFIXES and p.is_file() and p not in excluded
    )
    if not sources:
        return None
    include_dirs = [str(CSRC), str(SHARED_INCLUDE), str(area)]
    if (area / "include").is_dir():
        include_dirs.append(str(area / "include"))
    include_dirs += [str((area / d).resolve()) for d in cfg.get("include_dirs", [])]
    cutlass = os.environ.get("CUTLASS_DIR")
    if cutlass:
        include_dirs += [f"{cutlass}/include", f"{cutlass}/tools/util/include"]
    library_dirs = [os.path.join(CUDA_HOME, "lib64", "stubs")] + cfg.get("library_dirs", [])
    name = "q36_ops_" + area.name.replace("-", "_")
    return CUDAExtension(
        name=f"lib.{name}",
        sources=[str(s.relative_to(HERE)) for s in sources],
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        libraries=["cuda"] + cfg.get("libraries", []),
        extra_compile_args={
            "nvcc": NVCC_FLAGS + cfg.get("nvcc_flags", []),
            "cxx": CXX_FLAGS + cfg.get("cxx_flags", []),
        },
    )

class KeepGoingBuild(BuildExtension):

    failed: list[str] = []

    def build_extension(self, ext):
        if os.environ.get("Q36_OPS_KEEP_GOING", "0") != "1":
            return super().build_extension(ext)
        try:
            super().build_extension(ext)
        except Exception:  # noqa: BLE001 - report and continue
            traceback.print_exc()
            KeepGoingBuild.failed.append(ext.name)

    def run(self):
        super().run()
        if KeepGoingBuild.failed:
            sys.exit(f"q36_ops: FAILED areas: {KeepGoingBuild.failed}")

exts = [e for e in (make_extension(d) for d in area_dirs()) if e is not None]
(HERE / "lib").mkdir(exist_ok=True)
print(f"q36_ops: sm_{ARCH}, CUDA_HOME={CUDA_HOME}, areas: {[e.name.split('.', 1)[1] for e in exts]}")

setup(
    name="q36_ops",
    version="0.0.0",
    ext_modules=exts,
    cmdclass={"build_ext": KeepGoingBuild.with_options(use_ninja=True)},
)
