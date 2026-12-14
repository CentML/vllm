# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Iterable
from pathlib import Path

logger = logging.getLogger(__name__)

_LIB_PREFIX = "q36_ops_"
_lock = threading.Lock()
_loaded: dict[str, str] = {}

def ops_lib_dir() -> Path:

    env = os.environ.get("Q36_OPS_LIB_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "extensions" / "q36_ops" / "lib"

def available_libs() -> dict[str, Path]:

    libs: dict[str, Path] = {}
    d = ops_lib_dir()
    if d.is_dir():
        for p in sorted(d.glob(f"{_LIB_PREFIX}*.so")):
            libs[p.name.split(".", 1)[0][len(_LIB_PREFIX):]] = p
    return libs

def _key(area: str) -> str:
    return area.replace("-", "_")

def load_ops(areas: Iterable[str] | None = None, *, required: bool | None = None) -> dict[str, str]:

    import torch

    if required is None:
        from vllm.q36.flags import get as _flag

        required = bool(_flag("VLLM_Q36_REQUIRE_OPS"))
    libs = available_libs()
    wanted = list(libs) if areas is None else [_key(a) for a in areas]
    order = ["core"] + [a for a in wanted if a != "core"]
    with _lock:
        for key in order:
            if key in _loaded:
                continue
            path = libs.get(key)
            if path is None:
                msg = f"q36_ops library '{key}' not built in {ops_lib_dir()} (run extensions/q36_ops/build.sh)"
                if required and (areas is None or key in wanted):
                    raise RuntimeError(msg)
                if key in wanted:
                    logger.warning(msg)
                continue
            try:
                torch.ops.load_library(str(path))
            except Exception as e:  # noqa: BLE001
                if required:
                    raise RuntimeError(f"failed to load {path}: {e}") from e
                logger.warning("failed to load %s: %s", path, e)
                continue
            _loaded[key] = str(path)
            logger.debug("loaded q36_ops library %s", path)
        return dict(_loaded)

def has_op(name: str) -> bool:

    import torch

    try:
        getattr(torch.ops.q36_ops, name)
        return True
    except (AttributeError, RuntimeError):
        return False
