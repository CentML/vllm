# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import os
import pkgutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off", ""}

def parse_bool(raw: str) -> bool:
    v = raw.strip().lower()
    if v in _TRUE:
        return True
    if v in _FALSE:
        return False
    raise ValueError(f"not a boolean: {raw!r}")

@dataclass(frozen=True)
class Flag:
    name: str
    help: str
    default: Any = False
    parse: Callable[[str], Any] = parse_bool
    area: str = ""

    def get(self) -> Any:
        raw = os.environ.get(self.name)
        if raw is None:
            return self.default
        try:
            return self.parse(raw)
        except ValueError as e:
            raise ValueError(f"{self.name}={raw!r}: {e}") from None

    @property
    def value(self) -> Any:
        return self.get()

    def is_set(self) -> bool:
        return self.name in os.environ

    def __bool__(self) -> bool:
        return bool(self.get())

_REGISTRY: dict[str, Flag] = {}

def define(name: str, help: str, default: Any = False, parse: Callable[[str], Any] = parse_bool) -> Flag:

    if not name.startswith("VLLM_Q36_"):
        raise ValueError(f"q36 flag {name!r} must start with VLLM_Q36_")
    caller = sys._getframe(1).f_globals.get("__name__", "")
    area = caller.rsplit(".", 1)[-1].removeprefix("flags_") if ".flags_" in caller else caller
    flag = Flag(name=name, help=help, default=default, parse=parse, area=area)
    old = _REGISTRY.get(name)
    if old is not None and old.area != flag.area:
        raise ValueError(f"q36 flag {name} defined by both {old.area!r} and {flag.area!r}")
    _REGISTRY[name] = flag
    return flag

def get(name: str) -> Any:
    return _REGISTRY[name].get()

def all_flags() -> dict[str, Flag]:
    return dict(_REGISTRY)

def snapshot() -> dict[str, Any]:

    return {name: flag.get() for name, flag in sorted(_REGISTRY.items())}

def env_getters() -> dict[str, Callable[[], Any]]:

    return {name: flag.get for name, flag in _REGISTRY.items()}

def unknown_env() -> list[str]:

    return sorted(k for k in os.environ if k.startswith("VLLM_Q36_") and k not in _REGISTRY)

def _load_area_modules() -> None:
    pkg_dir = os.path.dirname(__file__)
    for mod in sorted(m.name for m in pkgutil.iter_modules([pkg_dir]) if m.name.startswith("flags_")):
        importlib.import_module(f"{__package__}.{mod}")

_load_area_modules()

def _main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="List VLLM_Q36_* flags and their values.")
    ap.add_argument("--check", action="store_true", help="exit 1 on unknown or unparsable VLLM_Q36_* variables")
    args = ap.parse_args()
    bad = 0
    for name, flag in sorted(_REGISTRY.items(), key=lambda kv: (kv[1].area, kv[0])):
        try:
            val = flag.get()
        except ValueError as e:
            val, bad = f"ERROR {e}", bad + 1
        mark = "*" if flag.is_set() else " "
        print(f"{mark} {flag.area:<14} {name:<44} {val!s:<8} {flag.help}")
    for name in unknown_env():
        print(f"! unknown        {name}={os.environ[name]}")
        bad += 1
    return 1 if (args.check and bad) else 0

if __name__ == "__main__":

    from vllm.q36 import flags as _canonical

    sys.exit(_canonical._main())
