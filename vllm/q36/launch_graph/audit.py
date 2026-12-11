# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import collections
import contextlib
import contextvars
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.setrecursionlimit(max(sys.getrecursionlimit(), 100000))

_label: contextvars.ContextVar[str | None] = contextvars.ContextVar("q36_graph_label", default=None)
_lock = threading.Lock()
_counter = 0
_hook_handle: Any = None
_audit_dir: str | None = None

def graph_json(graph: Any) -> dict:

    import torch

    from vllm.q36.launch_graph import ops_loaded

    ops_loaded(required=True)
    return json.loads(torch.ops.q36_ops.graph_dump(int(graph.raw_cuda_graph())))

@contextlib.contextmanager
def graph_label(label: str) -> Iterator[None]:

    token = _label.set(label)
    try:
        yield
    finally:
        _label.reset(token)

def _call_site() -> str:

    import inspect

    here = os.path.abspath(__file__)
    for fi in inspect.stack(context=0)[2:]:
        f = os.path.abspath(fi.filename)
        if f == here or "/torch/" in f or f.endswith("contextlib.py"):
            continue
        return f"{os.path.basename(os.path.dirname(f))}/{os.path.basename(f)}:{fi.lineno} {fi.function}"
    return "?"

def audit_dir() -> str | None:
    return _audit_dir

def install_capture_hook(directory: str) -> None:

    global _hook_handle, _audit_dir
    import torch

    if _hook_handle is not None:
        return
    os.makedirs(directory, exist_ok=True)
    _audit_dir = directory

    def _hook(graph: Any) -> None:
        global _counter
        try:
            dump = graph_json(graph)
        except Exception as e:  # noqa: BLE001 - the audit must never break a capture
            print(f"[q36 audit] graph dump failed: {e}", file=sys.stderr)
            return
        with _lock:
            idx = _counter
            _counter += 1
        dump["label"] = _label.get() or _call_site()
        dump["pid"] = os.getpid()
        dump["index"] = idx
        path = os.path.join(directory, f"graph-{os.getpid()}-{idx:05d}.json")
        with open(path, "w") as f:
            json.dump(dump, f)

    _hook_handle = torch.cuda.graphs.register_graph_capture_end_hook(_hook)

def maybe_install_from_env() -> None:
    from vllm.q36.flags_launch_graph import GRAPH_AUDIT

    d = GRAPH_AUDIT.get()
    if d:
        install_capture_hook(d)

@dataclass
class Graph:
    path: str
    label: str
    names: dict[int, str]
    preds: dict[int, list[tuple[int, str]]]
    meta: dict[int, dict] = field(default_factory=dict)

    def is_kernel(self, i: int) -> bool:
        return not self.names[i].startswith("node:")

    def has_p(self, i: int) -> bool:
        return any(t == "p" for _, t in self.preds[i])

def _flatten(d: dict, prefix: str = "") -> tuple[dict, list]:

    return d["nodes"], d["edges"]

def load_graph(path: str) -> Graph:
    d = json.load(open(path))
    nodes, edges = _flatten(d)
    names: dict[int, str] = {}
    meta: dict[int, dict] = {}
    for n in nodes:
        i = n["id"]
        names[i] = n["name"] if n["type"] == "kernel" else f"node:{n['type']}"
        meta[i] = n
    preds: dict[int, list[tuple[int, str]]] = {i: [] for i in names}
    for e in edges:
        f, t = e["from"], e["to"]
        if not names[f].startswith("node:"):
            kind = "p" if e["type"] == "programmatic" else "f"
        else:
            kind = "o"
        preds[t].append((f, kind))
    return Graph(path=path, label=d.get("label", ""), names=names, preds=preds, meta=meta)

def find_dumps(dirs: Iterable[str]) -> list[str]:
    out = []
    for d in dirs:
        if os.path.isfile(d):
            out.append(d)
            continue
        out += sorted(str(p) for p in Path(d).glob("graph-*.json"))
    return out

_demangled: dict[str, str] = {}

def demangle_all(names: Iterable[str]) -> None:
    todo = [n for n in set(names) if n not in _demangled]
    if not todo:
        return
    tool = shutil.which("c++filt") or shutil.which("cu++filt")
    if tool:
        try:
            r = subprocess.run([tool], input="\n".join(todo), capture_output=True, text=True, timeout=120)
            out = r.stdout.split("\n")
            for n, dm in zip(todo, out):
                _demangled[n] = dm or n
            return
        except Exception:  # noqa: BLE001
            pass
    for n in todo:
        _demangled[n] = n

def short(name: str) -> str:

    if name.startswith("node:"):
        return name
    dm = _demangled.get(name, name)
    if dm == name and name.startswith("_Z"):
        m = re.search(r"\d+([A-Za-z_][A-Za-z_0-9]*(?:kernel|Kernel)[A-Za-z_0-9]*)", name)
        return m.group(1) if m else name[:80]
    s = dm

    depth, out = 0, []
    for ch in s:
        if ch in "<(":
            depth += 1
        elif ch in ">)":
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(ch)
    s = "".join(out).strip()
    s = s.split(" ")[-1] if " " in s else s
    s = s.split("::")[-1] if "::" in s else s
    return s[:80] or name[:80]

def edge_counts(g: Graph) -> dict[str, int]:
    c = collections.Counter()
    kernels = 0
    for i, ps in g.preds.items():
        if not g.is_kernel(i):
            c["nodes_other"] += 1
            continue
        kernels += 1
        for _, t in ps:
            c[t] += 1
    c["kernels"] = kernels
    return dict(c)

def full_boundaries(graphs: list[Graph]) -> collections.Counter:

    c: collections.Counter = collections.Counter()
    for g in graphs:
        for i, ps in g.preds.items():
            if not g.is_kernel(i):
                continue
            for j, t in ps:
                if t == "f":
                    c[(short(g.names[j]), short(g.names[i]))] += 1
    return c

FATBIN_MAGIC = struct.pack("<I", 0xBA55ED50)
ELF_MAGIC = b"\x7fELF"
EM_CUDA = 190

def _parse_arch(a: str | None):
    m = re.fullmatch(r"sm_(\d+)(\d)([af]?)", a or "")
    return (int(m.group(1)), int(m.group(2)), m.group(3)) if m else None

class SassTable:
    def __init__(self, want: set[str], arch: str = "sm_107a"):
        self.want = set(want)
        self.dev = _parse_arch(arch)
        assert self.dev is not None, arch
        self.arch = arch
        self.res: dict[str, dict] = {}
        self.scanned: list[str] = []
        self._wanted_bytes = [n.encode() for n in self.want]

    def loadable(self, a: str | None) -> bool:
        e = _parse_arch(a)
        if e is None:
            return False
        dev = self.dev
        if e[2] == "a":
            return e[:2] == dev[:2]
        if e[2] == "f":
            return e[0] == dev[0] and e[1] <= dev[1]
        return e[0] == dev[0] and e[1] <= dev[1]

    def _merge(self, fn: str, r: dict) -> None:
        o = self.res.get(fn)
        if o is not None:
            worse = (r["trigger_before_wait"], -r["waits"]) > (o["trigger_before_wait"], -o["waits"])
            w = dict(r if worse else o)
            w["waits"] = min(o["waits"], r["waits"])
            w["trigger_before_wait"] = o["trigger_before_wait"] or r["trigger_before_wait"]
            w["src"] = sorted(set(o["src"]) | set(r["src"]))
            w["variants"] = o["variants"] + 1
            r = w
        self.res[fn] = r

    def scan_sass(self, out: str, src: str) -> None:
        fn, w, t, fw, ft = None, 0, 0, None, None
        arch = None

        def flush():
            if fn in self.want:
                self._merge(
                    fn,
                    {
                        "waits": w,
                        "triggers": t,
                        "first_wait": fw,
                        "first_trigger": ft,
                        "src": [src],
                        "variants": 1,
                        "trigger_before_wait": ft is not None and (fw is None or ft < fw),
                    },
                )

        for line in out.splitlines():
            m = re.search(r"code for (sm_\w+)", line) or re.match(r"\s*arch = (sm_\w+)", line)
            if m:
                arch = m.group(1)
                continue
            m = re.search(r"Function : (\S+)", line)
            if m:
                flush()
                fn, w, t, fw, ft = (m.group(1) if self.loadable(arch) else None), 0, 0, None, None
                continue
            m = re.match(r"\s+/\*([0-9a-f]{4,})\*/\s+(.*?);", line)
            if not m or fn is None:
                continue
            a, ins = int(m.group(1), 16), m.group(2)
            if re.search(r"\bACQBULK\b", ins):
                w += 1
                fw = a if fw is None else fw
            if re.search(r"\bPREEXIT\b", ins):
                t += 1
                ft = a if ft is None else ft
        flush()

    @staticmethod
    def _cuobjdump(path: str) -> str:
        tool = shutil.which("cuobjdump") or os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin",
                                                         "cuobjdump")
        r = subprocess.run([tool, "-sass", path], capture_output=True, text=True, timeout=3600)
        return r.stdout

    @staticmethod
    def carve(data: bytes) -> list[tuple[str, bytes]]:
        out = []
        i = data.find(FATBIN_MAGIC)
        while i >= 0:
            if i + 16 <= len(data):
                _, hsize, fsize = struct.unpack_from("<HHQ", data, i + 4)
                end = i + hsize + fsize
                if 16 <= hsize <= 64 and end <= len(data):
                    out.append(("fatbin", data[i:end]))
                    i = data.find(FATBIN_MAGIC, end)
                    continue
            i = data.find(FATBIN_MAGIC, i + 4)
        i = data.find(ELF_MAGIC)
        while i >= 0:
            if i + 64 <= len(data) and data[i + 4] == 2 and data[i + 5] == 1:
                machine = struct.unpack_from("<H", data, i + 18)[0]
                phoff, shoff = struct.unpack_from("<QQ", data, i + 32)
                phentsize, phnum, shentsize, shnum = struct.unpack_from("<HHHH", data, i + 54)
                end = i + max(shoff + shentsize * shnum, phoff + phentsize * phnum)

                if shentsize >= 64 and i + shoff + shentsize * shnum <= len(data):
                    for k in range(shnum):
                        sh_type = struct.unpack_from("<I", data, i + shoff + k * shentsize + 4)[0]
                        sh_off, sh_size = struct.unpack_from("<QQ", data, i + shoff + k * shentsize + 24)
                        if sh_type != 8:
                            end = max(end, i + sh_off + sh_size)
                if machine == EM_CUDA and shnum and end <= len(data):
                    out.append(("elf", data[i:end]))
                    i = data.find(ELF_MAGIC, end)
                    continue
            i = data.find(ELF_MAGIC, i + 4)
        return out

    def scan_by_name(self, path: str) -> None:

        todo = sorted(self.want - set(self.res))
        if not todo:
            return
        tool = shutil.which("cuobjdump") or os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin",
                                                         "cuobjdump")
        self.scanned.append(path)
        for i in range(0, len(todo), 64):
            r = subprocess.run([tool, "-sass", "-fun", ",".join(todo[i:i + 64]), path], capture_output=True,
                               text=True, timeout=3600)
            self.scan_sass(r.stdout, f"{path} (by name)")

    def scan_file(self, path: str) -> None:
        if self.want <= set(self.res):
            return
        if re.search(r"libcublasLt[^/]*\.so", path):
            self.scan_by_name(path)
            return
        try:
            data = open(path, "rb").read()
        except OSError:
            return
        names = _elf_symbol_names(data)
        if names is not None and not (names & self.want) and not any(w in data for w in self._small_wanted(data)):

            return
        images = self.carve(data)
        self.scanned.append(path)
        if not images:
            if data[:4] == ELF_MAGIC and any(w in data for w in self._wanted_bytes):
                self.scan_sass(self._cuobjdump(path), path)
            return
        for kind, img in images:
            if kind == "elf" and not any(w in img for w in self._wanted_bytes):
                continue
            with tempfile.NamedTemporaryFile(suffix=".fatbin" if kind == "fatbin" else ".cubin", delete=False) as t:
                t.write(img)
            try:
                self.scan_sass(self._cuobjdump(t.name), f"{path} ({kind})")
            finally:
                os.unlink(t.name)

    def _small_wanted(self, data: bytes) -> list[bytes]:

        return self._wanted_bytes if len(data) < (64 << 20) else []

    def scan_forced(self, path: str) -> None:

        self.scan_by_name(path)

    def scan(self, paths: Iterable[str]) -> None:
        for p in paths:
            if os.path.isdir(p):
                for root, _, fs in os.walk(p):
                    for f in sorted(fs):

                        if f.endswith((".so", ".cubin", ".fatbin", ".bin", ".o")) or ".so." in f:
                            self.scan_file(os.path.join(root, f))
            elif os.path.isfile(p):
                self.scan_file(p)

    def table(self) -> dict:
        return {
            "arch": self.arch,
            "kernels": self.res,
            "missing": sorted(self.want - set(self.res)),
            "scanned": self.scanned,
        }

def _elf_symbol_names(data: bytes) -> set[str] | None:

    if len(data) < 64 or data[:4] != ELF_MAGIC or data[4] != 2:
        return None
    shoff = struct.unpack_from("<Q", data, 0x28)[0]
    shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
    if shoff == 0 or shoff + shentsize * shnum > len(data):
        return None
    secs = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
    names: set[str] = set()
    for _, sh_type, _, _, off, size, link, _, _, entsize in secs:
        if sh_type not in (2, 11) or not entsize or link >= shnum:
            continue
        str_off, str_size = secs[link][4], secs[link][5]
        strtab = data[str_off:str_off + str_size]
        for j in range(size // entsize):
            st_name = struct.unpack_from("<I", data, off + j * entsize)[0]
            if st_name:
                end = strtab.find(b"\0", st_name)
                names.add(strtab[st_name:end].decode("utf-8", "replace"))
    return names

def default_sass_paths() -> list[str]:

    paths: list[str] = []
    try:
        from vllm.q36 import ops_lib_dir

        paths.append(str(ops_lib_dir()))
    except Exception:  # noqa: BLE001
        pass
    for env in ("TRITON_CACHE_DIR", "FLASHINFER_WORKSPACE_BASE", "FLASHINFER_CUBIN_DIR"):
        v = os.environ.get(env)
        if v:
            paths.append(v)
    home = os.path.expanduser("~")
    for d in (os.path.join(home, ".triton", "cache"), os.path.join(home, ".cache", "flashinfer")):
        if os.path.isdir(d):
            paths.append(d)
    for mod in ("flashinfer_cubin", "flashinfer"):
        try:
            m = __import__(mod)
            paths.append(os.path.dirname(m.__file__))
        except Exception:  # noqa: BLE001
            pass
    try:
        import nvidia

        for d in nvidia.__path__:
            paths += sorted(str(p) for p in Path(d).glob("cu*/lib/libcublasLt.so*"))
    except Exception:  # noqa: BLE001
        pass
    try:
        import vllm

        paths.append(os.path.dirname(vllm.__file__))
    except Exception:  # noqa: BLE001
        pass
    return paths

def check_riders(graphs: list[Graph], sass: dict, out=print) -> tuple[int, collections.Counter, collections.Counter]:
    from vllm.q36.launch_graph.riders import (ASSUMED_WAITS, EMBED_LOOKUP, MTP_FC, MTP_IN_NORM, RIDERS,
                                              TRIGGER_BEFORE_WAIT_OK)

    def wbt(n: str) -> bool:
        s = sass.get(n)
        return s is not None and s["waits"] > 0 and not s["trigger_before_wait"]

    def waits(n: str) -> bool:
        s = sass.get(n)
        if s is None:
            return bool(re.search(ASSUMED_WAITS, n))
        return s["waits"] > 0

    bad = 0
    rider_stats: collections.Counter = collections.Counter()
    not_wbt: collections.Counter = collections.Counter()
    for g in graphs:
        nodes = g.names
        mtpfc: set[int] = set()
        for i, n in nodes.items():
            if re.search(MTP_IN_NORM, n) and any(re.search(MTP_FC, nodes[q]) for q, _ in g.preds[i]):
                stack = [q for q, _ in g.preds[i]]
                while stack:
                    q = stack.pop()
                    if re.search(MTP_FC, nodes[q]) and q not in mtpfc:
                        mtpfc.add(q)
                        stack += [r for r, _ in g.preds[q]]

        def is_writer(w: int, writers: str) -> bool:
            if not g.is_kernel(w):
                return False
            return bool(re.search(writers, nodes[w])) or ("MTPFC" in writers and w in mtpfc)

        for i in nodes:
            if g.is_kernel(i) and g.has_p(i) and not wbt(nodes[i]):
                tag = short(nodes[i]) + ("" if nodes[i] in sass else " (SASS unknown)")
                if re.search(TRIGGER_BEFORE_WAIT_OK, nodes[i]):
                    tag += " (allowed)"
                not_wbt[tag] += 1
        for x, n in nodes.items():
            if not g.is_kernel(x):
                continue
            rx = next((r for r in RIDERS if re.search(r, n)), None)
            if rx is None:
                continue
            what, writers = RIDERS[rx]
            if re.search(MTP_IN_NORM, n) and any(q in mtpfc for q, _ in g.preds[x]):
                rider_stats["MTP input norm (exempt)"] += 1
                continue

            if re.search(MTP_IN_NORM, n) and any(g.is_kernel(q) and re.search(EMBED_LOOKUP, nodes[q]) for q, _ in g.preds[x]):
                rider_stats["layer-0 input norm (exempt)"] += 1
                continue
            rider_stats[short(n)] += 1
            state: dict[int, set[str]] = {}
            work = [(x, "S")]
            while work:
                v, s = work.pop()
                have = state.setdefault(v, set())
                if s in have:
                    continue
                have.add(s)
                vp = g.preds[v]
                kernel = g.is_kernel(v)
                if s == "C":
                    work.append((v, "T"))
                    if not kernel or not g.has_p(v) or waits(nodes[v]):
                        work += [(q, "C") for q, _ in vp]
                elif s == "T":
                    work.append((v, "S"))
                    if kernel and wbt(nodes[v]):
                        work += [(q, "C") for q, _ in vp]
                else:
                    if not kernel or not g.has_p(v):
                        work += [(q, "C") for q, _ in vp]
                    else:
                        work += [(q, "T" if t == "p" else "C") for q, t in vp]
            anc: set[int] = set()
            stack = [q for q, _ in g.preds[x]]
            while stack:
                q = stack.pop()
                if q in anc:
                    continue
                anc.add(q)
                stack += [r for r, _ in g.preds[q]]
            for w in sorted(anc):
                if is_writer(w, writers) and "C" not in state.get(w, set()):
                    bad += 1
                    out(
                        f"FAIL {os.path.basename(g.path)} [{g.label}] #{x} {short(n)} ({what}): writer #{w} "
                        f"{short(nodes[w])} not guaranteed complete (state {sorted(state.get(w, set()))})"
                    )
    return bad, rider_stats, not_wbt

def kernels_with_programmatic_in_edges(graphs: list[Graph]) -> set[str]:
    return {g.names[i] for g in graphs for i in g.names if g.is_kernel(i) and g.has_p(i)}

def report(graphs: list[Graph], sass: dict | None, top: int = 40, out=print) -> int:
    demangle_all(n for g in graphs for n in g.names.values() if not n.startswith("node:"))
    tot = collections.Counter()
    out(f"{len(graphs)} graphs")
    out(f"{'kernels':>8} {'p':>6} {'f':>6} {'o':>6} {'%p':>6}  label")
    for g in graphs:
        c = edge_counts(g)
        kk = c.get("p", 0) + c.get("f", 0)
        pct = 100.0 * c.get("p", 0) / kk if kk else 0.0
        tot.update(c)
        out(f"{c['kernels']:>8} {c.get('p', 0):>6} {c.get('f', 0):>6} {c.get('o', 0):>6} {pct:>6.1f}  "
            f"{g.label} ({os.path.basename(g.path)})")
    kk = tot.get("p", 0) + tot.get("f", 0)
    out(f"total: {tot['kernels']} kernel nodes, kernel->kernel edges {tot.get('p', 0)} programmatic / "
        f"{tot.get('f', 0)} full ({100.0 * tot.get('p', 0) / max(kk, 1):.1f}% programmatic), "
        f"{tot.get('o', 0)} edges from non-kernel nodes, {tot.get('nodes_other', 0)} non-kernel nodes")
    out(f"most frequent full (non-PDL) kernel->kernel boundaries (predecessor -> successor: count), top {top}:")
    for (a, b), n in full_boundaries(graphs).most_common(top):
        out(f"  {n:6d}  {a} -> {b}")
    if sass is None:
        return 0
    bad, rider_stats, not_wbt = check_riders(graphs, sass, out=out)
    out("kernels with programmatic in-edges that do not wait before they trigger (instances):")
    for k, n in sorted(not_wbt.items()):
        out(f"  {n:6d}  {k}")
    out(f"rider instances: {dict(rider_stats)}")
    out(f"RESULT: {'FAIL' if bad else 'PASS'} ({bad} violations, {sum(rider_stats.values())} rider instances, "
        f"{len(graphs)} graphs)")
    return 1 if bad else 0

def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PDL audit of dumped CUDA graphs (VLLM_Q36_GRAPH_AUDIT)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("dumps", nargs="+")
    r.add_argument("--sass")
    r.add_argument("--label", help="only graphs whose label matches this regex")
    r.add_argument("--top", type=int, default=40)
    s = sub.add_parser("sass")
    s.add_argument("dumps", nargs="+")
    s.add_argument("--out", required=True)
    s.add_argument("--arch", default="sm_107a")
    s.add_argument("--path", action="append", default=[], help="extra binary / directory to scan")
    s.add_argument("--no-default-paths", action="store_true")
    s.add_argument("--force", action="append", default=[], help="library to dump whole (no name prefilter)")
    args = ap.parse_args(argv)
    graphs = [load_graph(p) for p in find_dumps(args.dumps)]
    if getattr(args, "label", None):
        graphs = [g for g in graphs if re.search(args.label, g.label)]
    if not graphs:
        print("no graph dumps", file=sys.stderr)
        return 2
    if args.cmd == "sass":
        want = kernels_with_programmatic_in_edges(graphs)
        t = SassTable(want, args.arch)

        owners = sorted({g.meta[i].get("lib") for g in graphs for i in g.names
                         if g.names[i] in want and g.meta[i].get("lib")})
        owners = [o for o in owners if "/torch/lib/" not in o] + args.force
        for lib in owners:
            if not (want <= set(t.res)):
                t.scan_forced(lib)
        t.scan(([] if args.no_default_paths else default_sass_paths()) + args.path)
        tab = t.table()
        json.dump(tab, open(args.out, "w"), indent=1)
        demangle_all(want)
        print(f"{len(want)} kernels with programmatic in-edges: {len(tab['kernels'])} found, "
              f"{len(tab['missing'])} missing ({len(tab['scanned'])} files scanned)")
        for n in tab["missing"]:
            print("missing:", short(n), "|", n[:140])
        for n, e in sorted(tab["kernels"].items()):
            if e["waits"] == 0 or e["trigger_before_wait"]:
                print(f"note: {short(n)} waits={e['waits']} triggers={e['triggers']} "
                      f"trigger_before_wait={e['trigger_before_wait']}")
        return 0
    sass = json.load(open(args.sass))["kernels"] if args.sass else None
    return report(graphs, sass, top=args.top)

def file_digest(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

if __name__ == "__main__":
    sys.exit(_main())
