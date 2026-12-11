# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import contextlib
import glob
import hashlib
import json
import os
import shutil
import socket
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SHIPPED = os.path.join(HERE, "tables", "vr200")

TACTIC_NAMES = ("q36", "flashinfer_autotune_cache")

SHARED_NAMES = ("torch_compile_cache", "modelinfos", "kf_prefill_attn_planner", "q36_kf_forms")
MODES = ("frozen", "run")

def norm_mode(raw: str | None) -> str:
    v = (raw or "").strip().lower()
    if v in ("1", "on", "true", "yes", "frozen"):
        return "frozen"
    if v == "run":
        return "run"
    if v in ("", "0", "off", "false", "no"):
        return ""
    raise ValueError(f"VLLM_Q36_TUNE_FREEZE={raw!r}: expected 0 | 1 / frozen | run")

def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))

def _sha(obj) -> str:
    return hashlib.sha256(_canon(obj).encode()).hexdigest()[:16]

def _load_json(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None

def _write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)

def fi_entries(root: str) -> dict[str, dict]:

    out = {}
    for p in sorted(glob.glob(os.path.join(root, "v2", "*", "entries", "*.json"))):
        e = _load_json(p)
        if not isinstance(e, dict) or "key" not in e:
            continue
        env = os.path.basename(os.path.dirname(os.path.dirname(p)))
        out[f"{env}/{os.path.basename(p)}"] = e
    return out

def fi_pick(e: dict) -> dict:

    return {"key": e.get("key"), "runner": e.get("runner"), "tactic": e.get("tactic")}

def q_pick(v):

    return v["name"] if isinstance(v, dict) and "name" in v else v

def q36_tables(qdir: str) -> dict[str, dict]:
    out = {}
    for p in sorted(glob.glob(os.path.join(qdir, "*.json"))):
        d = _load_json(p)
        if isinstance(d, dict):
            out[os.path.basename(p)] = d
    return out

def tables_of(root: str) -> tuple[dict, dict]:

    return fi_entries(os.path.join(root, "flashinfer")), q36_tables(os.path.join(root, "vllm", "q36"))

def digest(fi: dict, q36: dict) -> str:

    return _sha({"flashinfer": sorted(_canon(fi_pick(e)) for e in fi.values()),
                 "q36": {name: {k: q_pick(v) for k, v in d.items()} for name, d in q36.items()}})

def _link_shared(vroot: str, tree_cache: str | None) -> list[str]:
    if not tree_cache:
        return []
    os.makedirs(tree_cache, exist_ok=True)
    names = set(SHARED_NAMES)
    with contextlib.suppress(OSError):
        names |= set(os.listdir(tree_cache))
    linked = []
    for name in sorted(names):
        if name in TACTIC_NAMES or name.startswith("."):
            continue
        target = os.path.join(tree_cache, name)
        if name in SHARED_NAMES:
            os.makedirs(target, exist_ok=True)
        os.symlink(target, os.path.join(vroot, name))
        linked.append(name)
    return linked

def prepare(run_dir: str, mode: str, tree_cache: str | None = None, tables: str | None = None) -> dict[str, str]:

    mode = norm_mode(mode)
    if mode not in MODES:
        raise ValueError(f"prepare: mode {mode!r} is not one of {MODES}")
    run_dir = os.path.abspath(run_dir)
    if os.path.exists(os.path.join(run_dir, "seed.json")):
        raise FileExistsError(f"{run_dir} is already a tune directory (one per engine start)")
    vroot, froot = os.path.join(run_dir, "vllm"), os.path.join(run_dir, "flashinfer")
    os.makedirs(os.path.join(vroot, "q36"), exist_ok=True)
    os.makedirs(froot, exist_ok=True)
    linked = _link_shared(vroot, os.path.abspath(tree_cache) if tree_cache else None)
    src = None
    if mode == "frozen":
        src = os.path.abspath(tables or os.environ.get("Q36_TUNE_TABLES") or SHIPPED)
        if not os.path.isdir(os.path.join(src, "flashinfer")) and not os.path.isdir(os.path.join(src, "vllm")):
            raise FileNotFoundError(f"frozen tune tables not found at {src} (flashinfer/ or vllm/q36/ expected)")
        for sub in ("flashinfer", os.path.join("vllm", "q36")):
            if os.path.isdir(os.path.join(src, sub)):
                shutil.copytree(os.path.join(src, sub), os.path.join(run_dir, sub), dirs_exist_ok=True)
                shutil.copytree(os.path.join(src, sub), os.path.join(run_dir, "seed", sub), dirs_exist_ok=True)
    fi, q36 = tables_of(run_dir)
    meta = _load_json(os.path.join(src, "meta.json")) if src else None
    seed = {
        "mode": mode, "tables": src, "tables_meta": meta, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": socket.gethostname(), "pid": os.getpid(), "tree_cache": tree_cache, "shared": linked,
        "flashinfer": {k: _sha(fi_pick(e)) for k, e in fi.items()},
        "q36": {k: {kk: _sha(q_pick(vv)) for kk, vv in d.items()} for k, d in q36.items()},
        "digest": digest(fi, q36),
    }
    _write_json(os.path.join(run_dir, "seed.json"), seed)
    return {
        "Q36_TUNE_RUN_DIR": run_dir,
        "VLLM_CACHE_ROOT": vroot,
        "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR": froot,
        "FLASHINFER_AUTOTUNE_CACHE_DIR": froot,
    }

def record(run_dir: str, out: str | None = None, at_ready: bool = False) -> dict:
    run_dir = os.path.abspath(run_dir)
    seed = _load_json(os.path.join(run_dir, "seed.json")) or {}
    fi, q36 = tables_of(run_dir)
    sfi, sq = seed.get("flashinfer", {}), seed.get("q36", {})
    entries, count = [], {"seed": 0, "tuned": 0, "changed": 0}
    for k, e in fi.items():
        h = _sha(fi_pick(e))
        origin = "seed" if sfi.get(k) == h else ("changed" if k in sfi else "tuned")
        count[origin] += 1
        entries.append({"file": k, "origin": origin, **fi_pick(e)})
    envs = sorted({k.split("/", 1)[0] for k in fi})
    seeded_envs = sorted({k.split("/", 1)[0] for k in sfi})
    qrec = {}
    for name, d in q36.items():
        s = sq.get(name, {})
        c = {"seed": 0, "tuned": 0, "changed": 0}
        for kk, vv in d.items():
            c["seed" if s.get(kk) == _sha(q_pick(vv)) else ("changed" if kk in s else "tuned")] += 1
        qrec[name] = {"points": len(d), **c}
    rec = {
        "mode": seed.get("mode"), "tables": seed.get("tables"), "recorded": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                           time.gmtime()),
        "digest": digest(fi, q36), "seed_digest": seed.get("digest"),
        "flashinfer": {"envs": envs, "seeded_envs": seeded_envs, "count": count,
                       "entries": sorted(entries, key=lambda x: x["file"])},
        "q36": qrec,
    }

    if seeded_envs and set(envs) - set(seeded_envs):
        rec["warning"] = (f"FlashInfer tuned under environment(s) {sorted(set(envs) - set(seeded_envs))}, not the "
                          f"seeded {seeded_envs}: the frozen FlashInfer entries do not apply to this build")
    if at_ready:
        dst = os.path.join(run_dir, "at-ready")
        for sub in ("flashinfer", os.path.join("vllm", "q36")):
            if os.path.isdir(os.path.join(run_dir, sub)):
                shutil.copytree(os.path.join(run_dir, sub), os.path.join(dst, sub), dirs_exist_ok=True)
    _write_json(out or os.path.join(run_dir, "picks-ready.json" if at_ready else "picks.json"), rec)
    return rec

def summary(rec: dict) -> str:
    c = rec["flashinfer"]["count"]
    q = ", ".join(f"{k.split('_NVIDIA')[0]} {v['points']} ({v['tuned']} tuned, {v['changed']} changed)"
                  for k, v in rec["q36"].items())
    s = (f"mode {rec['mode']}, digest {rec['digest']} (seed {rec['seed_digest']}); FlashInfer "
         f"{sum(c.values())} entries ({c['seed']} seeded, {c['tuned']} tuned, {c['changed']} changed); q36: {q or 'none'}")
    return s + (f"; WARNING {rec['warning']}" if rec.get("warning") else "")

def _alive(pid: int) -> bool:

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] not in ("Z", "X")
    except (OSError, IndexError):
        return True

def _healthy(port: int | None) -> bool:
    if not port:
        return False
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001 -- not up yet
        return False

def watch(run_dir: str, pid: int, port: int | None, poll_s: float = 5.0, record_s: float = 300.0,
          max_h: float = 48.0) -> None:

    t_end = time.time() + max_h * 3600
    ready, last = False, 0.0
    while _alive(pid) and time.time() < t_end:
        time.sleep(poll_s)
        if not ready and _healthy(port):
            ready = True
            rec = record(run_dir, at_ready=True)
            print(f"q36 tune-cache at ready: {summary(rec)} [{run_dir}]", file=sys.stderr, flush=True)
            last = time.time()
        elif ready and time.time() - last > record_s:
            record(run_dir)
            last = time.time()
    rec = record(run_dir)
    print(f"q36 tune-cache at exit: {summary(rec)} [{run_dir}]", file=sys.stderr, flush=True)

def _is_rows(v) -> bool:

    return isinstance(v, list) and all(isinstance(r, list) and r for r in v)

def _vote(cands: list[tuple[object, object, str]]):

    tally: dict[str, list] = {}
    for dec, val, src in cands:
        tally.setdefault(_canon(dec), [0, val, src, dec])[0] += 1
    best = max(tally.values(), key=lambda t: t[0])
    return best[1], ({_canon(t[3]): t[0] for t in tally.values()} if len(tally) > 1 else None)

def snapshot(out: str, srcs: list[str], note: str = "") -> dict:

    fi_c: dict[str, list] = {}
    q_c: dict[str, dict[str, list]] = {}
    row_c: dict[tuple[str, str], dict] = {}
    used = []
    for s in srcs:
        root = os.path.join(s, "at-ready") if os.path.isdir(os.path.join(s, "at-ready")) else s
        used.append(root)
        fi, q36 = tables_of(root)
        for k, e in fi.items():
            fi_c.setdefault(k, []).append((fi_pick(e), e, root))
        for name, d in q36.items():
            for kk, vv in d.items():
                if _is_rows(vv):
                    for r in vv:
                        row_c.setdefault((name, kk), {}).setdefault(r[0], []).append((r, r, root))
                else:
                    q_c.setdefault(name, {}).setdefault(kk, []).append((q_pick(vv), vv, root))
    conflicts = []
    fi_all = {}
    for k, cands in fi_c.items():
        fi_all[k], tally = _vote(cands)
        if tally:
            conflicts.append({"flashinfer": k, "key": fi_all[k].get("key"), "votes": tally})
    q_all: dict[str, dict] = {}
    for name, d in q_c.items():
        for kk, cands in d.items():
            q_all.setdefault(name, {})[kk], tally = _vote(cands)
            if tally:
                conflicts.append({"q36": name, "key": kk, "votes": tally})
    for (name, kk), rows in row_c.items():
        merged = []
        for t, cands in rows.items():
            r, tally = _vote(cands)
            merged.append(r)
            if tally:
                conflicts.append({"q36": name, "key": kk, "row": t, "votes": tally})
        q_all.setdefault(name, {})[kk] = sorted(merged, key=lambda r: r[0])
    if os.path.exists(out):
        shutil.rmtree(out)
    envs = sorted({k.split("/", 1)[0] for k in fi_all})
    for k, e in sorted(fi_all.items()):
        env, fname = k.split("/", 1)
        _write_json(os.path.join(out, "flashinfer", "v2", env, "entries", fname), e)
    for env in envs:
        for root in used:
            m = _load_json(os.path.join(root, "flashinfer", "v2", env, "manifest.json"))
            if m is not None:
                _write_json(os.path.join(out, "flashinfer", "v2", env, "manifest.json"), m)
                break
    for name, d in sorted(q_all.items()):
        _write_json(os.path.join(out, "vllm", "q36", name), d)
    fi, q36 = tables_of(out)
    meta = {"built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "sources": used, "note": note,
            "rule": "per point the pick most sources agree on, ties to the earliest source",
            "digest": digest(fi, q36), "flashinfer_entries": len(fi), "flashinfer_envs": envs,
            "q36": {k: len(v) for k, v in q36.items()}, "conflicts": conflicts}
    _write_json(os.path.join(out, "meta.json"), meta)
    return meta

def diff(a: str, b: str) -> dict:

    def load(x):
        if os.path.isfile(x):
            r = _load_json(x) or {}
            fi = {e["file"]: e for e in r.get("flashinfer", {}).get("entries", [])}
            return fi, None
        return tables_of(x)

    fa, qa = load(a)
    fb, qb = load(b)
    res = {"flashinfer_only_a": sorted(set(fa) - set(fb)), "flashinfer_only_b": sorted(set(fb) - set(fa)),
           "flashinfer_differ": sorted(k for k in set(fa) & set(fb) if fi_pick(fa[k]) != fi_pick(fb[k]))}
    if qa is not None and qb is not None:
        qd = {}
        for name in sorted(set(qa) | set(qb)):
            da, db = qa.get(name, {}), qb.get(name, {})
            ks = sorted(k for k in set(da) | set(db) if q_pick(da.get(k)) != q_pick(db.get(k)))
            if ks:
                qd[name] = ks
        res["q36_differ"] = qd
    res["same"] = not any(res[k] for k in ("flashinfer_only_a", "flashinfer_only_b", "flashinfer_differ")) and not \
        res.get("q36_differ")
    return res

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "Per-run tactic cache management.").split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--dir", required=True)
    p.add_argument("--mode", required=True)
    p.add_argument("--tree-cache", default=None)
    p.add_argument("--tables", default=None)
    p = sub.add_parser("watch")
    p.add_argument("--dir", required=True)
    p.add_argument("--pid", type=int, required=True)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--poll-s", type=float, default=5.0)
    p.add_argument("--record-s", type=float, default=300.0)
    p = sub.add_parser("record")
    p.add_argument("--dir", required=True)
    p.add_argument("--out", default=None)
    p = sub.add_parser("snapshot")
    p.add_argument("--out", required=True)
    p.add_argument("--note", default="")
    p.add_argument("srcs", nargs="+")
    p = sub.add_parser("diff")
    p.add_argument("a")
    p.add_argument("b")
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        env = prepare(args.dir, args.mode, args.tree_cache, args.tables)
        seed = _load_json(os.path.join(env["Q36_TUNE_RUN_DIR"], "seed.json"))
        print(f"q36 tune-cache: {seed['mode']} tables in {env['Q36_TUNE_RUN_DIR']} (seeded {len(seed['flashinfer'])} "
              f"FlashInfer entries, {sum(len(v) for v in seed['q36'].values())} q36 points from {seed['tables']}; "
              f"digest {seed['digest']})", file=sys.stderr)
        for k, v in env.items():
            print(f"{k}={v}")
    elif args.cmd == "watch":
        watch(args.dir, args.pid, args.port, args.poll_s, args.record_s)
    elif args.cmd == "record":
        print(summary(record(args.dir, args.out)))
    elif args.cmd == "snapshot":
        meta = snapshot(args.out, args.srcs, args.note)
        print(json.dumps({k: v for k, v in meta.items() if k != "conflicts"}, indent=1))
        print(f"{len(meta['conflicts'])} points where the sources disagreed (majority kept): see {args.out}/meta.json")
    elif args.cmd == "diff":
        res = diff(args.a, args.b)
        print(json.dumps(res, indent=1))
        return 0 if res["same"] else 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
