# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

class CkptPrefer:
    def __init__(self, tree: Any):
        self.tree = tree
        self.created: dict[str, list[bytes]] = {}

    def preferred(self, n: Any) -> bool:

        if n.superseded:
            return True
        if n.hits:
            return False
        below = n if n.full else n.parent
        return below is not None and below.cover > 1

    def _supersede(self, o: Any, reclass: list) -> None:
        if not o.superseded:
            o.superseded = True
            self.tree.counts["superseded"] += 1
            reclass.append(o)

    def saved(self, n: Any, req: Any) -> None:

        t = self.tree
        rid = n.creator
        if rid is None:
            return
        hbs = t.hbs
        prompt = getattr(req, "num_prompt_tokens", None)
        created = self.created.setdefault(rid, [])
        first = not created
        created.append(n.h)

        ps = getattr(req, "prefill_stats", None)
        hit = getattr(ps, "num_cached_tokens", None) if ps is not None else None
        if hit is None:
            hit = getattr(req, "num_cached_tokens", -1)
        hashes = getattr(req, "block_hashes", None)
        x = None
        if hit and hit > 0 and hashes is not None and hit % hbs == 0 and hit // hbs <= len(hashes):
            x = t.nodes.get(bytes(hashes[hit // hbs - 1]))
            if x is not None and not (x.st_dev or x.st_host):
                x = None
        reclass: list = []
        if first and x is not None and x is not n:
            x.restores += 1
            x.hits += 1
            if x.superseded:
                x.superseded = False
            t.counts["restores"] += 1
            reclass.append(x)

            if x.creator is not None and x.creator != rid:
                for oh in self.created.pop(x.creator, []):
                    o = t.nodes.get(oh)
                    if o is not None and o is not x and o.creator == x.creator and o.restores == 0:
                        self._supersede(o, reclass)
        tail = prompt is not None and not n.decode and n.u >= (prompt - 1) // hbs
        if tail and x is not None and x is not n and x.restores <= 1:
            self._supersede(x, reclass)
        if n.decode:

            for oh in reversed(created[:-1]):
                o = t.nodes.get(oh)
                if o is not None and o.decode and o.hits == 0 and o.creator == rid:
                    self._supersede(o, reclass)
                    break
        if len(self.created) > 65536:
            self.created = dict(list(self.created.items())[-32768:])
        if reclass and t.on_reclass is not None:
            t.on_reclass(reclass)
