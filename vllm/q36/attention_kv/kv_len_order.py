# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable, Mapping

def order_decodes_longest_first(
    req_ids: list[str],
    num_tokens_per_req: Mapping[str, int],
    draft_tokens: Mapping[str, list[int]],
    decode_query_len: int,
    kv_len_of: Callable[[str], int],
) -> list[str]:

    n = 0
    for r in req_ids:
        if not draft_tokens.get(r) or num_tokens_per_req[r] != decode_query_len:
            break
        n += 1
    if n < 2:
        return req_ids
    head = sorted(req_ids[:n], key=lambda r: -kv_len_of(r))
    return head + req_ids[n:]
