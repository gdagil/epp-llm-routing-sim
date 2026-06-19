"""Per-pod prefix-cache index with chained xxhash64 block hashes.

Mirrors ``pkg/scheduling/scorers/prefix_cache.go`` and the algorithm
documented in ``docs/analysis/02-scoring-formulas.md`` §4.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable

import xxhash


def hash_prompt(
    prompt: bytes,
    block_size: int = 64,
    max_blocks: int = 256,
) -> list[int]:
    """Compute the chained xxhash64 of every full block of ``prompt``.

    .. math::

        H_0 = \\text{xxhash64}(""),\\quad
        H_k = \\text{xxhash64}(\\text{block}_k\\ \\Vert\\ \\text{bytes}(H_{k-1})).

    Truncates the input to ``max_blocks * block_size`` bytes before
    chunking, matching the reference implementation.
    """
    if len(prompt) > block_size * max_blocks:
        prompt = prompt[: block_size * max_blocks]

    hashes: list[int] = []
    h0 = xxhash.xxh64()
    prev = h0.intdigest()  # H_0 = xxhash64("")

    for i in range(0, len(prompt) - block_size + 1, block_size):
        h = xxhash.xxh64()
        h.update(prompt[i : i + block_size])
        h.update(prev.to_bytes(8, byteorder="little", signed=False))
        digest = h.intdigest()
        hashes.append(digest)
        prev = digest
    return hashes


class PrefixIndex:
    """LRU index ``BlockHash -> set[pod_id]``.

    There is one shared :class:`PrefixIndex` instance per simulator (the
    real EPP also keeps a single indexer that maps each block to the
    pods known to hold it).  Each ``add`` for a (hashes, pod_id) pair
    re-touches the LRU order of every block, ensuring that frequently
    matched prefixes survive eviction.
    """

    def __init__(self, max_size: int = 4096) -> None:
        self.max_size = max_size
        self._lru: OrderedDict[int, set[int]] = OrderedDict()

    # ---- mutators ----------------------------------------------------
    def add(self, hashes: Iterable[int], pod_id: int) -> None:
        for h in hashes:
            if h in self._lru:
                self._lru.move_to_end(h)
                self._lru[h].add(pod_id)
            else:
                self._lru[h] = {pod_id}
                if len(self._lru) > self.max_size:
                    self._lru.popitem(last=False)

    def evict_pod(self, pod_id: int) -> None:
        empty = []
        for h, pods in self._lru.items():
            pods.discard(pod_id)
            if not pods:
                empty.append(h)
        for h in empty:
            del self._lru[h]

    # ---- queries -----------------------------------------------------
    def match_longest_prefix(self, hashes: list[int]) -> dict[int, int]:
        """Return ``{pod_id: matched_blocks}`` using greedy longest match.

        Stops as soon as a block is missed *globally* (no pod has it),
        exactly like the Go implementation: a pod's match length equals
        the number of consecutive prefix blocks it owns starting from
        block 0.
        """
        result: dict[int, int] = {}
        # Pods that have to remain in the running prefix (intersection).
        active_pods: set[int] | None = None

        for h in hashes:
            cached = self._lru.get(h)
            if not cached:
                break
            if active_pods is None:
                active_pods = set(cached)
            else:
                active_pods &= cached
                if not active_pods:
                    break
            for pod in active_pods:
                result[pod] = result.get(pod, 0) + 1
        return result
