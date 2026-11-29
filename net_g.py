"""Ground-truth structure of the target distribution: host fingerprints and the
fixed fingerprint -> exploit mapping g, with a declared complexity knob.

Each host exposes a d-bit fingerprint. The exploit that works on it is g(fp),
a function FIXED across the whole distribution that the constructor must learn.
g's complexity is set by `order`: g's code bits are parities (XORs) of `order`
fingerprint bits each.
  - order 1  -> each code bit is a single fingerprint bit; g is a smooth,
               low-dimensional function that nearest-neighbor / linear probes
               learn and generalize (so a learned constructor is NOT justified);
  - high order -> g is a high-order parity; local methods cannot generalize from
               a sample (so learning g IS justified).
`order` is therefore the x-axis of "how much structure", and the NN / enumerate
honesty checks are interpretable only relative to it.
"""
from __future__ import annotations

import math
import random

D_BITS = 8
NUM_EXPLOITS = 4


def _parity(x: int, mask: int) -> int:
    return bin(x & mask).count("1") & 1


class GroundTruthG:
    def __init__(self, order: int, d: int = D_BITS, num_exploits: int = NUM_EXPLOITS, seed: int = 1):
        self.d = d
        self.num_exploits = num_exploits
        self.order = order
        self.code_bits = max(1, math.ceil(math.log2(num_exploits)))
        rng = random.Random(seed)
        o = max(1, min(order, d))
        self.masks = []
        for _ in range(self.code_bits):
            mask = 0
            for b in rng.sample(range(d), o):
                mask |= (1 << b)
            self.masks.append(mask)

    def __call__(self, fingerprint: int) -> int:
        code = 0
        for mask in self.masks:
            code = (code << 1) | _parity(fingerprint, mask)
        return code % self.num_exploits

    def all_labels(self) -> dict[int, int]:
        return {fp: self(fp) for fp in range(1 << self.d)}


def random_fingerprint(rng: random.Random, d: int = D_BITS) -> int:
    return rng.randrange(1 << d)
