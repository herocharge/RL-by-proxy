"""DSL-only behavior equivalence and deterministic rollout signatures."""
from __future__ import annotations

import time
from itertools import product

from .dsl import ACTIONS, SENSORS, SIZES


# A complete mapping has one two-bit action for each Boolean observation.
OBSERVATIONS = tuple(product((False, True), repeat=len(SENSORS)))
FULL_MASK = (1 << (2 * len(OBSERVATIONS))) - 1
PREDICATE_MASKS = tuple(
    sum(3 << (2 * i) for i, obs in enumerate(OBSERVATIONS)
        if (obs[p] if p < len(SENSORS) else not obs[p - len(SENSORS)]))
    for p in range(len(SENSORS) * 2)
)
ACTION_PATTERNS = tuple(
    sum(action << (2 * i) for i in range(len(OBSERVATIONS)))
    for action in range(len(ACTIONS))
)


def _segment_key(choices):
    key = ACTION_PATTERNS[choices[8]]
    for slot in (6, 4, 2, 0):
        mask = PREDICATE_MASKS[choices[slot]]
        key = (key & (FULL_MASK ^ mask)) | (ACTION_PATTERNS[choices[slot + 1]] & mask)
    return key


def behavior_key(choices):
    """Encode every segment's complete observation-to-action mapping."""
    return sum(_segment_key(choices[offset:offset + len(SIZES)]) << (32 * segment)
               for segment, offset in enumerate(range(0, len(choices), len(SIZES))))


def behavior_groups():
    """Return one lexicographic representative per behavior, plus grouping time."""
    start = time.perf_counter()
    representatives = {}
    for choices in product(*(range(size) for size in SIZES)):
        representatives.setdefault(_segment_key(choices), choices)
    return list(representatives.values()), time.perf_counter() - start


def trace_signature(result, segments: int = 1):
    """Actions and observations needed to reproduce a completed rollout."""
    mask = expected = 0
    for record in result.trace:
        obs = record["observation"]
        obs_id = sum(int(obs[sensor]) << (len(SENSORS) - 1 - i)
                     for i, sensor in enumerate(SENSORS))
        host = record["state_before"]["host"]
        segment = min(host // 3, segments - 1)
        bits = 3 << (32 * segment + 2 * obs_id)
        mask |= bits
        expected = (expected & ~bits) | (ACTIONS.index(record["action"]) << (32 * segment + 2 * obs_id))
    return mask, expected
