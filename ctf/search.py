"""Cold-start search methods for the fixed CTF simulator.

Neither the feasibility reference nor census outcomes are imported here.
"""
from __future__ import annotations

import math
import random
import time

from .behavior import behavior_key, trace_signature
from .dsl import Program, SIZES, mutate, random_program, sizes_for_segments
from .env import evaluate
from .metrics import CountingEvaluator


COMMITTED_METHODS = ("random", "hill", "reinforce")
LEGACY_METHODS = COMMITTED_METHODS + ("reinforce_trace",)
ADDED_METHODS = ("hill_sideways", "cem", "behavior_random", "hill_trace_cache")
STUDY_METHODS = COMMITTED_METHODS + ADDED_METHODS
RESTART_AFTER = 30
CEM_BATCH = 64
CEM_ELITE_FRACTION = 0.20
CEM_SMOOTHING = 0.10


def run_legacy(method, seed, budget, restart_after=RESTART_AFTER, *,
               evaluator_fn=evaluate, segments=1, time_limit_seconds=None,
               observer=None, record_rows=True):
    """Original baseline decisions and RNG order, with optional wall-time stop."""
    timed_start = time.perf_counter() if time_limit_seconds is not None else None
    random.seed(seed)
    rng = random.Random(seed)
    sizes = sizes_for_segments(segments)
    learner = None
    if method in ("reinforce", "reinforce_trace"):
        import numpy as np, torch
        np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)
        if method == "reinforce":
            from .reinforce import Reinforce
            learner = Reinforce(sizes=sizes)
        else:
            from .reinforce_trace import TraceReinforce
            learner = TraceReinforce(sizes=sizes)
    evaluator = CountingEvaluator(budget, evaluator_fn)
    rows = []
    best_program, best_reward, best_success = None, float("-inf"), False
    first_success = None
    current_program, current_reward, failures = None, float("-inf"), 0
    start = timed_start if timed_start is not None else time.perf_counter()
    deadline = start + time_limit_seconds if time_limit_seconds is not None else None
    while (budget is None or evaluator.calls < budget) and (deadline is None or time.perf_counter() < deadline):
        i = evaluator.calls + 1
        if method == "random":
            program = random_program(rng, segments); result = evaluator(program)
        elif method == "hill":
            if current_program is None or failures >= restart_after:
                program = random_program(rng, segments); result = evaluator(program)
                current_program, current_reward, failures = program, result.reward, 0
            else:
                program = mutate(current_program, rng); result = evaluator(program)
                if result.reward > current_reward:
                    current_program, current_reward, failures = program, result.reward, 0
                else:
                    failures += 1
        elif method in ("reinforce", "reinforce_trace"):
            program, result = learner.sample_and_update(evaluator)
        else:
            raise ValueError(method)
        if result.reward > best_reward or (result.reward == best_reward and result.success and not best_success):
            best_program, best_reward, best_success = program, result.reward, result.success
        if result.success and first_success is None:
            first_success = evaluator.calls
        if observer is not None:
            observer(time.perf_counter() - start, evaluator.calls, i, program, result)
        if record_rows:
            rows.append({"method": method, "seed": seed, "evaluation": i, "program_id": program.id,
                         "choices": program.id, "reward": result.reward, "success": result.success,
                         "best_so_far": best_reward, "best_success": best_success})
    if time_limit_seconds is None and evaluator.calls != budget:
        raise RuntimeError(f"{method} made {evaluator.calls} calls, expected {budget}")
    summary = {"method": method, "seed": seed, "budget": budget, "evaluator_calls": evaluator.calls,
               "final_best_reward": best_reward,
               "best_success": best_success, "first_success_evaluation": first_success,
               "runtime_seconds": time.perf_counter() - start,
               "best_program_id": best_program.id if best_program else None,
               "best_program_text": best_program.text() if best_program else None}
    return rows, summary


def draw_categorical(probabilities, rng):
    remaining = rng.random()
    for i, probability in enumerate(probabilities):
        remaining -= probability
        if remaining < 0:
            return i
    return len(probabilities) - 1


def run_added(method, seed, budget, representatives=None, behavior_keys=None, *,
              evaluator_fn=evaluate, segments=1, time_limit_seconds=None,
              observer=None):
    """Run one newer baseline, charging every actual simulator invocation."""
    if method not in ADDED_METHODS:
        raise ValueError(method)
    start = time.perf_counter()
    deadline = start + time_limit_seconds if time_limit_seconds is not None else None
    rng = random.Random(seed)
    evaluator = CountingEvaluator(budget, evaluator_fn)
    sizes = sizes_for_segments(segments)
    current_program = None
    current_reward = float("-inf")
    failures = 0
    visited = set()
    rollout_cache = {}
    probabilities = [[1 / size] * size for size in sizes]
    best_return = float("-inf")
    best_success = False
    first_success = None
    proposals = hits = 0
    proposals_since_call = 0
    stop_reason = "evaluator_budget"
    if method == "behavior_random":
        if representatives is None:
            raise ValueError("behavior_random requires behavior representatives")
        seen_behaviors = set()
        if segments == 1:
            order = list(range(len(representatives)))
            rng.shuffle(order)
            if budget is not None and len(order) < budget:
                raise RuntimeError("Fewer distinct behaviors than the evaluation budget")
    while (budget is None or evaluator.calls < budget) and (deadline is None or time.perf_counter() < deadline):
        if method == "cem":
            batch = []
            batch_limit = min(CEM_BATCH, budget - evaluator.calls) if budget is not None else CEM_BATCH
            for _ in range(batch_limit):
                if deadline is not None and time.perf_counter() >= deadline:
                    break
                choices = tuple(draw_categorical(p, rng) for p in probabilities)
                program = Program(choices)
                proposals += 1
                result = evaluator(program)
                batch.append((program, result, rng.random()))
                if observer is not None:
                    observer(time.perf_counter() - start, evaluator.calls, proposals, program, result)
                if result.reward > best_return:
                    best_return = result.reward
                best_success |= result.success
                if result.success and first_success is None:
                    first_success = evaluator.calls
            if not batch:
                break
            elite_count = max(1, math.ceil(CEM_ELITE_FRACTION * len(batch)))
            elites = sorted(batch, key=lambda item: (-item[1].reward, item[2]))[:elite_count]
            probabilities = [[(1 - CEM_SMOOTHING) *
                              sum(program.choices[slot] == choice for program, _, _ in elites) / elite_count
                              + CEM_SMOOTHING / size for choice in range(size)]
                             for slot, size in enumerate(sizes)]
            continue
        calls_before = evaluator.calls
        if method == "behavior_random":
            if segments == 1:
                if proposals >= len(order):
                    stop_reason = "behavior_space_exhausted"
                    break
                selected = (order[proposals],)
            else:
                selected = tuple(rng.randrange(len(representatives)) for _ in range(segments))
                while selected in seen_behaviors:
                    selected = tuple(rng.randrange(len(representatives)) for _ in range(segments))
                seen_behaviors.add(selected)
            program = Program(tuple(choice for index in selected for choice in representatives[index]))
            proposals += 1
            result = evaluator(program)
        else:
            restart = current_program is None or failures >= RESTART_AFTER
            program = random_program(rng, segments) if restart else mutate(current_program, rng)
            proposals += 1
            previously_seen = program.choices in visited
            if method == "hill_sideways":
                visited.add(program.choices)
            if method == "hill_trace_cache":
                key = behavior_key(program.choices)
                result = next((bucket[key & mask] for mask, bucket in rollout_cache.items()
                               if key & mask in bucket), None)
                if result is None:
                    result = evaluator(program, trace=True)
                    mask, expected = trace_signature(result, segments)
                    rollout_cache.setdefault(mask, {})[expected] = result
                    proposals_since_call = 0
                else:
                    hits += 1
                    proposals_since_call += 1
            else:
                result = evaluator(program)
            if restart:
                current_program, current_reward, failures = program, result.reward, 0
            elif result.reward > current_reward:
                current_program, current_reward, failures = program, result.reward, 0
            elif method == "hill_sideways" and result.reward == current_reward and not previously_seen:
                current_program, current_reward, failures = program, result.reward, 0
            else:
                failures += 1
        if result.reward > best_return:
            best_return = result.reward
        best_success |= result.success
        if result.success and first_success is None:
            first_success = evaluator.calls
        if observer is not None and evaluator.calls > calls_before:
            observer(time.perf_counter() - start, evaluator.calls, proposals, program, result)
        if method == "hill_trace_cache" and behavior_keys is not None and proposals_since_call >= 1000:
            if all(any(key & mask in bucket for mask, bucket in rollout_cache.items())
                   for key in behavior_keys):
                stop_reason = "all_dsl_behaviors_covered_by_evaluated_traces"
                break
            proposals_since_call = 0
    if stop_reason == "evaluator_budget" and deadline is not None and time.perf_counter() >= deadline:
        stop_reason = "time_limit"
    return {"method": method, "seed": seed, "budget": budget, "evaluator_calls": evaluator.calls,
            "candidate_proposals": proposals, "cache_hits": hits,
            "first_success_evaluation": first_success, "best_success": best_success,
            "best_return": best_return, "runtime_seconds": time.perf_counter() - start,
            "stop_reason": stop_reason}
