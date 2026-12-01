# Causal CTF benchmark

This package is an in-memory, deterministic policy-construction benchmark. It
is separate from the fixed chain (`ctf/`) and the earlier evidence benchmark
(`ctf/evidence/`). Every `evaluate` call resets the same scenario. There is no
network access and the actions are abstract simulator operations.

## Scenario and observations

`Scenario(levels=2, instance_seed=0, reward_mode="milestones")` has
`3 * levels + 1` hosts: a hub and two branches at each level, followed by one
goal host. The action limit per evaluation is `32 * levels + 8`. All optimizer
seeds use the same hidden instance when `instance_seed` is fixed.

The policy receives an immutable `Observation` with these fields:

| Field | Type and values | Meaning |
| --- | --- | --- |
| `host`, `level`, `levels` | `int` | Current host index, zero-based level, total levels |
| `location` | `str`: `hub`, `left`, `right`, `goal` | Current location |
| `hub_a`, `hub_b` | `int | None`: 0, 1, or unknown | Two hub clues, each revealed by its probe |
| `left_done`, `right_done`, `branch_done`, `key_ready`, `gate_open` | `bool` | Current-level progress notebook |
| `service`, `config` | `int | None`: 0, 1, 2, or unknown | Branch entry clues revealed in order |
| `access` | `int`: 0, 1, 2 | None, user, or root |
| `local_a`, `local_b` | `int | None`: 0, 1, 2, or unknown | Local escalation clues, revealed together |
| `stash` | `bool | None` | Whether user access suffices to collect this branch artifact |
| `prepared` | `int | None`: 0, 1, or unset | Chosen, persistent preparation |
| `last_feedback` | `str` | Public feedback from the previous action |

The hidden instance contains a source-side choice for each hub-clue pair, an
entry method for each `(service, config)` pair, and a preparation and
escalation method for each `(local_a, local_b)` pair. These choices are shared
across levels. Branch clues are sampled per level, so later levels may
exercise mappings that earlier levels did not. The hidden maps are never in
observations or traces.

## Causal sequence

1. At a hub, `probe_hub_a` and `probe_hub_b` reveal two clues. Their pair
   determines which branch is the source of a key. The other branch cannot be
   entered before the source artifact is collected.
2. `move_left` or `move_right` enters a branch. `scan` reveals its service;
   `inspect_config` reveals its configuration only after scanning. Then the
   appropriate `enter(0|1|2)` grants user access.
3. `inspect_local` under user access reveals two local clues and the presence
   of a stash. On a stash branch, `collect` works at user level. Otherwise
   `prepare(0|1)` sets persistent branch state, then the correct
   `escalate(0|1|2)` grants root access, after which `collect` works.
4. The source artifact activates the key. Both branch artifacts are required
   for `open_gate` at the hub; `move_forward` then reaches the next level or
   goal. `collect` at the goal sets the `success` flag.

An invalid action or unmet prerequisite returns `no_progress`. A wrong entry
method, missing key, and wrong escalation combination can therefore have the
same public feedback. `prepare` reports that it was applied, but does not say
whether it is the correct preparation. It cannot be changed on that branch
within the evaluation. The policy must infer the cause of failure from the
visible history and comparisons across executions.

The default `milestones` reward gives small one-time bonuses for evidence,
access, artifacts, and opened gates. `terminal` gives only a step cost and the
goal reward. **Success is the evaluator's `success` flag**, independent of
reward. Traces contain observation, action, public feedback, immediate reward,
and next observation, with no hidden maps.

## DSL and search calibration

`Program` is a stateless ordered decision list with up to 48 rules. Each rule
tests up to three positive or negated observation facts and emits one action.
The first matching rule fires, otherwise the default action fires. Facts
include locations, known evidence and categorical values, progress, access,
preparation, and public feedback. There is no mutable DSL variable; the
observation notebook persists within an evaluation. `Program.from_choices`
and `slot_sizes` provide categorical slots for full-program constructors.

`structured.py` supplies a stronger 31-choice constructor: four binary
source-side decisions, nine ternary entry decisions, nine binary preparation
decisions, and nine ternary escalation decisions. It knows the action order and
both artifact routes but does not read the hidden instance. `pilot.py` tests
uniform random strategies and sideways hill climbing with restarts under a
fixed number of actual evaluator calls. Each call is charged, including
repeated strategies. The feasibility witness in `validation.py` uses hidden
maps solely to check that the DSL can solve an instance; search must not import
it or `_instance`.

From the repository root:

```sh
PYTHONDONTWRITEBYTECODE=1 python -m ctf.causal.validation
PYTHONDONTWRITEBYTECODE=1 python -m unittest tests.test_ctf_causal -q
PYTHONDONTWRITEBYTECODE=1 python -m ctf.causal.pilot \
  --levels 1 2 4 8 --instance-seeds 0 \
  --optimizer-seeds 0 1 2 3 4 5 6 7 8 9 \
  --modes milestones --methods random sideways_hill \
  --calls 500 --restart-after 30 --output results/ctf_causal_pilot
```

The pilot is a calibration of two nonlearned methods, not a surrogate-model
comparison. Its settings and per-seed metrics are saved in
`results/ctf_causal_pilot/`.
