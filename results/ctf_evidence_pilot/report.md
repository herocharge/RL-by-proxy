# Evidence-driven benchmark: search calibration

## Purpose and protocol

This is a calibration of the new environment and **structured 13-choice
constructor**, not a surrogate comparison. The constructor supplies the
prerequisite workflow and leaves nine entry choices, three escalation choices,
and a user-level shortcut choice for search. Both methods use the same grammar.
The validation witness and hidden host profiles are excluded from candidate
selection. Each optimizer seed starts fresh on instance seed 0; a real
`evaluate` call is charged for every proposed program, including repeats.
Runs stop at the first evaluator-confirmed success or 1,000 calls. There is no
wall-time cutoff. `terminal` reward has the step cost and flag reward;
`milestones` also rewards newly observed evidence and access.

## Exploratory results

First solutions out of five optimizer seeds, with median best host reached:

| Hosts | Reward | Random | Sideways hill |
|---:|---|---:|---:|
| 12 | Terminal | 0/5 (3) | 0/5 (3) |
| 12 | Milestones | 0/5 (3) | 5/5 (11) |
| 24 | Terminal | 0/5 (4) | 0/5 (3) |
| 24 | Milestones | 0/5 (4) | 5/5 (23) |

For sideways hill with milestone rewards, the first solution calls were
**178–403** at 12 hosts and **119–525** at 24 hosts. The exact first calls,
best returns, wall times, and per-seed outcomes are in `per_seed.csv`; call
thresholds and 95% Wilson intervals are in `success_curve.csv`. With only five
seeds, the 95% interval is about 57–100% for 5/5 and 0–43% for 0/5.

The grammar makes the task reachable by local search when intermediate progress
is rewarded, while terminal-only reward leaves a substantial exploration
problem under this call budget. A single shared policy serves every host, so
adding hosts lengthens the trajectory without increasing the 13 strategy
choices. Similar first-solution calls at 12 and 24 hosts should not be read as
evidence that longer episodes are generally easy. These runs use one fixed
instance and do not establish a surrogate advantage or cross-instance
generalization.

## Reproduce

From the repository root:

```sh
PYTHONDONTWRITEBYTECODE=1 python -m ctf.evidence.pilot \
  --hosts 12 24 --instance-seeds 0 --optimizer-seeds 0 1 2 3 4 \
  --modes terminal milestones --methods random sideways_hill --calls 1000 \
  --output results/ctf_evidence_pilot
PYTHONDONTWRITEBYTECODE=1 python -m ctf.evidence.validation
PYTHONDONTWRITEBYTECODE=1 python -m unittest tests.test_ctf_evidence -q
```

`settings.json` records the exact pilot configuration. `per_seed.csv` keeps
unsolved seeds in the denominator and records actual evaluator calls.
