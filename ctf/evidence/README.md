# Evidence-driven CTF benchmark

This is a separate deterministic benchmark. The earlier `ctf` simulator and
its measured results remain unchanged. Each evaluation resets a scenario;
optimizer seeds can be compared on the same `Scenario(num_hosts, instance_seed)`.

## Mechanics

Each host has a hidden service type, configuration type, local method, and
possible user-level route leak. `scan` reveals the service; `inspect_config`
reveals configuration after scanning. Their combination determines which typed
`enter(method)` action works. A user foothold allows `inspect_local`, which
reveals the applicable `escalate(method)` and whether a route token can be
collected at user level. A root shell is the other route to the token. `pivot`
requires that token; `collect` on the final host requires root and captures the
flag. Wrong actions give visible feedback. Observed evidence persists on its
host for the rest of the evaluation.

The policy sees the current host number, its accumulated evidence, its access
level, route readiness, and last-action feedback. Traces contain only these
visible facts, actions, rewards, and feedback. Hidden host profiles are never
included. The policy is one shared ordered decision list of up to 18 rules.
Each rule can combine two positive or negative facts, and actions have typed
method arguments. This keeps program size fixed as the host count grows.
`Program.from_choices` and `slot_sizes` expose fixed categorical slots for
later CEM or partial-program construction. The example feasibility witness is
isolated in `validation.py` and is not imported by search code.

The fully general decision-list sampler is deliberately broad and provides a
poor cold-start distribution. `structured.py` supplies a stronger 13-choice
construction grammar: nine entry methods indexed by the two public clues,
three escalation methods indexed by local evidence, and a user-level shortcut
choice. It compiles these choices to the same shared DSL. The grammar knows the
workflow but not the methods that work on an instance. `pilot.py` compares
uniform random and sideways hill search over this grammar. Neither imports the
validation witness or hidden host profiles.

The `milestones` reward mode gives small one-time rewards for new evidence and
access; `terminal` keeps only the step cost and final reward. Success is always
the evaluator's explicit flag, independent of reward mode.

## Validate

From the repository root:

```sh
PYTHONDONTWRITEBYTECODE=1 python -m ctf.evidence.validation
PYTHONDONTWRITEBYTECODE=1 python -m unittest tests.test_ctf_evidence -q
PYTHONDONTWRITEBYTECODE=1 python -m ctf.evidence.pilot \
  --hosts 12 24 --instance-seeds 0 --optimizer-seeds 0 1 2 3 4 \
  --modes terminal milestones --methods random sideways_hill --calls 1000 \
  --output results/ctf_evidence_pilot
```

Validation tests a shared policy on 3, 6, 12, and 24 hosts over three fixed
instances, including user-level shortcuts. It establishes representability;
it is not a search baseline or a claim of sample efficiency. The exploratory
pilot is documented in `results/ctf_evidence_pilot/report.md`. A model-based
comparison should use the same real-evaluator-call and thinking budgets, with
optimizer seed and instance seed reported separately.
