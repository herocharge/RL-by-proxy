"""Replay one logged program per task with the published evaluator alone."""

import argparse
import gzip
import json
from math import isclose

from .common import OUT, PROTOCOL
from .upstream import release


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", required=True)
    args = parser.parse_args()
    with gzip.open(OUT / "karel_baseline.jsonl.gz", "rt") as f:
        candidates = [json.loads(line) for line in f]
    checks = []
    with release(args.upstream) as (_, _, configs):
        from prog_policies.karel import KarelDSL
        from prog_policies.karel_tasks import get_task_cls

        dsl = KarelDSL()
        for cfg in configs:
            name = cfg["task_cls_name"]
            # Prefer high return and then many actions, exercising nontrivial traces.
            chosen = max(
                (c for c in candidates if c["task"] == name),
                key=lambda c: (
                    c["mean_return"],
                    sum(len(e["trace"]) for e in c["episodes"]),
                ),
            )
            program = dsl.parse_str_to_node(chosen["program"])
            for episode in chosen["episodes"]:
                task = get_task_cls(name)(cfg["env_args"], episode["start"])
                actual = float(task.evaluate_program(program))
                checks.append(
                    dict(
                        task=name,
                        seed=chosen["seed"],
                        execution=chosen["execution"],
                        start=episode["start"],
                        expected=episode["reward"],
                        replay=actual,
                    )
                )
    (OUT / "validation.json").write_text(json.dumps(checks, indent=2) + "\n")
    assert len(checks) == len(configs) * len(PROTOCOL["karel"]["starts"])
    assert all(isclose(c["expected"], c["replay"], abs_tol=1e-9) for c in checks)
    print(f"{len(checks)} uninstrumented executions matched the recorded returns")


if __name__ == "__main__":
    main()
