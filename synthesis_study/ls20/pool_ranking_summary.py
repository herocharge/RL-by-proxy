"""Compare the frozen LS20 deployment choices with an exact within-pool random choice."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

from .level_two_summary import read
from .pool_ranking import HORIZONS, OUT, SEEDS, SIZE
from .trace_diagnosis import write_csv

METRICS = (
    "real_return",
    "level1_clears",
    "level2_clears",
    "new_transitions",
    "new_transitions_first25",
    "real_actions",
)


def measures(event):
    return dict(
        real_return=event["real_return"],
        level1_clears=int(event["real_return"] >= 1),
        level2_clears=int(event["success"]),
        new_transitions=event["new_transitions"],
        new_transitions_first25=event["new_transitions_first25"],
        real_actions=len(event["trace"]),
    )


def random_interval(values):
    # Integer convolution gives the exact distribution of the sum for one draw in each pool.
    sums = Counter({0: 1})
    for pool in values:
        addends = Counter(pool)
        updated = Counter()
        for x, n in sums.items():
            for y, m in addends.items():
                updated[x + y] += n * m
        sums = updated
    total = sums.total()
    cdf = 0
    quantiles = []
    for value, mass in sorted(sums.items()):
        cdf += mass
        while len(quantiles) < 2 and 40 * cdf >= (1, 39)[len(quantiles)] * total:
            quantiles.append(value)
        if len(quantiles) == 2:
            return quantiles
    raise ValueError("Empty distribution")


def summarize(out):
    candidates, per_pool, cohorts = [], [], defaultdict(list)
    counts = Counter()
    for seed in SEEDS:
        manifest = json.loads((out / "pools" / f"seed_{seed}.json").read_text())
        events = list(read(out / "executions" / f"seed_{seed}.jsonl.gz"))
        assert len(events) == SIZE * len(manifest["pools"])
        counts["distinct_pools"] += len(manifest["pools"])
        counts["diagnostic_real_executions"] += len(events)
        counts["diagnostic_real_actions"] += sum(len(e["trace"]) for e in events)
        counts["diagnostic_level2_clears"] += sum(e["success"] for e in events)
        counts["original_choices_reexecuted"] += len(manifest["pools"])
        for pos, p in enumerate(manifest["pools"]):
            n = p["execution"]
            records = events[SIZE * pos : SIZE * (pos + 1)]
            assert [(e["decision"], e["slot"], e["program"]) for e in records] == [
                (n, i, program) for i, program in enumerate(p["programs"])
            ]
            ys = [measures(e) for e in records]
            ranks = {h: p["forecasts"][str(h)]["ranking"] for h in HORIZONS}
            picks = {h: r[0] for h, r in ranks.items()}
            for i, y in enumerate(ys):
                row = dict(
                    seed=seed, decision=n, groups=" ".join(p["groups"]), slot=i, **y
                )
                for h in HORIZONS:
                    f = p["forecasts"][str(h)]
                    row.update(
                        {
                            f"rank_h{h}": ranks[h].index(i) + 1,
                            f"score_h{h}": f["scores"][i],
                            f"predicted_return_h{h}": f["predicted_returns"][i],
                        }
                    )
                candidates.append(row)
            for group in p["groups"]:
                key = dict(group=group, seed=seed, decision=n)
                uniform = {k: mean(y[k] for y in ys) for k in METRICS}
                returns = [y["real_return"] for y in ys]
                pairs = [
                    (i, j)
                    for i in range(SIZE)
                    for j in range(SIZE)
                    if returns[i] > returns[j]
                ]
                entry = dict(
                    **key,
                    distinct_programs=len(set(p["programs"])),
                    rewarded_slots=sum(r > 0 for r in returns),
                    original_choice=p["original_choice"],
                )
                for h in HORIZONS:
                    entry[f"choice_h{h}"] = picks[h]
                    entry[f"reward_pair_concordance_h{h}"] = (
                        mean(ranks[h].index(i) < ranks[h].index(j) for i, j in pairs)
                        if pairs
                        else None
                    )
                for a, b in combinations(HORIZONS, 2):
                    entry[f"same_trace_h{a}_h{b}"] = int(
                        records[picks[a]]["trace"] == records[picks[b]]["trace"]
                    )
                for k in METRICS:
                    entry[f"random_{k}"] = uniform[k]
                    for h in HORIZONS:
                        entry[f"h{h}_{k}"] = ys[picks[h]][k]
                per_pool.append(entry)
                cohorts[group].append((seed, ys, picks))
    write_csv(out / "candidates.csv", candidates)
    write_csv(out / "per_pool.csv", per_pool)

    totals, by_seed, agreements, intervals = [], [], [], []
    for group, pools in cohorts.items():
        for seed in [*SEEDS, None]:
            items = [(ys, picks) for s, ys, picks in pools if seed is None or s == seed]
            if not items:
                continue
            for policy in ("random", *HORIZONS):
                row = dict(group=group, seed=seed, policy=policy, pools=len(items))
                for k in METRICS:
                    row[k] = sum(
                        mean(y[k] for y in ys)
                        if policy == "random"
                        else ys[picks[policy]][k]
                        for ys, picks in items
                    )
                if seed is None:
                    del row["seed"]
                    totals.append(row)
                else:
                    by_seed.append(row)
        for a, b in combinations(HORIZONS, 2):
            selected = [r for r in per_pool if r["group"] == group]
            agreements.append(
                dict(
                    group=group,
                    horizon_a=a,
                    horizon_b=b,
                    pools=len(pools),
                    same_slot=sum(p[a] == p[b] for _, _, p in pools),
                    same_real_return=sum(
                        ys[p[a]]["real_return"] == ys[p[b]]["real_return"]
                        for _, ys, p in pools
                    ),
                    same_real_trace=sum(r[f"same_trace_h{a}_h{b}"] for r in selected),
                )
            )
        for metric in ("level1_clears", "new_transitions"):
            low, high = random_interval([[y[metric] for y in ys] for _, ys, _ in pools])
            intervals.append(
                dict(
                    group=group,
                    metric=metric,
                    random_total_q025=low,
                    random_total_q975=high,
                )
            )
    write_csv(out / "totals.csv", totals)
    write_csv(out / "per_seed.csv", by_seed)
    write_csv(out / "choice_agreement.csv", agreements)
    write_csv(out / "random_reference.csv", intervals)
    counts["forecast_rollouts"] = len(candidates) * len(HORIZONS)
    counts["original_search_budget_per_seed"] = 4096
    counts["original_search_executions_in_five_archives"] = 4096 * len(SEEDS)
    (out / "execution_counts.json").write_text(
        json.dumps(dict(counts), indent=2) + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    summarize(p.parse_args().out)


if __name__ == "__main__":
    main()
