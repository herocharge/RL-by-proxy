"""Characterize the fixed-maze program space: enumerate all programs, report the
reward distribution, and plot why outcome-only learning gets trapped.

Pure-Python enumeration + matplotlib (no torch). Run:
    python difficulty_analysis.py --figure handoff/figures/difficulty.png
"""
import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path

from dsl import Program
from environment import evaluate


def enumerate_space():
    rewards = []
    hist = Counter()
    successful = 0
    best_reward, best_program = float("-inf"), None
    for pairs in product(range(18), repeat=4):
        for default in range(3):
            choices = []
            for pair in pairs:
                choices.extend(divmod(pair, 3))
            choices.append(default)
            result = evaluate(Program(tuple(choices)))
            rewards.append(result.reward)
            hist[round(result.reward, 3)] += 1
            successful += result.success
            if result.reward > best_reward:
                best_reward, best_program = result.reward, Program(tuple(choices))
    return rewards, hist, successful, best_reward, best_program


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--figure", type=Path, default=Path("handoff/figures/difficulty.png"))
    parser.add_argument("--stats", type=Path, default=Path("results/difficulty_stats.json"))
    args = parser.parse_args()

    rewards, hist, successful, best_reward, best_program = enumerate_space()
    n = len(rewards)
    plateau = hist[0.4]  # all three checkpoints, never reaches the goal
    p_success = successful / n
    stats = {
        "programs_enumerated": n,
        "goal_reaching_programs": successful,
        "goal_reaching_fraction": p_success,
        "best_reward": best_reward,
        "best_program": best_program.id,
        "plateau_0p4_programs": plateau,
        "plateau_fraction": plateau / n,
        "plateau_over_goal_ratio": plateau / successful,
        "mean_reward": sum(rewards) / n,
        "random_search_success_prob": {b: 1 - (1 - p_success) ** b for b in (25, 100, 500, 2000)},
        "expected_draws_to_first_success": round(1 / p_success),
    }
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    args.stats.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = sorted(hist)
    values = [hist[k] for k in keys]
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    bars = ax.bar(range(len(keys)), values, width=0.9, color="0.6")
    for i, k in enumerate(keys):
        if abs(k - 0.4) < 1e-9:
            bars[i].set_color("tab:orange")
        if k >= best_reward - 1e-9:
            bars[i].set_color("tab:green")
    ax.set_yscale("log")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([f"{k:g}" for k in keys], rotation=90, fontsize=6)
    ax.set_xlabel("Program return")
    ax.set_ylabel("Number of programs (log scale)")
    ax.set_title("Return distribution over all 314,928 programs")
    ax.annotate(f"checkpoint plateau\n{plateau:,} programs ({plateau/n:.1%})",
                xy=(keys.index(0.4), plateau), xytext=(0.45, 0.8), textcoords="axes fraction",
                arrowprops=dict(arrowstyle="->", color="tab:orange"), color="tab:orange", fontsize=8)
    ax.annotate(f"goal-reaching\n{successful} programs ({p_success:.2%})",
                xy=(len(keys) - 1, values[-1]), xytext=(0.7, 0.45), textcoords="axes fraction",
                arrowprops=dict(arrowstyle="->", color="tab:green"), color="tab:green", fontsize=8)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=200)
    plt.close(fig)
    print(f"\nFigure written to {args.figure}")


if __name__ == "__main__":
    main()
