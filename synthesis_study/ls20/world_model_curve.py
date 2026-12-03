"""Score the timed search's original predictions before learning each real trace."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from ..upstream import release
from .environment import make_dsl
from .exploration_model import Ensemble
from .level_two import METHODS
from .level_two_summary import read
from .trace_diagnosis import imagined_trace, write_csv


@dataclass
class Errors:
    actions: int = 0
    observation_errors: int = 0
    wrong_bits: int = 0
    persistence_errors: int = 0
    reward_positives: int = 0
    predicted_positives: int = 0
    true_positives: int = 0
    terminal_errors: int = 0
    true_terminals: int = 0
    detected_terminals: int = 0

    def add(self, prediction, before, outcome, count=1):
        obs, reward, done = outcome
        pred, pred_reward, pred_done = prediction
        self.actions += count
        self.observation_errors += count * (pred != obs)
        self.wrong_bits += count * (pred ^ obs).bit_count()
        self.persistence_errors += count * (before != obs)
        self.reward_positives += count * bool(reward)
        self.predicted_positives += count * bool(pred_reward)
        self.true_positives += count * bool(pred_reward and reward)
        self.terminal_errors += count * (pred_done != done)
        self.true_terminals += count * done
        self.detected_terminals += count * (done and pred_done)


def transitions(trace, memory):
    history = ()
    level = 1
    for before, action, after, reward, done in trace:
        yield (history, before, action), (after, reward, done), level
        history = (history + ((before, action),))[-memory:]
        level += int(reward)


def fixed_probe(archive, split_seconds, memory):
    earlier_programs = set()
    counts = Counter()
    held_programs = set()
    held_n = 0
    for e in read(archive):
        if e["elapsed_seconds"] < split_seconds:
            earlier_programs.add(e["program"])
        elif e["program"] not in earlier_programs:
            held_n += 1
            held_programs.add(e["program"])
            counts.update(transitions(e["trace"], memory))
    return counts, held_n, len(held_programs)


def checkpoint(model, probe, minute, trained):
    err = Errors()
    no_history_errors = two_step_errors = 0
    for (key, outcome, _), n in probe.items():
        prediction, _ = model.predict(*key)
        err.add(prediction, key[1], outcome, n)
        history, before, action = key
        without_history, _ = model.predict((), before, action)
        with_two_steps, _ = model.predict(history[-2:], before, action)
        no_history_errors += n * (without_history[0] != outcome[0])
        two_step_errors += n * (with_two_steps[0] != outcome[0])
    return dict(
        minute=minute,
        trained_executions=trained,
        **asdict(err),
        no_history_errors=no_history_errors,
        two_step_errors=two_step_errors,
    )


def score(summary, dsl):
    meta = json.loads(summary.read_text())
    assert meta["variant"] == "disagreement4" and meta["time_budget_seconds"] == 600
    archive = summary.with_suffix(".jsonl.gz")
    settings = METHODS[meta["variant"]][1]
    model = Ensemble(
        meta["seed"] + 907, settings.ensemble_size, settings.history_length
    )
    probe, held_n, held_distinct = fixed_probe(archive, 540, model.history_length)
    fixed = []
    errors = defaultdict(Errors)
    programs = defaultdict(Counter)
    rewards = []
    previous_zeros = {}
    trained = 0
    for e in read(archive):
        minute = min(10, int(e["elapsed_seconds"] // 60) + 1)
        while len(fixed) < minute:
            fixed.append(checkpoint(model, probe, len(fixed), trained))
        counts = programs[minute]
        counts["programs"] += 1
        tr = e["trace"]
        program = dsl.parse_str_to_node(e["program"])
        imagined, predicted_score = imagined_trace(program, model)
        choice = e["choice"]
        assert len(imagined) == e["imagined_lengths"][choice]
        assert predicted_score == e["imagined_scores"][choice]
        for horizon in (5, 25):
            if len(tr) >= horizon:
                counts[f"eligible_{horizon}"] += 1
                matched = imagined[:horizon] == [(t[1], t[2]) for t in tr[:horizon]]
                counts[f"matched_{horizon}"] += matched
        reward_pred = e["imagined_rewards"][choice] > 0
        reward_within = any(t[3] for t in tr[:25])
        counts["forecast_positive"] += reward_pred
        counts["reward_by_25"] += reward_within
        counts["correct_positive_by_25"] += reward_pred and reward_within
        new_zeros = {}
        for step, (key, outcome, level) in enumerate(
            transitions(tr, model.history_length), 1
        ):
            prediction, _ = model.predict(*key)
            errors[minute, level].add(prediction, key[1], outcome)
            if outcome[1]:
                other = previous_zeros.get(key)
                rewards.append(
                    dict(
                        execution=e["execution"],
                        step=step,
                        predicted_reward=prediction[1],
                        history=json.dumps(key[0]),
                        observation=key[1],
                        action=key[2],
                        earlier_zero_execution=other[0] if other else None,
                        earlier_zero_step=other[1] if other else None,
                        uses_sensors="changedColor" in e["program"],
                    )
                )
            elif key not in previous_zeros:
                new_zeros.setdefault(key, (e["execution"], step))
        previous_zeros.update(new_zeros)
        # All diagnostic reads above use a fixed model; only this call trains it.
        model.learn(tr)
        trained += 1
    out = summary.parent
    rows = [
        dict(minute=m, level=level, **asdict(err))
        for (m, level), err in sorted(errors.items())
    ]
    assert sum(r["actions"] for r in rows) == meta["actions"]
    assert (
        sum(p["programs"] for p in programs.values()) == meta["executions"] == trained
    )
    assert sum(len(m.tables) for m in model.members) == meta["context_entries"]
    write_csv(out / "world_model_online.csv", rows)
    write_csv(out / "world_model_fixed.csv", fixed)
    write_csv(
        out / "world_model_rollouts.csv",
        [dict(minute=m, **counts) for m, counts in sorted(programs.items())],
    )
    if rewards:
        write_csv(out / "world_model_reward_events.csv", rewards)
    print(
        f"Fixed final-minute probe: {held_n} executions, {held_distinct} distinct programs, {fixed[0]['actions']} actions."
    )
    return rows, fixed, programs


def plot(rows, fixed, programs, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    live = defaultdict(Counter)
    for r in rows:
        live[r["minute"]].update(
            {k: v for k, v in r.items() if k not in ("minute", "level")}
        )
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.35), layout="constrained")
    fig.suptitle(
        "LS20 world-model prediction error · seed 4",
        fontweight="bold",
        x=0.03,
        ha="left",
    )
    left, right = axes
    left.set_title("Same final-minute programs", loc="left")
    left.plot(
        [r["minute"] for r in fixed],
        [r["observation_errors"] / r["actions"] for r in fixed],
        "o-",
        color="#17647c",
        label="Current input + four previous steps",
    )
    left.plot(
        [r["minute"] for r in fixed],
        [r["no_history_errors"] / r["actions"] for r in fixed],
        "^:",
        color="#826398",
        label="Current input only",
    )
    left.axhline(
        fixed[0]["persistence_errors"] / fixed[0]["actions"],
        ls="--",
        color="#785a44",
        label="Repeat current observation",
    )
    left.set_xlabel("Minutes of training completed")
    right.set_title("Newly executed programs", loc="left")
    minutes = sorted(live)
    right.plot(
        minutes,
        [live[m]["observation_errors"] / live[m]["actions"] for m in minutes],
        "o-",
        color="#17647c",
        label="Next observation",
    )
    right.plot(
        minutes,
        [1 - programs[m]["matched_5"] / programs[m]["eligible_5"] for m in minutes],
        "s--",
        color="#b35426",
        label="First 5 actions and observations",
    )
    right.set_xlabel("Minute of search")
    for ax in axes:
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylabel("Prediction error")
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.legend(frameon=False, loc="upper right", fontsize=9)
    left.set_xticks([0, 1, 3, 5, 7, 9])
    right.set_xticks([1, 2, 4, 6, 8, 10])
    fig.savefig(destination, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--upstream", type=Path, required=True)
    args = parser.parse_args()
    with release(args.upstream):
        rows, fixed, programs = score(args.summary, make_dsl())
    plot(rows, fixed, programs, args.summary.parent / "world_model_loss.png")
