"""Check reward predictions on actual histories, before training on the program being checked."""

from collections import Counter

from .exploration_model import Ensemble
from .level_two import DEST, METHODS
from .level_two_summary import read
from .trace_diagnosis import write_csv


def diagnose(method, seed):
    settings = METHODS[method][1]
    model = Ensemble(seed + 907, settings.ensemble_size, settings.history_length)
    counts = Counter()
    seen_positive = False
    for e in read(DEST / "runs" / f"{method}_{seed}.jsonl.gz"):
        trace = e["trace"]
        for i, (obs, action, _, reward, _) in enumerate(trace):
            if reward and seen_positive:
                history = tuple(
                    (t[0], t[1]) for t in trace[max(0, i - settings.history_length) : i]
                )
                outcome, _ = model.predict(history, obs, action)
                counts["rewards"] += 1
                counts["consensus_positive"] += outcome[1] > 0
                counts["any_member_positive"] += any(
                    model.predict(history, obs, action, j)[0][1] > 0
                    for j in range(settings.ensemble_size)
                )
                counts["within_imagination_horizon"] += i < 25
        seen_positive |= any(t[3] for t in trace)
        model.learn(trace)
    return dict(
        method=method,
        seed=seed,
        **{
            k: counts[k]
            for k in (
                "rewards",
                "consensus_positive",
                "any_member_positive",
                "within_imagination_horizon",
            )
        },
    )


if __name__ == "__main__":
    write_csv(
        DEST / "reward_prediction.csv",
        [
            diagnose(m, s)
            for m in ("learned_length", "disagreement2", "disagreement4")
            for s in range(10)
        ],
    )
