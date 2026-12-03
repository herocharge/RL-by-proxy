"""Compare the original proposal pools and their selections using only archived responses."""

import argparse
from collections import Counter
import csv
from functools import lru_cache
import gzip
import json
from pathlib import Path

from ..upstream import release
from .environment import ScreenSensors, make_dsl
from .exploration_model import Ensemble, Rollout
from .level_two import METHODS
from .level_two_summary import read


OPENING = 8
TRACE_DEPTH = 256
ENDPOINTS = (7958, 11958, 15958, 26688, 30688)
ACTION_ID = {f"action{i}": i for i in range(1, 5)}
OTHER_ARCHIVES = (
    "ls20_level_two_scale/8192/runs",
    "ls20_proposal_ablation/runs",
    "ls20_neural_replay/runs",
)


class Prefix:
    __slots__ = ("children", "obs", "game_end", "entry")

    def __init__(self, obs=0, game_end=False, entry=0):
        self.children = {}
        self.obs = obs
        self.game_end = game_end
        self.entry = (
            entry  # first archived execution that reached this level transition
        )


def index_archive(events):
    root = Prefix()
    by_text = {}
    for e in events:
        node = root
        observed_entry = any(t[3] for t in e["trace"])
        if e["stop_reason"] != "deadline" or observed_entry:
            known = by_text.setdefault(e["program"], int(observed_entry))
            assert known == int(observed_entry)
        for before, name, after, reward, done in e["trace"][:TRACE_DEPTH]:
            assert before == node.obs
            game_end = done and e["stop_reason"] in ("success", "win", "game_over")
            code = ACTION_ID[name]
            if code not in node.children:
                node.children[code] = Prefix(
                    after, game_end, e["execution"] if reward else 0
                )
            node = node.children[code]
            assert (node.obs, node.game_end, bool(node.entry)) == (
                after,
                game_end,
                bool(reward),
            )
            if reward:
                break
    return root, by_text


def add_recorded_entries(root, by_text, results):
    """Add independent witnesses through the first reward, ignoring later actions."""
    sources = []
    for folder in OTHER_ARCHIVES:
        paths = sorted((results / folder).glob("*.jsonl.gz"))
        if not paths:
            raise FileNotFoundError(folder)
        added = wins = 0
        for file in paths:
            for e in read(file):
                first = next(
                    (i for i, t in enumerate(e["trace"], 1) if t[3] == 1), None
                )
                if first is None:
                    continue
                wins += 1
                assert by_text.setdefault(e["program"], 1) == 1
                node = root
                for before, name, after, reward, _ in e["trace"][
                    : min(first, TRACE_DEPTH)
                ]:
                    assert before == node.obs and not node.game_end and not node.entry
                    code = ACTION_ID[name]
                    if code not in node.children:
                        witness = (
                            f"{folder}/{file.name}#{e['execution']}" if reward else 0
                        )
                        node.children[code] = Prefix(after, False, witness)
                        added += int(bool(reward))
                    node = node.children[code]
                    assert (node.obs, bool(node.entry)) == (after, bool(reward))
        sources.append(
            dict(
                folder=folder,
                files=len(paths),
                recorded_entries=wins,
                additional_distinct_entry_paths=added,
            )
        )
    return sources


class RecordedScreen(ScreenSensors):
    def __init__(self, root):
        self.node = root
        self.done = False
        self.steps = self.queries = self.obs = self.entry = 0
        self.opening = bytearray()
        self.unknown = False

    def is_crashed(self):
        return self.done

    def crash(self):
        self.done = True

    def run_action(self, name):
        action = ACTION_ID[name]
        self.steps += 1
        if self.steps <= OPENING:
            self.opening.append(action)
        child = self.node.children.get(action)
        if child is None:
            self.done = self.unknown = True
            return
        self.node = child
        self.obs = child.obs
        self.entry = child.entry
        self.done = bool(child.entry or child.game_end)


def classify(dsl, text, root, by_text):
    screen = RecordedScreen(root)
    program = dsl.parse_str_to_node(text)
    for _ in program.run_generator(screen):
        if screen.done:
            break
    status = -1 if screen.unknown else int(bool(screen.entry))
    if text in by_text:
        assert status in (-1, by_text[text])
        status = by_text[text]
    # If the observation after the last attempted action was missing, earlier actions
    # are still known. An eight-action opening needs only the first seven responses.
    opening_known = not screen.unknown or screen.steps >= OPENING
    return status, bytes(screen.opening), opening_known, screen.entry


def add_pool(totals, openings, row, labels):
    chosen = row["choice"]
    scores = row["imagined_scores"]
    win = [i for i, label in enumerate(labels) if label[0] == 1]
    unknown = sum(label[0] == -1 for label in labels)
    selected = labels[chosen]
    diff = len(set(scores)) > 1
    totals.update(
        dict(
            pools=1,
            candidates=len(labels),
            unequal_score_pools=int(diff),
            zero_score_pools=int(max(scores) == 0),
            reward_forecasts=sum(v > 0 for v in row["imagined_rewards"]),
            positive_slots=len(win),
            unknown_slots=unknown,
            pools_with_positive=int(bool(win)),
            positive_selected=int(selected[0] == 1),
            unknown_selected=int(selected[0] == -1),
            mixed_scores_missed_positive=int(bool(win) and selected[0] != 1 and diff),
            tied_scores_missed_positive=int(
                bool(win) and selected[0] != 1 and not diff
            ),
            positive_slots_in_ties=len(win) if not diff else 0,
            unknown_slots_in_ties=unknown if not diff else 0,
            fully_labeled_pools=int(unknown == 0),
            fully_labeled_positive_slots=len(win) if unknown == 0 else 0,
            fully_labeled_selected_entries=int(unknown == 0 and selected[0] == 1),
        )
    )
    if win:
        totals.setdefault("first_positive_pool", row["execution"])
        totals["last_positive_pool"] = row["execution"]
    known_openings = [path for _, path, known, _ in labels if known]
    assert all(known or len(path) >= 3 for _, path, known, _ in labels)
    totals["distinct_three_action_openings_sum"] += len(
        {p[:3] for _, p, _, _ in labels}
    )
    counts = Counter(known_openings)
    totals["known_openings"] += len(known_openings)
    totals["distinct_openings_sum"] += len(counts)
    totals["identical_opening_pairs"] += sum(n * (n - 1) // 2 for n in counts.values())
    totals["known_opening_pairs"] += (
        len(known_openings) * (len(known_openings) - 1) // 2
    )
    totals["short_slots"] += sum(len(p) <= 1 for p in known_openings)
    totals["short_selected"] += int(selected[2] and len(selected[1]) <= 1)
    openings.update(known_openings)


def write_rows(path, rows):
    with path.open("w") as stream:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def check_missed_forecast(meta, summary, example, dsl):
    """Recover the original imagination for the first confirmed miss in the drought."""
    settings = METHODS[meta["variant"]][1]
    ensemble = Ensemble(
        meta["seed"] + 907, settings.ensemble_size, settings.history_length
    )
    archive = summary.with_suffix(".jsonl.gz")
    for e in read(archive):
        if e["execution"] == example["execution"]:
            break
        ensemble.learn(e["trace"])
    assert e["execution"] == example["execution"]
    witness = example["witness_execution"]
    if isinstance(witness, str):
        file, index = witness.rsplit("#", 1)
        archive, witness = summary.parents[1] / file, int(index)
    real = next(w["trace"] for w in read(archive) if w["execution"] == witness)
    jump = next(i for i, t in enumerate(real, 1) if t[3])
    env = Rollout(ensemble, meta["horizon"])
    predicted = []
    program = dsl.parse_str_to_node(example["entry_program"])
    for action in program.run_generator(env):
        predicted.append((action.name, env.obs))
        if env.done:
            break
    slot = example["known_entry_slot"]
    assert (len(predicted), env.value, env.bonus + env.value) == (
        e["imagined_lengths"][slot],
        e["imagined_rewards"][slot],
        e["imagined_scores"][slot],
    )
    pairs = list(zip(predicted, real[:jump]))
    return dict(
        real_entry_action=jump,
        imagined_actions=len(predicted),
        imagined_reward=env.value,
        imagined_disagreement=env.bonus,
        first_different_observation=next(
            (i for i, ((_, obs), t) in enumerate(pairs, 1) if obs != t[2]), None
        ),
        first_different_action=next(
            (i for i, ((name, _), t) in enumerate(pairs, 1) if name != t[1]), None
        ),
    )


def diagnose(summary, pools, out):
    meta = json.loads(summary.read_text())
    archive = summary.with_suffix(".jsonl.gz")
    root, by_text = index_archive(read(archive))
    sources = add_recorded_entries(root, by_text, summary.parents[1])
    dsl = make_dsl()
    label = lru_cache(maxsize=None)(lambda text: classify(dsl, text, root, by_text))
    counts = {}
    openings = {}
    text_scores = {end: {} for end in (11958, 15958, 30688)}
    examples = []
    example_keys = set()
    last = 0
    with gzip.open(pools, "rt") as stream:
        for e, texts in zip(read(archive), map(json.loads, stream), strict=True):
            last = e["execution"]
            end = next(n for n in ENDPOINTS if last <= n)
            labels = [label(t) for t in texts]
            if end in text_scores:
                for text, score, reward in zip(
                    texts, e["imagined_scores"], e["imagined_rewards"], strict=True
                ):
                    pair = text_scores[end].setdefault(text, [0, 0])
                    pair[0] += 1
                    pair[1] += int(score > reward)
            sel = e["choice"]
            assert texts[sel] == e["program"]
            jumped = int(any(t[3] for t in e["trace"]))
            status, path, known, _ = labels[sel]
            assert status == jumped or (status == -1 and e["stop_reason"] == "deadline")
            assert known and path == bytes(
                ACTION_ID[t[1]] for t in e["trace"][:OPENING]
            )
            for key in (
                f"to_{end}",
                "before" if last <= 11958 else "after",
                f"block_{(last - 1) // 1000 + 1}",
            ):
                add_pool(
                    counts.setdefault(key, Counter()),
                    openings.setdefault(key, Counter()),
                    e,
                    labels,
                )
            positive = [k for k, a in enumerate(labels) if a[0] == 1]
            if positive and not jumped:
                scores = e["imagined_scores"]
                tied = len(set(scores)) == 1
                key = (end, tied)
                if key not in example_keys:
                    example_keys.add(key)
                    i = positive[0]
                    examples.append(
                        dict(
                            execution=last,
                            known_entry_slot=i,
                            chosen_slot=sel,
                            witness_execution=labels[i][3],
                            entry_score=scores[i],
                            chosen_score=scores[sel],
                            entry_family_sum=sum(scores[i // 2 * 2 : i // 2 * 2 + 2]),
                            chosen_family_sum=sum(
                                scores[sel // 2 * 2 : sel // 2 * 2 + 2]
                            ),
                            scores=scores,
                            entry_program=texts[i],
                            chosen_program=texts[sel],
                            chosen_actions=len(e["trace"]),
                            known_entry_slots=positive,
                        )
                    )
    assert last == meta["executions"] == ENDPOINTS[-1]
    assert (
        sum(counts[k]["positive_selected"] for k in ("before", "after"))
        == meta["level2_entries"]
    )
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, totals in counts.items():
        common, freq = openings[key].most_common(1)[0]
        rows.append(
            dict(
                window=key,
                **totals,
                common_opening=" ".join(map(str, common)) or "(end)",
                common_opening_count=freq,
            )
        )
    write_rows(out / "windows.csv", rows)
    write_rows(out / "additional_witnesses.csv", sources)
    comparisons = []
    earlier = text_scores[11958]
    for end in (15958, 30688):
        later = text_scores[end]
        shared = earlier.keys() & later.keys()
        # Give each text the same weight in both periods. Limit that weight to
        # the smaller number of times it actually appeared in the two periods.
        weight = sum(min(earlier[t][0], later[t][0]) for t in shared)
        rates = [
            sum(
                min(earlier[t][0], later[t][0]) * rates[t][1] / rates[t][0]
                for t in shared
            )
            / weight
            for rates in (earlier, later)
        ]
        comparisons.append(
            dict(
                before_end=11958,
                after_end=end,
                shared_texts=len(shared),
                matched_slots=weight,
                before_nonzero_disagreement=rates[0],
                after_nonzero_disagreement=rates[1],
            )
        )
    write_rows(out / "same_program_scores.csv", comparisons)
    miss = next((x for x in examples if x["execution"] > 11958), None)
    if miss:
        miss["forecast_check"] = check_missed_forecast(meta, summary, miss, dsl)
    (out / "skipped_entries.json").write_text(json.dumps(examples, indent=2) + "\n")
    print(
        f"Verified {last} selected programs and classified {label.cache_info().currsize} distinct texts"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("pools", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--upstream", type=Path, required=True)
    args = parser.parse_args()
    with release(args.upstream):
        diagnose(args.summary, args.pools, args.out)
