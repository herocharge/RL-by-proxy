"""Summarize a timed LS20 search and reconstruct selected public game screens."""

import argparse
import base64
import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np

from ..upstream import release
from .environment import Episode, Task, load_game, make_dsl


PALETTE = (
    "#FFFFFF #CCCCCC #999999 #666666 #333333 #000000 #E53AA3 #FF7BCC "
    "#F93C31 #1E93FF #88D8F1 #FFDC00 #FF851B #921231 #4FCC30 #A356D6"
).split()


def jump_steps(event):
    return [i for i, transition in enumerate(event["trace"], 1) if transition[3]]


def summarize(archive, meta, interval=1, level2_checkpoint=None):
    minutes = [
        dict(
            minute=(i + 1) * interval,
            executions=0,
            actions=0,
            level2_entries=0,
            level2_actions=0,
            level2_clears=0,
            over_100_actions=0,
            actions_beyond_100=0,
            entries_beyond_100=0,
            level2_actions_beyond_100=0,
            first=None,
            highlight=None,
        )
        for i in range(math.ceil(meta["time_budget_seconds"] / (60 * interval)))
    ]
    examples = {}
    records = {}
    first_entry = winner = longest = None
    first_past = None
    if level2_checkpoint is not None:
        for row in minutes:
            row.update(
                max_level2_actions=0,
                game_over_at_checkpoint=0,
                past_checkpoint=0,
                first_past_checkpoint=None,
            )
    with gzip.open(archive, "rt") as stream:
        for execution, line in enumerate(stream, 1):
            event = json.loads(line)
            assert event["execution"] == execution
            i = min(len(minutes) - 1, int(event["elapsed_seconds"] // (60 * interval)))
            row = minutes[i]
            moves = len(event["trace"])
            jumps = jump_steps(event)
            exposure = moves - jumps[0] if jumps else 0
            assert bool(event["success"]) == (len(jumps) == 2)
            row["executions"] += 1
            row["actions"] += moves
            row["level2_entries"] += bool(jumps)
            row["level2_actions"] += exposure
            row["level2_clears"] += event["success"]
            row["over_100_actions"] += moves > 100
            row["actions_beyond_100"] += max(0, moves - 100)
            if jumps:
                row["entries_beyond_100"] += jumps[0] > 100
                row["level2_actions_beyond_100"] += max(0, moves - max(100, jumps[0]))
                if level2_checkpoint is not None:
                    row["max_level2_actions"] = max(row["max_level2_actions"], exposure)
                    row["game_over_at_checkpoint"] += (
                        exposure == level2_checkpoint
                        and event["stop_reason"] == "game_over"
                    )
                    if exposure > level2_checkpoint:
                        row["past_checkpoint"] += 1
                        if first_past is None:
                            row["first_past_checkpoint"] = execution
                            first_past = event
            if row["first"] is None:
                row["first"] = execution
                examples[i, "first"] = event
            # Prefer a distinct sample when tied, then the earliest execution.
            score = (exposure, bool(jumps), execution != row["first"])
            if i not in records or score > records[i]:
                records[i] = score
                row["highlight"] = execution
                examples[i, "highlight"] = event
            if jumps and first_entry is None:
                first_entry = event
            if level2_checkpoint is None and (
                longest is None or moves > len(longest["trace"])
            ):
                longest = event
            if event["success"]:
                winner = event
    assert sum(r["executions"] for r in minutes) == meta["executions"]
    assert sum(r["actions"] for r in minutes) == meta["actions"]
    assert sum(r["level2_entries"] for r in minutes) == meta["level2_entries"]
    selected = {e["execution"]: e for e in examples.values()}
    for extra in (first_entry, winner, longest, first_past):
        if extra is not None:
            selected[extra["execution"]] = extra
    return (
        minutes,
        selected,
        first_entry and first_entry["execution"],
        longest and longest["execution"],
    )


class Screens:
    """Store repeated 8-by-8 pixel tiles once across all selected executions."""

    def __init__(self):
        self.tiles = {}
        self.boards = {}

    def add(self, frame):
        blocks = (
            frame.astype(np.uint8, copy=False).reshape(8, 8, 8, 8).transpose(0, 2, 1, 3)
        )
        board = []
        for tile in blocks.reshape(64, 64):
            tile_id = self.tiles.setdefault(tile.tobytes(), len(self.tiles))
            board.append(tile_id)
        return self.boards.setdefault(tuple(board), len(self.boards))

    def pack(self):
        assert len(self.tiles) <= 65536
        boards = np.asarray(list(self.boards), dtype="<u2").tobytes()
        return dict(
            tiles=base64.b64encode(b"".join(self.tiles)).decode(),
            boards=base64.b64encode(boards).decode(),
        )


def replay(dsl, game, events):
    screens = Screens()
    frames = []

    class Camera:
        def __init__(self):
            self.game = game()

        def perform_action(self, action, raw):
            result = self.game.perform_action(action, raw=raw)
            frames.append(screens.add(result.frame[-1]))
            return result

    runs = []
    for execution, event in sorted(events.items()):
        frames.clear()
        if event["stop_reason"] == "deadline":
            # The deadline cut this execution off. Replay just its recorded prefix.
            episode = Episode(Camera, target_level=2, action_limit=None)
            for transition in event["trace"]:
                episode.run_action(transition[1])
            trace = episode.trace
        else:
            task = Task(Camera, dsl, target_level=2, action_limit=None)
            task.evaluate_program(dsl.parse_str_to_node(event["program"]))
            actual = task.events[-1]
            assert (
                actual["success"] == event["success"]
                and actual["stop_reason"] == event["stop_reason"]
            )
            trace = actual["trace"]
        assert [list(t) for t in trace] == event["trace"]
        assert len(frames) == 1 + len(trace)
        runs.append(
            dict(
                n=execution,
                elapsed=event["elapsed_seconds"],
                code=event["program"],
                jumps=jump_steps(event),
                end=event["stop_reason"],
                frames=frames.copy(),
                actions="".join(t[1][-1] for t in trace),
            )
        )
    return runs, screens.pack()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "summary", type=Path, help="Search summary beside the .jsonl.gz archive"
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument(
        "--fragment", type=Path, help="Optional output for inline replay"
    )
    parser.add_argument(
        "--interval", type=int, default=1, help="Minutes per sample interval"
    )
    parser.add_argument(
        "--level2-checkpoint",
        type=int,
        help="Focus the replay on exceeding this number of actions after the first level advance",
    )
    args = parser.parse_args()
    if args.interval < 1 or (
        args.level2_checkpoint is not None and args.level2_checkpoint < 0
    ):
        parser.error("Use a positive interval and a nonnegative checkpoint")
    out = args.summary.parent
    meta = json.loads(args.summary.read_text())
    minutes, events, first_entry, longest = summarize(
        args.summary.with_suffix(".jsonl.gz"),
        meta,
        args.interval,
        args.level2_checkpoint,
    )
    with release(args.upstream):
        runs, screens = replay(make_dsl(), load_game(args.source), events)
    table_name = (
        "minutes.csv" if args.interval == 1 else f"intervals_{args.interval}min.csv"
    )
    with (out / table_name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=minutes[0].keys())
        writer.writeheader()
        writer.writerows(minutes)
    data = dict(
        interval=args.interval,
        checkpoint=args.level2_checkpoint,
        minutes=minutes,
        runs=runs,
        first_entry=first_entry,
        longest=longest,
        winner=meta["first"],
        method=meta["variant"],
        seed=meta["seed"],
        palette=PALETTE,
        **screens,
    )
    payload = json.dumps(data, separators=(",", ":"))
    (out / "samples.json").write_text(payload + "\n")
    if args.fragment:
        template = Path(__file__).with_name("timed_replay.html").read_text()
        args.fragment.write_text(template.replace("{{REPLAY_DATA}}", payload))
    print(
        f"Verified {len(runs)} selected executions, {sum(len(r['actions']) for r in runs)} real replay actions."
    )


if __name__ == "__main__":
    main()
