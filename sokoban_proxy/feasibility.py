"""Independent full-information verification; never imported by the search."""

import argparse
from collections import deque
from functools import lru_cache
from heapq import heappop, heappush
from itertools import permutations, count

from .game import Board, DELTAS, LIMIT, NAMES


def witness(board):
    start, bits = board.initial
    floor = set(range(100)) - board.walls
    boxes = frozenset(i for i in floor if bits >> i & 1)
    targets = frozenset(i for i in floor if board.targets >> i & 1)
    # Relaxed distances for a push onto each target, ignoring other boxes.
    distances = []
    for goal in sorted(targets):
        dist = {goal: 0}
        todo = deque([goal])
        while todo:
            u = todo.popleft()
            for d in DELTAS:
                v = u - d
                if v in floor and v - d in floor and v not in dist:
                    dist[v] = dist[u] + 1
                    todo.append(v)
        distances.append(dist)

    @lru_cache(None)
    def lower(bs):
        return min(
            sum(ds.get(b, 999) for b, ds in zip(order, distances))
            for order in permutations(bs)
        )

    q = []
    serial = count()
    best = {}
    heappush(q, (lower(boxes), 0, next(serial), start, boxes, ()))
    while q:
        _, cost, _, p, bs, path = heappop(q)
        if best.get((p, bs), cost) < cost:
            continue
        if bs == targets:
            return path
        reachable = {p: ()}
        todo = deque([p])
        while todo:
            pos = todo.popleft()
            for a, d in enumerate(DELTAS):
                to = pos + d
                if to in floor and to not in bs and to not in reachable:
                    reachable[to] = reachable[pos] + (a,)
                    todo.append(to)
        for b in bs:
            for a, d in enumerate(DELTAS):
                if b - d not in reachable or b + d not in floor or b + d in bs:
                    continue
                steps = reachable[b - d] + (a,)
                nc = cost + len(steps)
                new = (bs - {b}) | {b + d}
                bound = nc + lower(new)
                if bound > LIMIT or nc >= best.get((b, new), LIMIT + 1):
                    continue
                best[b, new] = nc
                heappush(q, (bound, nc, next(serial), b, new, path + steps))
    raise ValueError("no representable solution within the horizon")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    args = p.parse_args()
    for name in NAMES:
        board = Board(name, args.source)
        path = witness(board)
        result = board.evaluate(path + (0,) * (LIMIT - len(path)))
        assert result.success
        print(
            name, "validation executions=1", "steps=", len(result.actions), flush=True
        )


if __name__ == "__main__":
    main()
