"""Evaluation accounting and small output utilities for CTF studies."""
from __future__ import annotations

import csv
import math

from .env import evaluate


class CountingEvaluator:
    """Count each real simulator invocation, including repeats and training calls."""

    def __init__(self, budget: int | None, evaluator=evaluate):
        if budget is not None and budget < 1:
            raise ValueError("budget must be positive")
        self.budget = budget
        self.evaluator = evaluator
        self.calls = 0

    def __call__(self, program, **kwargs):
        if self.budget is not None and self.calls >= self.budget:
            raise RuntimeError("evaluator call budget exhausted")
        self.calls += 1
        return self.evaluator(program, **kwargs)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def wilson(successes, n, z=1.959963984540054):
    """Two-sided 95% Wilson score interval by default."""
    p = successes / n
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n)) / denominator
    radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
    return center-radius, center+radius
