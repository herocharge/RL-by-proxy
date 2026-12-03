"""Five small transition predictors over the same public input as the LS20 tables."""

from collections import Counter
from functools import lru_cache
import random

import numpy as np
import torch
from torch import nn


@lru_cache(maxsize=65536)
def features(key):
    history, obs, action = key
    x = np.zeros((5, 20), dtype=np.float32)
    pairs = history + ((obs, action),)
    for row, (reading, move) in zip(x[-len(pairs) :], pairs, strict=True):
        row[:16] = [(reading >> i) & 1 for i in range(16)]
        row[16 + int(move[-1]) - 1] = 1
    return x.ravel()


class NeuralEnsemble:
    """One Adam update per included nonempty trace, on up to 64 real steps."""

    history_length = 4

    def __init__(self, seed, size=5, history_length=4):
        if history_length != 4 or size != 5:
            raise ValueError(
                "This experiment uses five predictors with four-step histories"
            )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.members = [
                nn.Sequential(nn.Linear(100, 64), nn.ReLU(), nn.Linear(64, 18))
                for _ in range(size)
            ]
            for net in self.members:
                nn.init.zeros_(net[-1].weight)
                nn.init.zeros_(net[-1].bias)
                with torch.no_grad():
                    net[-1].bias[-2:] = -4.0
        self.opts = [
            torch.optim.Adam(net.parameters(), lr=0.001) for net in self.members
        ]
        self.admission = random.Random(seed)
        self.sample = random.Random(seed + 19001)
        self.replay_sample = random.Random(seed + 65003)
        self.updates = self.examples = 0
        self.cache = {}
        self._weights = None

    def learn(self, trace, *, replay_rng=None):
        admission = replay_rng if replay_rng is not None else self.admission
        include = [admission.random() < 0.8 for _ in self.members]
        if not trace or not any(include):
            return
        samples = self.replay_sample if replay_rng is not None else self.sample
        indices = samples.sample(range(len(trace)), min(len(trace), 64))
        keys, labels = [], []
        for i in indices:
            obs, action, after, reward, done = trace[i]
            h = tuple((t[0], t[1]) for t in trace[max(0, i - 4) : i])
            keys.append((h, obs, action))
            labels.append([(after >> b) & 1 for b in range(16)] + [reward, done])
        x = torch.from_numpy(np.stack([features(key) for key in keys]))
        y = torch.tensor(labels, dtype=torch.float32)
        for active, net, opt in zip(include, self.members, self.opts, strict=True):
            if active:
                logits = net(x)
                # Residual logits start by predicting persistence of the public sensor bits.
                logits = torch.cat(
                    (logits[:, :16] + 2 * x[:, 80:96] - 1, logits[:, 16:]), dim=1
                )
                loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                self.updates += 1
                self.examples += len(keys)
        self.cache.clear()
        self._weights = None

    def outcomes(self, keys):
        """Batched inference also supports fixed-probe evaluations."""
        if not keys:
            return []
        x = np.stack([features(k) for k in keys])
        if self._weights is None:
            self._weights = tuple(
                np.stack(
                    [
                        getattr(net[layer], parameter).detach().numpy()
                        for net in self.members
                    ]
                )
                for layer, parameter in (
                    (0, "weight"),
                    (0, "bias"),
                    (2, "weight"),
                    (2, "bias"),
                )
            )
        w1, b1, w2, b2 = self._weights
        hidden = np.maximum(x @ w1.transpose(0, 2, 1) + b1[:, None, :], 0)
        logits = hidden @ w2.transpose(0, 2, 1) + b2[:, None, :]
        logits[:, :, :16] += 2 * x[None, :, 80:96] - 1
        bits = logits > 0
        masks = bits[:, :, :16].astype(np.int32) @ (1 << np.arange(16, dtype=np.int32))
        results = []
        for i in range(len(keys)):
            votes = [
                (int(masks[j, i]), float(bits[j, i, 16]), bool(bits[j, i, 17]))
                for j in range(len(self.members))
            ]
            differences = sum(
                (a[0] ^ b[0]).bit_count()
                for j, a in enumerate(votes)
                for b in votes[:j]
            )
            results.append(
                (Counter(votes).most_common(1)[0][0], differences / 160, votes)
            )
        return results

    def predict(self, history, obs, action, member_index=None):
        key = (history, obs, action)
        if key not in self.cache:
            self.cache[key] = self.outcomes([key])[0]
        consensus, disagreement, votes = self.cache[key]
        return consensus if member_index is None else votes[member_index], disagreement
