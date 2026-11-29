"""Step-2 signal check (critical de-risk, torch-free).

Does the trace's failure-localization carry per-execution information, and does
the advantage have the predicted SHAPE -- (i) it scales with the failure rate and
collapses as failures vanish, and (ii) the stop-host label it would add becomes
ambiguous at low reliability? If the gap were flat in failure rate, or the stop
label were always clean, the interesting result is dead; this check is built to
fail on the interaction, not pass on the freebie "more signal" main effect.

Setup. g is GF(2)-linear (parities), so it is identified by d independent clean
(fingerprint -> exploit) labels via online Gaussian elimination -- the learner's
hypothesis class MATCHES g, so what differs between arms is only how many clean
labels each real execution yields:
  * OUTCOME harvests the N per-host labels only when the whole plan succeeds;
  * TRACE harvests the landed prefix of every run (landed => g-correct), so it
    also mines failed runs.
Both play the same greedy-or-guess policy on their own accumulated knowledge.
find-cost = real executions until g is fully identified (basis rank = d).
"""
import random
from statistics import mean, median

from net_g import GroundTruthG, D_BITS, NUM_EXPLOITS, random_fingerprint
from net_env import Target, evaluate


class GF2Learner:
    """Online GF(2) elimination over fingerprints; predicts g(fp) when fp is in span."""
    def __init__(self):
        self.basis = {}   # pivot bit -> (mask, rhs)

    def _reduce(self, v, r):
        for pivot in sorted(self.basis, reverse=True):
            if (v >> pivot) & 1:
                mask, rhs = self.basis[pivot]
                v ^= mask; r ^= rhs
        return v, r

    def add_label(self, fp, exploit):
        v, r = self._reduce(fp, exploit)
        if v != 0:
            self.basis[v.bit_length() - 1] = (v, r)

    def predict(self, fp):
        v, r = self._reduce(fp, 0)
        return r if v == 0 else None

    @property
    def rank(self):
        return len(self.basis)


def plan_for(learner, target, rng):
    plan = []
    for fp in target.fingerprints:
        p = learner.predict(fp)
        plan.append(p if p is not None else rng.randrange(NUM_EXPLOITS))
    return tuple(plan)


def find_cost(mode, g, reliability, n_hosts, budget=4000, seed=0):
    """Real executions until the learner identifies g (rank == d). Censored at budget."""
    rng = random.Random(seed)
    learner = GF2Learner()
    for ex in range(1, budget + 1):
        target = Target(tuple(random_fingerprint(rng) for _ in range(n_hosts)), reliability)
        plan = plan_for(learner, target, rng)
        r = evaluate(plan, target, g, seed=rng.randrange(1 << 30))
        if mode == "outcome":
            if r.success:
                for i, fp in enumerate(target.fingerprints):
                    learner.add_label(fp, plan[i])
        else:  # trace: the landed prefix (hosts before the stop) are confirmed correct
            for i in range(r.stop_depth):
                learner.add_label(target.fingerprints[i], plan[i])
        if learner.rank >= D_BITS:
            return ex
    return budget   # censored


def stop_is_ambiguous_fraction(g, reliability, n_hosts, trials=4000, seed=0):
    """Of runs that stop before the end, the fraction whose stop is a MISFIRE of a
    correct exploit (ambiguous) rather than a genuinely wrong exploit. A learner
    that uses the stop host as a negative label is wrong exactly this often."""
    rng = random.Random(seed)
    learner = GF2Learner()                      # a mid-competence learner (still learning)
    misfire = wrong = 0
    for _ in range(trials):
        target = Target(tuple(random_fingerprint(rng) for _ in range(n_hosts)), reliability)
        plan = plan_for(learner, target, rng)
        r = evaluate(plan, target, g, seed=rng.randrange(1 << 30))
        if not r.success:
            if r.fail_reason == "misfire":
                misfire += 1
            else:
                wrong += 1
        for i in range(r.stop_depth):           # keep learning so competence is realistic
            learner.add_label(target.fingerprints[i], plan[i])
    tot = misfire + wrong
    return misfire / tot if tot else 0.0


def main():
    g = GroundTruthG(order=3, seed=1)
    seeds = range(12)

    print("(i) find-cost vs chain length (failure rate), reliability=1.0 — isolates wrong-choice failures")
    print(f"{'N':>3} {'outcome':>10} {'trace':>10} {'advantage(x)':>14}")
    for n in (2, 3, 4, 5, 6):
        oc = median(find_cost("outcome", g, 1.0, n, seed=s) for s in seeds)
        tc = median(find_cost("trace", g, 1.0, n, seed=s) for s in seeds)
        print(f"{n:>3} {oc:>10.0f} {tc:>10.0f} {oc / tc:>13.1f}x")

    print("\n(ii) stop-host AMBIGUITY vs reliability (N=4): fraction of stops that are "
          "misfires of a correct exploit")
    for rel in (1.0, 0.8, 0.6, 0.4):
        amb = mean(stop_is_ambiguous_fraction(g, rel, 4, seed=s) for s in range(5))
        print(f"   reliability {rel}: P(stop is ambiguous misfire) = {amb:.2f}")

    print("\n(iii) does the trace advantage COLLAPSE as the learner improves? "
          "trace extra-labels/exec by learning phase (N=4, rel=1.0)")
    rng = random.Random(0)
    learner = GF2Learner()
    phase = {"early(rank<3)": [], "mid(3-6)": [], "late(>=6)": []}
    for _ in range(3000):
        target = Target(tuple(random_fingerprint(rng) for _ in range(4)), 1.0)
        plan = plan_for(learner, target, rng)
        r = evaluate(plan, target, g, seed=rng.randrange(1 << 30))
        trace_labels = r.stop_depth
        outcome_labels = 4 if r.success else 0
        bucket = "early(rank<3)" if learner.rank < 3 else ("mid(3-6)" if learner.rank < 6 else "late(>=6)")
        phase[bucket].append(trace_labels - outcome_labels)
        for i in range(r.stop_depth):
            learner.add_label(target.fingerprints[i], plan[i])
    for k, v in phase.items():
        print(f"   {k:>14}: trace extra labels/exec = {mean(v):.2f}  (n={len(v)})")


if __name__ == "__main__":
    main()
