"""The suggested test (torch-free): does an AMORTIZED, recon-conditioned prior
(learned across training targets) beat a COLD per-instance searcher at deploy?

This removes the oracle-prior escape of the deploy diagnostic. The candidate set
is no longer gifted from g's true structure:
  * AMORTIZED -- learns g from training targets (GF(2), the structure IS learnable),
    paying a one-time training cost C_train; at deploy it uses the learned g to
    form the Bayes candidate set from the partial fingerprint, then greedy-deploys.
  * COLD (per-instance BO / no prior) -- no cross-target learning; on each new
    target every host's candidate set is all K exploits; greedy-deploys.
Metric: deploy find-cost (real executions to an all-correct plan) on NEW test
targets, swept over coverage and reliability; plus C_train, for the amortization
crossover. The question: does the learned prior buy a deploy-cost reduction, and
in which coverage regime.
"""
import random
from statistics import median

from net_g import GroundTruthG, random_fingerprint, D_BITS
from net_env import Target, evaluate, recon
from net_signal_check import GF2Learner
from net_deploy_diagnostic import candidate_sets, run_adaptive


def train_prior(g, reliability=1.0, n_hosts=4, budget=4000, seed=0):
    """Learn g by GF(2) on full-recon training targets; return executions to full rank."""
    rng = random.Random(seed)
    learner = GF2Learner()
    for ex in range(1, budget + 1):
        target = Target(tuple(random_fingerprint(rng) for _ in range(n_hosts)), reliability)
        plan = tuple(learner.predict(fp) if learner.predict(fp) is not None else rng.randrange(1 << 2)
                     for fp in target.fingerprints)
        r = evaluate(plan, target, g, seed=rng.randrange(1 << 30))
        for i in range(r.stop_depth):
            learner.add_label(target.fingerprints[i], plan[i])
        if learner.rank >= D_BITS:
            return ex
    return budget


def main():
    g = GroundTruthG(order=3, seed=1)            # GF(2) learns this exactly
    n_hosts, budget, n_targets = 4, 300, 150
    K = g.num_exploits

    ctrain = median(train_prior(g, seed=s) for s in range(8))
    print(f"amortized prior training cost C_train (median executions to learn g): {ctrain:.0f}  "
          f"(one-time, shared across all test targets)\n")

    print(f"deploy find-cost (median real executions to all-correct plan), N={n_hosts}, order 3, greedy deploy:")
    print(f"  {'cov':>5} {'rel':>4} {'amortized':>10} {'cold/BO':>8} {'cold/amort':>11} {'|cands|amort':>13}")
    for rel in (1.0, 0.8, 0.6):
        for cov in (1.0, 0.75, 0.5, 0.25):
            amort, cold, ncand = [], [], []
            for i in range(n_targets):
                trng = random.Random(1000 * i + int(100 * cov) + int(10 * rel))
                t = Target(tuple(random_fingerprint(trng) for _ in range(n_hosts)), rel)
                rc = recon(t, coverage=cov, seed=i)
                cs_amort = candidate_sets(g, rc)                 # learned (==g) Bayes prior
                cs_cold = [list(range(K)) for _ in range(n_hosts)]   # no prior: all K per host
                ncand.append(sum(len(c) for c in cs_amort) / n_hosts)
                amort.append(run_adaptive(t, g, cs_amort, 1, budget, random.Random(7 * i)))
                cold.append(run_adaptive(t, g, cs_cold, 1, budget, random.Random(7 * i)))
            ma, mc = median(amort), median(cold)
            print(f"  {cov:>5} {rel:>4} {ma:>10.0f} {mc:>8.0f} {mc / ma:>11.1f} {median(ncand):>13.2f}")
        print()


if __name__ == "__main__":
    main()
