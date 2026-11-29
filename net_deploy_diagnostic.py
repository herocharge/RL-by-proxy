"""Deploy-niche diagnostic (torch-free): is there a sequential-decision gap under
partial recon that a learned RL policy could exploit, BEFORE building one?

On a NEW target under recon coverage c, each host's correct exploit may be
undetermined from the partial fingerprint. The Bayes candidate set (computed from
g's parity structure + the revealed bits) always contains the true exploit; a
deploy policy must resolve which, by deploying, localizing the failure from the
trace, and retrying under the real-execution budget. The ambiguity: a stop is
either the wrong exploit or a correct one that misfired (reliability < 1).

Policies (all use the same oracle Bayes prior, so this isolates the sequential
decision from the learning problem):
  P1 one-shot        -- deploy argmax once, no adaptation.
  P2 greedy-retry    -- on an ambiguous stop, switch the host immediately
                        (wrongly abandons a correct-but-misfired exploit).
  P3 ambiguity-aware -- retry the same exploit up to m times before switching.

find-cost = real executions until an all-correct plan is deployed (every host
confirmed by a landing), censored at budget. The RL niche = P2 - P3: if P3 pulls
away as coverage drops and reliability < 1, a learned policy has room; if
P2 ~ P3 everywhere, greedy is near-optimal and partial recon alone won't save RL.
"""
import itertools
import random
from statistics import median

from net_g import GroundTruthG, random_fingerprint, D_BITS, NUM_EXPLOITS
from net_env import Target, evaluate, recon


def _parity(x, mask):
    return bin(x & mask).count("1") & 1


def candidate_sets(g, rc):
    """Per host: the Bayes candidate exploits given the revealed bits (true one included)."""
    cands = []
    for fp_known, mask_known in zip(rc.fingerprints, rc.known_mask):
        code_options = []
        for m in g.masks:
            if (m & mask_known) == m:                 # all parity bits revealed -> determined
                code_options.append([_parity(fp_known, m)])
            else:
                code_options.append([0, 1])           # undetermined -> both possible
        opts = []
        for bits in itertools.product(*code_options):
            code = 0
            for b in bits:
                code = (code << 1) | b
            opts.append(code % g.num_exploits)
        cands.append(list(dict.fromkeys(opts)))        # dedupe, keep order (argmax = first)
    return cands


def run_oneshot(target, g, cands, budget):
    plan = tuple(c[0] for c in cands)
    return 1 if all(plan[i] == g(target.fingerprints[i]) for i in range(target.num_hosts)) else budget


def run_adaptive(target, g, cands, m, budget, rng):
    n = target.num_hosts
    confirmed = [False] * n
    idx = [0] * n
    attempts = [0] * n
    for ex in range(1, budget + 1):
        plan = tuple(cands[i][idx[i]] for i in range(n))
        r = evaluate(plan, target, g, seed=rng.randrange(1 << 30))
        for i in range(r.stop_depth):
            confirmed[i] = True                        # landed => this guess is g-correct
        if all(confirmed) or r.success:
            return ex
        k = r.stop_depth                               # first non-landing host
        if confirmed[k]:
            continue                                   # a confirmed host misfired: no new info
        attempts[k] += 1
        if attempts[k] >= m:                           # give up on this guess, try the next candidate
            idx[k] = (idx[k] + 1) % len(cands[k])
            attempts[k] = 0
    return budget


def main():
    g = GroundTruthG(order=3, seed=1)
    n_hosts, budget, n_targets = 4, 200, 120
    coverages = (1.0, 0.75, 0.5, 0.25)
    reliabilities = (1.0, 0.8, 0.6)

    print(f"deploy find-cost (median real executions to an all-correct plan), N={n_hosts}, order 3")
    print("P1=one-shot  P2=greedy-retry  P3=ambiguity-aware(retry 3).  Niche = P2 - P3.\n")
    for rel in reliabilities:
        print(f"reliability {rel}:")
        print(f"  {'coverage':>8} {'P1':>6} {'P2':>6} {'P3':>6} {'P2-P3':>7} {'avg |cands|':>11}")
        for cov in coverages:
            p1, p2, p3, ncand = [], [], [], []
            for t_i in range(n_targets):
                trng = random.Random(1000 * t_i + int(100 * cov) + int(10 * rel))
                target = Target(tuple(random_fingerprint(trng) for _ in range(n_hosts)), rel)
                rc = recon(target, coverage=cov, seed=t_i)
                cands = candidate_sets(g, rc)
                ncand.append(sum(len(c) for c in cands) / n_hosts)
                p1.append(run_oneshot(target, g, cands, budget))
                p2.append(run_adaptive(target, g, cands, 1, budget, random.Random(7 * t_i)))
                p3.append(run_adaptive(target, g, cands, 3, budget, random.Random(7 * t_i)))
            m1, m2, m3 = median(p1), median(p2), median(p3)
            print(f"  {cov:>8} {m1:>6.0f} {m2:>6.0f} {m3:>6.0f} {m2 - m3:>7.0f} {median(ncand):>11.2f}")
        print()


if __name__ == "__main__":
    main()
