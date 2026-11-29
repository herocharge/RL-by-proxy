"""Trace-based per-rule credit assignment (pure Python, no torch).

Factored out of ctf_reinforce_trace.py so the credit logic can be unit-tested
without the ML stack. Given an execution trace, it computes the mean
return-to-go over the steps where each construction rule fired.
"""

# Construction token index -> the rule it belongs to (rule 4 is the default).
TOKEN_RULE = (0, 0, 1, 1, 2, 2, 3, 3, 4)


def fired_rule(record):
    """Recover the 0..4 rule index from a trace record's rule_fired field."""
    rf = record["rule_fired"]
    return 4 if rf == "default" else rf - 1


def per_rule_values(trace, gamma=1.0):
    """Mean return-to-go per rule over the steps where it fired.

    Returns (values, counts): values[j] is None if rule j never fired.
    """
    T = len(trace)
    rewards = [rec["immediate_reward"] for rec in trace]
    fired = [fired_rule(rec) for rec in trace]
    returns_to_go = [0.0] * T
    acc = 0.0
    for t in range(T - 1, -1, -1):
        acc = rewards[t] + gamma * acc
        returns_to_go[t] = acc
    values = [None] * 5
    counts = [0] * 5
    for j in range(5):
        idx = [t for t in range(T) if fired[t] == j]
        counts[j] = len(idx)
        if idx:
            values[j] = sum(returns_to_go[t] for t in idx) / len(idx)
    return values, counts
