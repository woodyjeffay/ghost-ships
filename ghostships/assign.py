"""Joint probabilities for several unmatched detections sharing candidate vessels.

Each detection is explained by exactly one thing: one of its candidate vessels
or "none of these". A vessel can explain at most one detection in a scene.
Every allowed combination gets weight = product of its parts; the probability
that detection g is vessel k is the share of total weight in combinations that
say so. We enumerate combinations exactly within each group of detections that
share candidates.
"""

from __future__ import annotations

NONE = None  # key used for "none of these"


def _components(weights: list[dict]) -> list[list[int]]:
    parent = list(range(len(weights)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: dict = {}
    for g, w in enumerate(weights):
        for k in w:
            if k in owner:
                parent[find(g)] = find(owner[k])
            else:
                owner[k] = g
    groups: dict[int, list[int]] = {}
    for g in range(len(weights)):
        groups.setdefault(find(g), []).append(g)
    return list(groups.values())


def joint_posteriors(weights: list[dict], null_weights: list[float], max_per_ghost: int = 6,
                     rel_floor: float = 1e-3) -> list[dict]:
    """Marginal probabilities under the one-vessel-one-detection constraint.

    weights[g] maps candidate id -> non-negative weight for detection g.
    null_weights[g] is the weight of "none of these" for detection g.
    Returns one dict per detection mapping candidate id (and NONE) to probability.

    To keep enumeration small, each detection keeps at most max_per_ghost of
    its heaviest candidates, and only those worth at least rel_floor of that
    detection's total weight. The dropped ones are given their independent
    (unconstrained) share afterwards, which is small by construction.
    """
    trimmed = []
    for w, w0 in zip(weights, null_weights):
        floor = rel_floor * (sum(w.values()) + w0)
        top = sorted(w.items(), key=lambda kv: -kv[1])[:max_per_ghost]
        trimmed.append({k: v for k, v in top if v > 0 and v >= floor})
    out: list[dict] = [dict() for _ in weights]
    for comp in _components(trimmed):
        opts = [[(NONE, null_weights[g])] + list(trimmed[g].items()) for g in comp]
        marg = [dict.fromkeys([k for k, _ in o], 0.0) for o in opts]
        total = 0.0
        used: set = set()
        choice: list = [None] * len(comp)

        def rec(i, w):
            nonlocal total
            if w == 0.0:
                return
            if i == len(comp):
                total += w
                for j, k in enumerate(choice):
                    marg[j][k] += w
                return
            for k, wk in opts[i]:
                if k is not NONE and k in used:
                    continue
                choice[i] = k
                if k is not NONE:
                    used.add(k)
                rec(i + 1, w * wk)
                if k is not NONE:
                    used.discard(k)

        rec(0, 1.0)
        for j, g in enumerate(comp):
            if total > 0:
                out[g] = {k: v / total for k, v in marg[j].items()}
            else:
                out[g] = {NONE: 1.0}
    # give dropped candidates a small independent share so every candidate has a number
    for g, w in enumerate(weights):
        dropped = {k: v for k, v in w.items() if k not in out[g]}
        if dropped:
            z = sum(w.values()) + null_weights[g]
            extra = {k: v / z for k, v in dropped.items()}
            scale = 1.0 - sum(extra.values())
            out[g] = {k: v * scale for k, v in out[g].items()} | extra
    return out


def independent_posteriors(weights: list[dict], null_weights: list[float]) -> list[dict]:
    """Same, ignoring the constraint that a vessel explains only one detection."""
    out = []
    for w, w0 in zip(weights, null_weights):
        z = sum(w.values()) + w0
        out.append({NONE: w0 / z} | {k: v / z for k, v in w.items()})
    return out
