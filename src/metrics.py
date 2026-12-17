"""Coreference evaluation metrics implemented from scratch: MUC, B-cubed, CEAF-e."""
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment


def _muc_half(key, resp):
    where = {m: i for i, c in enumerate(resp) for m in c}
    num = den = 0
    for c in key:
        parts = {where.get(m, ("missing", m)) for m in c}
        num += len(c) - len(parts)
        den += len(c) - 1
    return num, den


def _b3_half(key, resp):
    where = {m: set(c) for c in resp for m in c}
    num = den = 0
    for c in key:
        for m in c:
            num += len(set(c) & where.get(m, set())) / len(c)
            den += 1
    return num, den


def _ceaf_counts(key, resp):
    if not key or not resp:
        return 0, len(key), len(resp)
    sim = np.array([[2 * len(set(k) & set(r)) / (len(k) + len(r)) for r in resp] for k in key])
    r, c = linear_sum_assignment(-sim)
    return sim[r, c].sum(), len(key), len(resp)


def f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def coref_scores(pairs):
    """Corpus-level scores from a list of (gold_clusters, predicted_clusters)."""
    t = Counter()
    for key, resp in pairs:
        for name, fn in (("muc", _muc_half), ("b3", _b3_half)):
            n, d = fn(key, resp)
            t[name + "rn"] += n
            t[name + "rd"] += d
            n, d = fn(resp, key)
            t[name + "pn"] += n
            t[name + "pd"] += d
        s, k, r = _ceaf_counts(key, resp)
        t["ceafs"] += s
        t["ceafk"] += k
        t["ceafr"] += r
    div = lambda a, b: t[a] / t[b] if t[b] else 0.0
    out = {"MUC": f1(div("mucpn", "mucpd"), div("mucrn", "mucrd")),
           "B3": f1(div("b3pn", "b3pd"), div("b3rn", "b3rd")),
           "CEAFe": f1(div("ceafs", "ceafr"), div("ceafs", "ceafk"))}
    out["CoNLL"] = sum(out.values()) / 3
    return {k: 100 * v for k, v in out.items()}


def clusters_of(mentions, label):
    groups = {}
    for i, m in enumerate(mentions):
        groups.setdefault(label(i, m), []).append((m["sent"], m["start"], m["end"]))
    return list(groups.values())
