"""Rule-based coreference baseline: recency + type + gender + head-word match."""
from . import coreference as c
from .metrics import clusters_of, coref_scores


def evaluate_baseline(notes):
    pairs = []
    for sents, ms in notes:
        cluster = {}
        for i, a in enumerate(ms):
            wa = c.mention_words(sents, a)
            a["person"] = bool(set(wa) & c.PERSON_PRONOUNS)
            cluster[i] = i
            for j in range(i - 1, -1, -1):
                b = ms[j]
                if not c.type_compatible(a, b):
                    continue
                wb = c.mention_words(sents, b)
                if a["type"] == "PRONOUN":
                    ok = c.gender(wa) * c.gender(wb) >= 0
                else:
                    ok = wa[-1] == wb[-1] or any(set(wa) & g and set(wb) & g for g in c.SYNONYMS)
                if ok:
                    cluster[i] = cluster[j]
                    break
        pairs.append((clusters_of(ms, lambda i, m: m["entity"]),
                      clusters_of(ms, lambda i, m: cluster[i])))
    return coref_scores(pairs)
