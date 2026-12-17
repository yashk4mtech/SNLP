"""Stage 4: coreference resolution.

BiLSTM context encoder + gated feature fusion + antecedent scoring MLP,
with hard type constraints and margin-based abstention.
"""
import random

import torch
import torch.nn as nn

SYNONYMS = [{"pain", "ache", "discomfort"},
            {"medication", "drug", "medicine", "aspirin", "metformin", "amlodipine", "ibuprofen"},
            {"scan", "ct", "mri", "x-ray"}]
MALE = {"he", "his", "him", "mr", "father", "brother"}
FEMALE = {"she", "her", "mrs", "ms", "mother", "sister"}
PERSON_PRONOUNS = {"he", "she", "his", "her", "him"}
N_FEATS = 10


def mention_words(sents, m):
    return [w.lower() for w in sents[m["sent"]][m["start"]:m["end"]]]


def gender(words):
    if MALE & set(words):
        return 1
    if FEMALE & set(words):
        return -1
    return 0


def type_compatible(a, b):
    """Hard constraint: can mention a refer back to mention b?"""
    person_like = b["type"] == "PERSON" or (b["type"] == "PRONOUN" and b["person"])
    if a["type"] == "PRONOUN":
        return person_like if a["person"] else not person_like
    if a["type"] == "PERSON":
        return person_like
    return b["type"] == a["type"] or (b["type"] == "PRONOUN" and not b["person"])


def no_constraint(a, b):
    return True


def pair_features(sents, a, b, offsets):
    wa, wb = mention_words(sents, a), mention_words(sents, b)
    ga, gb = gender(wa), gender(wb)
    syn = any(set(wa) & g and set(wb) & g for g in SYNONYMS)
    dist = (offsets[a["sent"]] + a["start"]) - (offsets[b["sent"]] + b["start"])
    return [
        float(ga != 0 and ga == gb), float(ga * gb < 0),            # grammatical
        float(a["type"] == "PRONOUN"),
        dist / 50.0, (a["sent"] - b["sent"]) / 5.0,                 # positional
        float(wa == wb), float(wa[-1] == wb[-1]), float(syn),       # semantic
        float(a["type"] == b["type"]),                              # clinical
        float(a["exp"] == b["exp"]),
    ]


class GatedCoref(nn.Module):
    def __init__(self, vocab_size, emb=48, hid=48):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb)
        self.enc = nn.LSTM(emb, hid, batch_first=True, bidirectional=True)
        d = 2 * hid
        self.gate = nn.Linear(3 * d, N_FEATS)
        self.mlp = nn.Sequential(nn.Linear(3 * d + N_FEATS, 96), nn.ReLU(), nn.Linear(96, 1))
        self.null = nn.Parameter(torch.zeros(1))

    def forward(self, ids, spans, i, cands, feats):
        H = self.enc(self.emb(ids).unsqueeze(0))[0].squeeze(0)
        reps = [H[s:e].mean(0) for s, e in spans]
        scores = [self.null]
        for j, f in zip(cands, feats):
            hi, hj = reps[i], reps[j]
            lo, up = spans[j][0], spans[i][1]
            ctx = H[lo:up].mean(0)
            f = torch.tensor(f)
            g = torch.sigmoid(self.gate(torch.cat([hi, hj, ctx])))
            scores.append(self.mlp(torch.cat([hi, hj, hi * hj, g * f])))
        return torch.cat(scores)


class _OpenGate(nn.Module):
    def forward(self, x):
        return torch.full((N_FEATS,), 30.0)  # sigmoid(30) = 1: features pass unscaled


class NoGate(GatedCoref):
    def __init__(self, vocab_size):
        super().__init__(vocab_size)
        self.gate = _OpenGate()


class NoFeatures(GatedCoref):
    def forward(self, ids, spans, i, cands, feats):
        return super().forward(ids, spans, i, cands, [[0.0] * N_FEATS for _ in feats])


def build_vocab(notes):
    vocab = {"<unk>": 0}
    for sents, _ in notes:
        for s in sents:
            for w in s:
                vocab.setdefault(w.lower(), len(vocab))
    return vocab


def prepare(sents, mentions, vocab, constraint=type_compatible):
    offsets, n = [], 0
    for s in sents:
        offsets.append(n)
        n += len(s)
    ids = torch.tensor([vocab.get(w.lower(), 0) for s in sents for w in s])
    spans = [(offsets[m["sent"]] + m["start"], offsets[m["sent"]] + m["end"]) for m in mentions]
    for m in mentions:
        m["person"] = bool(set(mention_words(sents, m)) & PERSON_PRONOUNS)
    items = []
    for i, a in enumerate(mentions):
        cands = [j for j in range(i) if constraint(a, mentions[j])]
        feats = [pair_features(sents, a, mentions[j], offsets) for j in cands]
        items.append((i, cands, feats))
    return ids, spans, items


def train(model_cls, notes, vocab, seed=42, epochs=4, constraint=type_compatible):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = model_cls(len(vocab))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    data = list(notes)
    for _ in range(epochs):
        rng.shuffle(data)
        for sents, ms in data:
            ids, spans, items = prepare(sents, ms, vocab, constraint)
            losses = []
            for i, cands, feats in items:
                if not cands:
                    continue
                gold = [k + 1 for k, j in enumerate(cands)
                        if ms[j]["entity"] == ms[i]["entity"]] or [0]
                logp = torch.log_softmax(model(ids, spans, i, cands, feats), 0)
                losses.append(-torch.logsumexp(logp[gold], 0))
            if not losses:
                continue
            loss = torch.stack(losses).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def resolve(model, sents, mentions, vocab, tau=0.15, constraint=type_compatible):
    """Return (mention -> cluster id, abstained mentions, ranked candidates per mention)."""
    cluster, ambiguous, options = {}, [], {}
    if not mentions:
        return cluster, ambiguous, options
    ids, spans, items = prepare(sents, mentions, vocab, constraint)
    with torch.no_grad():
        for i, cands, feats in items:
            if not cands:
                cluster[i], options[i] = i, []
                continue
            p = torch.softmax(model(ids, spans, i, cands, feats), 0)
            options[i] = sorted(((None if k == 0 else cands[k - 1], float(v))
                                 for k, v in enumerate(p)), key=lambda x: -x[1])
            top = torch.topk(p, 2)
            if float(top.values[0] - top.values[1]) < tau:
                ambiguous.append(i)
                continue
            k = int(top.indices[0])
            if k == 0 or cands[k - 1] not in cluster:
                cluster[i] = i
            else:
                cluster[i] = cluster[cands[k - 1]]
    return cluster, ambiguous, options
