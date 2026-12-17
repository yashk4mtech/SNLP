"""Statistical language model: word trigram with Jelinek-Mercer interpolation.

P(w | u, v) = l3 * P_ml(w | u, v) + l2 * P_ml(w | v) + l1 * P_add1(w)

Perplexity tells us how similar a note is to the training data. High perplexity
means unfamiliar wording, which is where the CRF and coreference model get unreliable.
"""
import math
from collections import Counter

BOS, EOS, UNK = "<s>", "</s>", "<unk>"


class TrigramLM:
    def __init__(self, lambdas=(0.1, 0.3, 0.6)):
        self.l1, self.l2, self.l3 = lambdas
        self.uni, self.bi, self.tri = Counter(), Counter(), Counter()
        self.ctx1, self.ctx2 = Counter(), Counter()
        self.vocab, self.total = set(), 0

    def fit(self, notes):
        for sents, _ in notes:
            for sent in sents:
                toks = [BOS, BOS] + [w.lower() for w in sent] + [EOS]
                for i in range(2, len(toks)):
                    u, v, w = toks[i - 2:i + 1]
                    self.uni[w] += 1
                    self.bi[v, w] += 1
                    self.tri[u, v, w] += 1
                    self.ctx1[v] += 1
                    self.ctx2[u, v] += 1
                    self.total += 1
        self.vocab = set(self.uni) | {UNK}
        return self

    def prob(self, w, u, v):
        p1 = (self.uni[w] + 1) / (self.total + len(self.vocab))
        p2 = self.bi[v, w] / self.ctx1[v] if self.ctx1[v] else 0.0
        p3 = self.tri[u, v, w] / self.ctx2[u, v] if self.ctx2[u, v] else 0.0
        return self.l1 * p1 + self.l2 * p2 + self.l3 * p3

    def score_sentences(self, sents):
        """Per-token probabilities and overall perplexity for tokenized sentences."""
        tokens, log_sum, n, oov = [], 0.0, 0, 0
        for sent in sents:
            words = [w.lower() for w in sent]
            mapped = [w if w in self.vocab else UNK for w in words]
            toks = [BOS, BOS] + mapped + [EOS]
            for i in range(2, len(toks)):
                p = self.prob(toks[i], toks[i - 2], toks[i - 1])
                log_sum += math.log(p)
                n += 1
                if i - 2 < len(sent):
                    unknown = toks[i] == UNK
                    oov += unknown
                    tokens.append(dict(word=sent[i - 2], prob=p, unknown=unknown))
        words_n = len(tokens)
        return dict(tokens=tokens,
                    perplexity=math.exp(-log_sum / n) if n else 0.0,
                    oov_rate=100 * oov / words_n if words_n else 0.0)

    def corpus_stats(self, notes):
        r = self.score_sentences([s for sents, _ in notes for s in sents])
        return dict(perplexity=r["perplexity"], oov_rate=r["oov_rate"])
