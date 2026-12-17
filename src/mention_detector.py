"""Stage 2: mention detection as BIO sequence labeling with a linear-chain CRF."""
import sklearn_crfsuite


def token_features(sent, i):
    w = sent[i]
    f = {"w": w.lower(), "suf3": w[-3:].lower(), "title": w.istitle(), "upper": w.isupper(),
         "digit": w.isdigit(), "first": i == 0}
    for d in (-2, -1, 1, 2):
        f[f"w{d:+d}"] = sent[i + d].lower() if 0 <= i + d < len(sent) else "<pad>"
    return f


def bio_tags(sents, mentions):
    tags = [["O"] * len(s) for s in sents]
    for m in mentions:
        for k in range(m["start"], m["end"]):
            tags[m["sent"]][k] = ("B-" if k == m["start"] else "I-") + m["type"]
    return tags


def decode_bio(tags):
    out = []
    for si, sent in enumerate(tags):
        cur = None
        for i, t in enumerate(sent):
            if t.startswith("B-") or (t.startswith("I-") and (not cur or cur["type"] != t[2:])):
                cur = dict(sent=si, start=i, end=i + 1, type=t[2:])
                out.append(cur)
            elif t.startswith("I-"):
                cur["end"] = i + 1
            else:
                cur = None
    return out


class MentionDetector:
    def __init__(self):
        self.crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.1, c2=0.1, max_iterations=80)

    @staticmethod
    def _features(sents):
        return [[token_features(s, i) for i in range(len(s))] for s in sents]

    def fit(self, notes):
        X = [f for sents, _ in notes for f in self._features(sents)]
        self.crf.fit(X, [t for sents, ms in notes for t in bio_tags(sents, ms)])
        return self

    def predict(self, sents):
        if not sents:
            return []
        return decode_bio(self.crf.predict(self._features(sents)))
