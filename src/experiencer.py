"""Stage 3: classify whether a mention belongs to the patient or a family member."""
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression


def context(sents, m):
    """Words from the start of the sentence up to the end of the mention."""
    return " ".join(sents[m["sent"]][:m["end"]]).lower()


def gold_label(m):
    family = m["entity"] in ("R", "FD") or m["entity"].startswith("F")
    return "family" if family else "patient"


class ExperiencerClassifier:
    def __init__(self):
        self.vec = CountVectorizer(ngram_range=(1, 2))
        self.clf = LogisticRegression(max_iter=1000)

    def fit(self, notes):
        texts, labels = [], []
        for sents, ms in notes:
            for m in ms:
                texts.append(context(sents, m))
                labels.append(gold_label(m))
        self.clf.fit(self.vec.fit_transform(texts), labels)
        return self

    def annotate(self, sents, mentions):
        """Add the predicted label to each mention under the key 'exp'."""
        for m in mentions:
            m["exp"] = str(self.clf.predict(self.vec.transform([context(sents, m)]))[0])
        return mentions
