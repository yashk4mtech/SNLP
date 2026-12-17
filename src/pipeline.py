"""End-to-end pipeline: training, saving/loading and inference on raw text."""
import pickle
from pathlib import Path

import torch

from . import coreference as coref
from .dataset import generate
from .experiencer import ExperiencerClassifier, gold_label
from .language_model import TrigramLM
from .mention_detector import MentionDetector
from .preprocessing import preprocess

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"


class ClinicalPipeline:
    def __init__(self, detector, experiencer, lm, coref_model, vocab):
        self.detector, self.experiencer, self.lm = detector, experiencer, lm
        self.coref_model, self.vocab = coref_model, vocab

    @classmethod
    def train(cls, log=print):
        notes = generate(500, seed=42)
        log("[1/4] training CRF mention detector")
        detector = MentionDetector().fit(notes)
        log("[2/4] training experiencer classifier")
        experiencer = ExperiencerClassifier().fit(notes)
        log("[3/4] training trigram language model")
        lm = TrigramLM().fit(notes)
        log("[4/4] training coreference model (about a minute on CPU)")
        for _, ms in notes:  # the scorer is trained with gold experiencer labels
            for m in ms:
                m["exp"] = gold_label(m)
        vocab = coref.build_vocab(notes)
        model = coref.train(coref.GatedCoref, notes[:250], vocab, seed=42)
        return cls(detector, experiencer, lm, model, vocab)

    def save(self):
        MODEL_DIR.mkdir(exist_ok=True)
        with open(MODEL_DIR / "statistical.pkl", "wb") as f:
            pickle.dump(dict(detector=self.detector, experiencer=self.experiencer,
                             lm=self.lm, vocab=self.vocab), f)
        torch.save(self.coref_model.state_dict(), MODEL_DIR / "coref.pt")

    @classmethod
    def load(cls):
        with open(MODEL_DIR / "statistical.pkl", "rb") as f:
            d = pickle.load(f)
        model = coref.GatedCoref(len(d["vocab"]))
        model.load_state_dict(torch.load(MODEL_DIR / "coref.pt", weights_only=True))
        return cls(d["detector"], d["experiencer"], d["lm"], model, d["vocab"])

    @classmethod
    def load_or_train(cls, log=print):
        try:
            return cls.load()
        except Exception as e:  # missing files or a library version mismatch
            log(f"Saved models could not be loaded ({type(e).__name__}). Training now...")
            p = cls.train(log)
            p.save()
            return p

    def analyze(self, text, tau=0.15):
        sents = preprocess(text)
        mentions = self.experiencer.annotate(sents, self.detector.predict(sents))
        clusters, ambiguous, options = coref.resolve(self.coref_model, sents, mentions,
                                                     self.vocab, tau)
        out_mentions = []
        for i, m in enumerate(mentions):
            out_mentions.append(dict(
                sent=m["sent"], start=m["start"], end=m["end"], type=m["type"], exp=m["exp"],
                text=" ".join(sents[m["sent"]][m["start"]:m["end"]]),
                options=[dict(j=j, p=p) for j, p in options.get(i, [])]))
        return dict(sentences=sents, mentions=out_mentions, clusters=clusters,
                    ambiguous=ambiguous, structured=self._structure(out_mentions, clusters, ambiguous))

    @staticmethod
    def _structure(mentions, clusters, ambiguous):
        groups = {}
        for i, c in clusters.items():
            groups.setdefault(c, []).append(i)
        out = {"persons": [], "symptoms": [], "treatments": [], "tests": [], "family_history": [],
               "needs_review": [mentions[i]["text"] for i in ambiguous]}
        keys = {"PERSON": "persons", "PROBLEM": "symptoms", "TREATMENT": "treatments", "TEST": "tests"}
        for members in groups.values():
            head = mentions[members[0]]
            key = keys.get(head["type"])
            if key == "symptoms" and head["exp"] == "family":
                key = "family_history"
            if key:
                out[key].append([mentions[i]["text"] for i in members])
        return out
