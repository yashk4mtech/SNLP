"""All experiments reported in the Stage 3 report, plus language model statistics."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from . import coreference as coref
from .baseline import evaluate_baseline
from .dataset import generate, load_annotated
from .experiencer import ExperiencerClassifier, gold_label
from .language_model import TrigramLM
from .mention_detector import MentionDetector
from .metrics import clusters_of, coref_scores, f1
from .pipeline import ROOT

SEEDS = [42, 43, 44, 45, 46]
VARIANTS = {
    "Full model": (coref.GatedCoref, coref.type_compatible),
    "w/o gate": (coref.NoGate, coref.type_compatible),
    "w/o handcrafted features": (coref.NoFeatures, coref.type_compatible),
    "w/o type constraints": (coref.GatedCoref, coref.no_constraint),
}


def eval_coref(model, notes, vocab, constraint):
    pairs = []
    for sents, ms in notes:
        cluster, _, _ = coref.resolve(model, sents, ms, vocab, tau=-1.0, constraint=constraint)
        pairs.append((clusters_of(ms, lambda i, m: m["entity"]),
                      clusters_of(ms, lambda i, m: cluster[i])))
    return coref_scores(pairs)


def abstention_curve(model, notes, vocab, taus):
    decisions = []
    with torch.no_grad():
        for sents, ms in notes:
            ids, spans, items = coref.prepare(sents, ms, vocab)
            for i, cands, feats in items:
                if not cands:
                    continue
                p = torch.softmax(model(ids, spans, i, cands, feats), 0)
                top = torch.topk(p, 2)
                k = int(top.indices[0])
                gold = {j for j in cands if ms[j]["entity"] == ms[i]["entity"]}
                ok = (not gold) if k == 0 else cands[k - 1] in gold
                decisions.append((float(top.values[0] - top.values[1]), ok))
    out = []
    for t in taus:
        kept = [ok for margin, ok in decisions if margin >= t]
        out.append(dict(tau=t, coverage=100 * len(kept) / len(decisions),
                        accuracy=100 * float(np.mean(kept)) if kept else None))
    return out


def run():
    train_notes = generate(500, seed=42)
    sets = {"Synthetic test": generate(200, seed=2026),
            "Out-of-template test": load_annotated(ROOT / "data" / "challenge_notes.txt")}
    res = {"sizes": {k: dict(notes=len(v), mentions=sum(len(m) for _, m in v))
                     for k, v in sets.items()}}

    print("mention detection")
    detector = MentionDetector().fit(train_notes)
    res["mention_detection"] = {}
    for name, notes in sets.items():
        tp = n_pred = n_gold = 0
        key = lambda m: (m["sent"], m["start"], m["end"], m["type"])
        for sents, ms in notes:
            p, g = {key(m) for m in detector.predict(sents)}, {key(m) for m in ms}
            tp += len(p & g)
            n_pred += len(p)
            n_gold += len(g)
        pr, rc = tp / max(n_pred, 1), tp / n_gold
        res["mention_detection"][name] = dict(P=100 * pr, R=100 * rc, F1=100 * f1(pr, rc))

    print("experiencer classification")
    clf = ExperiencerClassifier().fit(train_notes)
    res["experiencer"] = {}
    for name, notes in sets.items():
        gold, pred = [], []
        for sents, ms in notes:
            clf.annotate(sents, ms)
            gold += [gold_label(m) for m in ms]
            pred += [m["exp"] for m in ms]
        res["experiencer"][name] = dict(accuracy=100 * accuracy_score(gold, pred),
                                        macro_F1=100 * f1_score(gold, pred, average="macro"))
    for _, ms in train_notes:  # training uses gold experiencer labels
        for m in ms:
            m["exp"] = gold_label(m)

    print("language model")
    lm = TrigramLM().fit(train_notes)
    res["language_model"] = {name: lm.corpus_stats(notes) for name, notes in sets.items()}

    vocab = coref.build_vocab(train_notes)
    scores = {name: {"Rule-based baseline": {k: [v] for k, v in evaluate_baseline(n).items()}}
              for name, n in sets.items()}
    full_model = None
    for vname, (cls, constraint) in VARIANTS.items():
        for seed in SEEDS:
            print(f"coreference: {vname}, seed {seed}", flush=True)
            model = coref.train(cls, train_notes[:250], vocab, seed, constraint=constraint)
            if vname == "Full model" and seed == 42:
                full_model = model
            for name, notes in sets.items():
                bucket = scores[name].setdefault(vname, {})
                for k, v in eval_coref(model, notes, vocab, constraint).items():
                    bucket.setdefault(k, []).append(v)
    res["coref"] = {name: {s: {k: dict(mean=float(np.mean(v)), std=float(np.std(v)))
                               for k, v in m.items()} for s, m in systems.items()}
                    for name, systems in scores.items()}
    res["abstention"] = abstention_curve(full_model, sets["Out-of-template test"], vocab,
                                         [0, .15, .3, .5, .7, .9, .95, .99])

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with open(out / "results.json", "w") as f:
        json.dump(res, f, indent=2)
    make_figures(res, out)
    print_summary(res)


def print_summary(res):
    print("\nCoNLL F1, out-of-template test set")
    for system, m in res["coref"]["Out-of-template test"].items():
        print(f"  {system:<26} {m['CoNLL']['mean']:5.1f} +/- {m['CoNLL']['std']:.1f}")
    print(f"\nSaved results to {ROOT / 'results'}")


def make_figures(res, out):
    systems = list(res["coref"]["Synthetic test"])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(systems))
    for off, (name, color) in zip((-.2, .2), (("Synthetic test", "#9bb1d4"),
                                             ("Out-of-template test", "#26407c"))):
        means = [res["coref"][name][s]["CoNLL"]["mean"] for s in systems]
        errs = [res["coref"][name][s]["CoNLL"]["std"] for s in systems]
        bars = ax.barh(y + off, means, .38, xerr=errs, label=name, color=color, capsize=3)
        ax.bar_label(bars, labels=[f"{v:.1f}" for v in means], padding=5, fontsize=8)
    ax.set_yticks(y, systems)
    ax.invert_yaxis()
    ax.set_xlim(0, 115)
    ax.set_xlabel("CoNLL F1 (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "coref_comparison.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    pts = [p for p in res["abstention"] if p["accuracy"] is not None]
    ax.plot([p["coverage"] for p in pts], [p["accuracy"] for p in pts], "o-", color="#26407c")
    for p in pts:
        ax.annotate(f"$\\tau$={p['tau']:g}", (p["coverage"], p["accuracy"]),
                    textcoords="offset points", xytext=(4, 7), fontsize=7)
    ax.set_xlabel("Coverage: decisions made automatically (%)")
    ax.set_ylabel("Accuracy on those decisions (%)")
    ax.grid(alpha=.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "abstention_curve.png", dpi=200)
    plt.close(fig)
