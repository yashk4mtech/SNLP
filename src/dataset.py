"""Synthetic clinical note generator and loader for the out-of-template test set."""
import random
import re

NAMES_M = ["Sharma", "Patel", "Khan", "Iyer", "Desai", "Rao"]
NAMES_F = ["Mehta", "Shah", "Nair", "Joshi", "Gupta", "Das"]
PROBLEMS = [("severe chest pain", "the pain"), ("persistent headache", "the headache"),
            ("high fever", "the fever"), ("dry cough", "the cough"),
            ("abdominal pain", "the discomfort"), ("back pain", "the ache")]
DRUGS = ["aspirin", "metformin", "amlodipine", "ibuprofen"]
TESTS = [("a CT scan", "the scan"), ("an MRI", "the scan"), ("an X-ray", "the scan")]
FAMILY_DIS = ["diabetes", "hypertension", "asthma", "arthritis"]


def make_note():
    """Return sentences; each sentence is a list of (text, type, entity_id) chunks."""
    male = random.random() < .5
    title = "Mr" if male else "Mrs"
    name = random.choice(NAMES_M if male else NAMES_F)
    sub, pos = ("He", "His") if male else ("She", "Her")
    prob, prob2 = random.choice(PROBLEMS)
    drug = random.choice(DRUGS)
    test, test2 = random.choice(TESTS)
    rel_m = random.random() < .5
    rel = random.choice(["father", "brother"] if rel_m else ["mother", "sister"])
    rsub = "he" if rel_m else "she"
    P, PR, T, TE, R = "P", "PR", "T", "TE", "R"
    person = lambda t, e=P: (t, "PERSON", e)
    pron = lambda t, e: (t, "PRONOUN", e)
    o = lambda t: (t, "O", None)
    s = [[person(f"{title} {name}"), o(random.choice(["was admitted with", "presented with",
          "came in with", "reported"])), (prob, "PROBLEM", PR), o(".")]]
    body = [
        [pron(sub, P), o(random.choice(["was started on", "was given", "received"])),
         (drug, "TREATMENT", T), o(".")],
        [(prob2, "PROBLEM", PR), o(random.choice(["subsided after two days .",
         "improved overnight .", "worsened on day three ."]))],
        [pron("It", PR), o(random.choice(["recurred when", "returned after"])),
         ("the medication", "TREATMENT", T), o("was stopped .")],
        [(test, "TEST", TE), o("was ordered .")],
        [(test2, "TEST", TE), o(random.choice(["was normal .", "showed no abnormality ."]))],
    ]
    keep = sorted(random.sample(range(len(body)), random.randint(3, 5)))
    if 4 in keep and 3 not in keep:
        keep.remove(4)
    if 2 in keep and 0 not in keep:
        keep.insert(0, 0)
    s += [body[k] for k in keep]
    s.append([pron(pos, P), person(rel, R), o("had"),
              (random.choice(FAMILY_DIS), "PROBLEM", "FD"), o(";"), ])
    s.append([pron(rsub, R), o(random.choice(["died at 60 .", "was treated for years .",
              "passed away last year ."]))])
    return s


def flatten(note):
    """Convert chunks to (tokenized sentences, gold mentions)."""
    sents, mentions = [], []
    for si, sent in enumerate(note):
        toks = []
        for text, typ, ent in sent:
            words = text.split()
            if typ != "O":
                mentions.append(dict(sent=si, start=len(toks), end=len(toks) + len(words),
                                     type=typ, entity=ent))
            toks += words
        sents.append(toks)
    return sents, mentions


def generate(n, seed):
    random.seed(seed)
    return [flatten(make_note()) for _ in range(n)]


def load_annotated(path):
    """Notes separated by blank lines, one sentence per line, [text|TYPE|entity]."""
    notes = []
    for block in open(path, encoding="utf-8").read().strip().split("\n\n"):
        sents, mentions = [], []
        for si, line in enumerate(block.splitlines()):
            toks = []
            for part in re.split(r"(\[[^\]]+\])", line):
                if part.startswith("["):
                    text, typ, ent = part[1:-1].split("|")
                    words = re.findall(r"[\w-]+|[^\w\s]", text)
                    mentions.append(dict(sent=si, start=len(toks), end=len(toks) + len(words),
                                         type=typ, entity=ent))
                else:
                    words = re.findall(r"[\w-]+|[^\w\s]", part)
                toks += words
            sents.append(toks)
        notes.append((sents, mentions))
    return notes
