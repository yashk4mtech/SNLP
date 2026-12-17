"""Stage 1: text normalization, sentence splitting and tokenization."""
import re

ABBREVIATIONS = {
    "HTN": "hypertension", "SOB": "shortness of breath", "DM": "diabetes",
    "c/o": "complains of", "h/o": "history of",
}


def preprocess(text):
    """Return the note as a list of sentences, each a list of tokens."""
    for short, full in ABBREVIATIONS.items():
        text = re.sub(rf"(?<!\w){re.escape(short)}(?!\w)", full, text)
    text = re.sub(r"\b(Mr|Mrs|Ms|Dr)\.", r"\1", text)
    sents = [s for s in re.split(r"(?<=[.;])\s+", text.strip()) if s]
    return [re.findall(r"[\w-]+|[^\w\s]", s) for s in sents]
