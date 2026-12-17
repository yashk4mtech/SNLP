# Intelligent Healthcare Document Understanding and Clinical Information Extraction

Statistical Natural Language Processing micro-project.
It reads a clinical note, finds the medical mentions, links the ones that refer to the same entity, and outputs structured patient information.

> Research prototype trained on synthetic data. Not for clinical use.

## Setup

Needs Python 3.10 or newer.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python main.py serve              # web app at http://localhost:8000
python main.py predict "Mr. Sharma was admitted with chest pain. He was started on aspirin."
python main.py train              # retrain all models (about 1 minute on CPU)
python main.py evaluate           # rerun all experiments (about 10 minutes on CPU)
```

Trained models are included in `models/`. If they don't load on your library versions, the app retrains them automatically.

## Architecture

```
 clinical note
       |
 [1] Preprocessing           src/preprocessing.py     abbreviations, sentences, tokens
       |
 [2] Mention detection       src/mention_detector.py  linear-chain CRF, BIO tagging
       |
 [3] Experiencer             src/experiencer.py       logistic regression: patient / family
       |
 [4] Coreference             src/coreference.py       BiLSTM + type constraints
       |                                              + gated scorer + abstention
 [5] Structured output       src/pipeline.py          symptoms, treatments, tests,
                                                      family history, needs review

 Alongside: trigram language model (src/language_model.py) for perplexity / familiarity
```

## Project structure

| Path | What it contains |
|---|---|
| `main.py` | Command line entry point |
| `src/preprocessing.py` | Normalization, sentence splitting, tokenization |
| `src/dataset.py` | Synthetic note generator, annotated-file loader |
| `src/mention_detector.py` | CRF features, BIO encoding and decoding |
| `src/experiencer.py` | Patient vs. family classifier |
| `src/language_model.py` | Word trigram model with Jelinek-Mercer interpolation |
| `src/coreference.py` | Neural coreference model, ablation variants, training, inference |
| `src/baseline.py` | Rule-based coreference baseline |
| `src/metrics.py` | MUC, B-cubed, CEAF-e and CoNLL F1, implemented from scratch |
| `src/experiments.py` | All experiments, tables and figures |
| `src/pipeline.py` | Ties the stages together; save and load |
| `src/server.py` | Small web server (standard library only) |
| `web/` | Frontend: plain HTML, CSS, JavaScript |
| `data/` | 24 out-of-template test notes with inline annotations |
| `models/` | Trained weights |
| `results/` | Metrics (JSON) and figures |

## SNLP concepts used

| Concept | Where |
|---|---|
| Tokenization, sentence segmentation, regex normalization | `preprocessing.py` |
| Sequence labeling, CRF, Viterbi decoding, BIO scheme | `mention_detector.py` |
| Bag-of-words / n-gram features, text classification | `experiencer.py` |
| n-gram language models, smoothing by interpolation, perplexity, OOV | `language_model.py` |
| Word embeddings, BiLSTM contextual encoding | `coreference.py` |
| Coreference resolution, antecedent ranking | `coreference.py` |
| Precision, recall, F1, MUC, B-cubed, CEAF-e, ablation study | `metrics.py`, `experiments.py` |

## Results

| | Synthetic test | Out-of-template test |
|---|---|---|
| Mention detection F1 | 100.0 | 58.8 |
| Experiencer accuracy | 91.4 | 91.1 |
| Language model perplexity | 2.3 | 1886.6 |
| Out-of-vocabulary words | 0.0% | 52.0% |

Coreference on the out-of-template set (gold mentions, 5 seeds):

| System | CoNLL F1 |
|---|---|
| Rule-based baseline | **96.0** |
| Full model | 93.7 ± 2.6 |
| Without gate | 93.8 ± 2.4 |
| Without handcrafted features | 92.5 ± 2.6 |
| Without type constraints | 87.6 ± 6.0 |

## Findings

- Type constraints are the most useful component of the coreference model.
- The gating mechanism gives no measurable improvement at this data scale.
- A rule-based baseline is still stronger on short notes.
- Mention detection degrades sharply on unseen wording. The language model shows why: about half the words in those notes never appear in training.
- Abstention raises linking accuracy from 88.2% to 95.3% at 84.2% coverage (threshold examined on the test set).

## Limitations

- Trained on template-generated notes; not evaluated on real hospital records.
- The 24 out-of-template notes were authored with AI assistance and are not clinician-validated.
- Coreference scores use gold mention spans.
- Planned: Bio_ClinicalBERT encoder, evaluation on i2b2/VA 2011 and RadCoref.
