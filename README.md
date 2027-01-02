# SOURCY NLP

Information extraction for noisy automotive requests in French and Algerian Arabic/Darija, including Latin-script text. The project explores how to recover part names, vehicle attributes and other details when labelled data is scarce.

**Example**

```text
Khasni parchoc Toyota Fortuner 2018
```

```json
{"part": ["parchoc"], "make": ["Toyota"], "model": ["Fortuner"], "year": ["2018"]}
```

The extractor returns spans copied from the input. It does not infer a missing vehicle, certify compatibility or translate values into a canonical catalogue.

## Browser demo

[Open the interactive demo](https://anouarmeziani.github.io/sourcy-nlp/). It runs a CRF trained on 50 synthetic examples entirely in the browser. The private pilot results refer to a separate model trained on the private annotated sample.

## Quick start

Python 3.10 or later is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,demo]'
pytest
sourcy-nlp predict data/synthetic.jsonl 'Khasni parchoc Toyota Fortuner 2018'
sourcy-nlp evaluate data/synthetic.jsonl --learning-curve
streamlit run demo.py
```

The default demo trains on the included **synthetic** examples. They illustrate the workflow and do not establish performance on real requests.

## Prediction scores

The CRF now returns a score for each extracted span. The score is the geometric mean of the model's predicted token tag probabilities within that span. It can help rank predictions for review. The score has not been calibrated to measure the probability that an entire field is correct.

The browser demo displays scores on each field. To include them in CLI output, run

```bash
sourcy-nlp predict data/synthetic.jsonl 'Khasni parchoc Toyota Fortuner 2018' --confidence
```

The Python and browser implementations use the same scoring formula. The rules baseline does not provide scores.

## Methods

- **Rules** use a longest-match lexicon built only from the training split, plus a year pattern.
- **CRF** uses token, affix, shape, script and neighbouring-token features.
- **DziriBERT** and **XLM-R** can be fine-tuned as token classifiers using the optional transformer commands.
- Evaluation uses exact character-span matches and reports micro and per-label precision, recall and F1. Similar titles are grouped before splitting. A fixed seed controls the split.

The learning curve trains the CRF on nested subsets of training groups and evaluates each on the same held-out test set. This is exploratory with a small test set.

For repeated grouped holdouts with fixed model settings

```bash
mkdir -p artifacts
sourcy-nlp repeat data/synthetic.jsonl --output artifacts/repeated.json
```

The [private repeated-split report](reports/private-repeated-baselines.json) summarizes ten exploratory runs. The holdouts overlap, so the reported standard deviation is descriptive.

## Transformer experiments

```bash
python -m pip install -e '.[transformers]'
sourcy-nlp transformer data/synthetic.jsonl --model dziribert \
  --output artifacts/dziri --report artifacts/dziri.json
sourcy-nlp transformer data/synthetic.jsonl --model xlmr \
  --output artifacts/xlmr --report artifacts/xlmr.json
```

These commands download pretrained weights and can require substantial memory and time. The best epoch is selected on validation F1. The test set is evaluated after loading that checkpoint. Use `--device cpu`, `--device mps` or `--device cuda` to override automatic device selection. Inputs are limited to 96 subword tokens.

## Work with a private export

Keep the export and annotations outside the repository. The preparation command selects request titles only, removes common contact patterns and creates empty span lists. **Review the output manually for identifying information.** Automatic redaction is incomplete.

```bash
mkdir -p private
sourcy-nlp prepare /path/to/posts_rows.csv private/templates.jsonl --limit 120
SOURCY_ANNOTATION_FILE=private/templates.jsonl streamlit run tools/annotate.py
```

Annotate each title before evaluation. The editor saves in place. For a second annotation pass, give an independent annotator a separate copy without the first person's labels. Compare and adjudicate disagreements before reporting agreement or treating labels as a reference standard.

Each JSONL record has an `id`, `text` and a list of `spans`. Each span contains a `label`, inclusive `start` and exclusive `end` measured in Python Unicode characters. Supported labels are PART, MAKE, MODEL, YEAR, ENGINE, SIDE and CONDITION. Label only explicit text. Keep multiword phrases together, omit absent values and avoid overlapping spans. A vehicle model is distinct from its manufacturer. ENGINE covers explicit engine specifications such as displacement, fuel or engine code. SIDE covers location on the vehicle. CONDITION covers explicit new/used condition.

```bash
sourcy-nlp evaluate private/templates.jsonl --learning-curve --output private/results.json
SOURCY_TRAINING_JSONL=private/templates.jsonl streamlit run demo.py
```

For local error inspection, run `sourcy-nlp errors private/templates.jsonl --output private/errors.jsonl`. This file contains private titles.

Use the environment variable only with a fully annotated file. The editor tracks reviewed records in a neighbouring file. Do not publish private titles, contacts, raw exports or checkpoints trained on private data without reviewing their suitability for release.

## Blind review

Create a random subset with the original annotations removed. Keep it local and give it to a reviewer who has not seen the preliminary labels.

```bash
sourcy-nlp review-pack private/annotated.jsonl private/blind.jsonl --count 40
SOURCY_ANNOTATION_FILE=private/blind.jsonl streamlit run tools/annotate.py
sourcy-nlp agreement private/annotated.jsonl private/blind.jsonl --reviewed-ids private/blind.jsonl.reviewed.json
```

Save every reviewed record in the editor, including records with no entities. Agreement compares the review with the preliminary labels using exact-span F1 and token-level BIO Cohen's kappa. This is AI-assisted reference versus reviewer agreement unless both sets were independently human-labelled. Resolve disagreements before rerunning the experiment. To replace the completed subset with the reviewer's labels

```bash
sourcy-nlp merge-review private/annotated.jsonl private/blind.jsonl   --reviewed-ids private/blind.jsonl.reviewed.json --output private/partially-reviewed.jsonl
```

The remaining records retain their preliminary labels.

## Pilot results

[The four-page report](reports/pilot.pdf) and [method notes](reports/pilot.md) describe the local experiment on 120 preliminary annotations from the SOURCY export. Only aggregate results are published. The private titles and annotations are excluded, so the real-data results cannot be independently reproduced from this repository alone. The synthetic dataset and its baseline results are included for a fully public workflow check.

## Repository layout

- `src/sourcy_nlp/` contains the tokenizer, models, evaluation and CLI.
- `data/synthetic.txt` contains hand-written examples with inline labels.
- `data/synthetic.jsonl` contains the compiled spans.
- `tools/compile_examples.py` regenerates the JSONL.
- `tools/annotate.py` is a local annotation editor.
- `demo.py` is the local extractor.
- `docs/` contains the browser demo and synthetic-trained CRF.
- `tools/export_browser_model.py` regenerates the browser model and parity fixture.
- `reports/` contains aggregate results and methodological notes.

## Related work

- [NERDz: A Preliminary Dataset of Named Entities for Algerian](https://aclanthology.org/2022.aacl-short.13/)
- [DziriBERT](https://github.com/alger-ia/dziribert)
- [XLM-RoBERTa](https://huggingface.co/FacebookAI/xlm-roberta-base)
