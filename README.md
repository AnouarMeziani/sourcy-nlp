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

## Methods

- **Rules** use a longest-match lexicon built only from the training split, plus a year pattern.
- **CRF** uses token, affix, shape, script and neighbouring-token features.
- **DziriBERT** and **XLM-R** can be fine-tuned as token classifiers using the optional transformer commands.
- Evaluation uses exact character-span matches and reports micro and per-label precision, recall and F1. Similar titles are grouped before splitting. A fixed seed controls the split.

The learning curve trains the CRF on nested subsets of training groups and evaluates each on the same held-out test set. This is exploratory with a small test set.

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

## Pilot results

[The four-page report](reports/pilot.pdf) and [method notes](reports/pilot.md) describes the local experiment on 120 preliminary annotations from the SOURCY export. Only aggregate results are published. The private titles and annotations are excluded, so the real-data results cannot be independently reproduced from this repository alone. The synthetic dataset and its baseline results are included for a fully public workflow check.

## Repository layout

- `src/sourcy_nlp/` contains the tokenizer, models, evaluation and CLI.
- `data/synthetic.txt` contains hand-written examples with inline labels.
- `data/synthetic.jsonl` contains the compiled spans.
- `tools/compile_examples.py` regenerates the JSONL.
- `tools/annotate.py` is a local annotation editor.
- `demo.py` is the interactive extractor.
- `reports/` contains aggregate results and methodological notes.

## Related work

- [NERDz: A Preliminary Dataset of Named Entities for Algerian](https://aclanthology.org/2022.aacl-short.13/)
- [DziriBERT](https://github.com/alger-ia/dziribert)
- [XLM-RoBERTa](https://huggingface.co/FacebookAI/xlm-roberta-base)
