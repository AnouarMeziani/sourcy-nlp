# Preliminary experiment

## Question

How well can a small labelled sample support exact extraction of automotive attributes from noisy multilingual request titles?

## Data and annotation

The source export contained 347 posts, including 331 requests. A seeded permutation selected 120 request titles using seed 42. Descriptions were excluded. Common phone, URL and email patterns were removed before annotation. The private titles and annotations are kept outside this repository.

The current pilot contains 80 initial AI-assisted annotations, 37 additional AI-assisted annotations and 3 user-saved reviews. The additional pass is not an independent human annotation. No human-human agreement has been measured, and the labels remain provisional. The earlier pilot used the initial annotations throughout. The current results were recomputed after the revision.

## Protocol

A fixed group-aware split produced 84 training, 18 validation and 18 test titles. Titles with normalized character similarity of at least 0.88 were grouped using connected components before splitting. This may miss paraphrases or transliterations. The test set contains 61 annotated spans.

Metrics require an exact match of label and character boundaries. Rules use a training-only lexicon and a year pattern. The CRF uses local token features. Transformer encoders were fine-tuned for three epochs, with the checkpoint selected by validation F1. The model configurations and training code are in the repository.

## Results

| Method | Precision | Recall | Micro F1 |
|---|---:|---:|---:|
| Rules | 0.700 | 0.344 | 0.462 |
| CRF | 0.778 | 0.689 | 0.730 |
| DziriBERT | 0.351 | 0.426 | 0.385 |
| XLM-R | 0.350 | 0.344 | 0.347 |

The CRF learning curve gave test F1 of 0.482, 0.637 and 0.730 with 25%, 50% and 100% of the training groups respectively. These are single-seed observations on the same small test set.

The test sample had no CONDITION spans, so it cannot establish performance on that label. Per-label counts and metrics are in the accompanying JSON files.

## Repeated baseline evaluation

Ten grouped holdouts with seeds 42–51 gave the following descriptive results.

| Method | Mean F1 | Sample SD | Range |
|---|---:|---:|---:|
| Rules | 0.536 | 0.045 | 0.462–0.593 |
| CRF | 0.669 | 0.063 | 0.588–0.740 |

The holdouts overlap and are statistically dependent. These values do not form a confidence interval. Full runs are in `private-repeated-baselines.json`.

## Error inspection

A greedy overlap-based inspection of the CRF test predictions found 9 boundary errors, 9 missed spans, 2 spurious spans and 1 boundary-and-label error. This diagnostic groups overlapping spans separately from the exact-match metric. The local `errors` command exports individual examples for review.

## Limitations and next steps

The test set is very small, the labels are provisional, and results may change substantially with another split or annotation pass. These numbers do not establish that one model is generally superior. Exact spans do not measure semantic normalization or vehicle compatibility.

Independent human annotation and adjudication would strengthen the evidence. Broader sampling and error analysis by language and spelling variation would help establish where the system works. The browser demo uses a separate synthetic-trained model.

## Reproduction

Run `sourcy-nlp evaluate PRIVATE_ANNOTATIONS.jsonl --learning-curve` for the rules and CRF, and the transformer commands in the README for the encoders. Use `revised-pilot.jsonl` from the local private folder for this version. The private annotations are required to reproduce the real-data pilot. Only aggregate outputs are published.
