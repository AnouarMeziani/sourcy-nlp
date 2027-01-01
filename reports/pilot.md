# Preliminary experiment

## Question

How well can a small labelled sample support exact extraction of automotive attributes from noisy multilingual request titles?

## Data and annotation

The source export contained 347 posts, including 331 requests. We sampled 120 request titles using NumPy's seeded permutation (seed 42). Descriptions were excluded. Common phone, URL and email patterns were removed before annotation. The private title file and annotations are kept outside this repository.

The annotations were created with AI assistance and a preliminary pass over the sampled titles. They have not been independently reviewed or adjudicated. They are provisional labels and may contain errors. No inter-annotator agreement has been measured. The sample includes French, Arabic-script and Latin-script text. Script is not a reliable language label.

## Protocol

A fixed group-aware split produced 84 training, 18 validation and 18 test titles. Titles with normalized character similarity of at least 0.88 were grouped using connected components before splitting. This may miss paraphrases or transliterations. The test set contains 57 annotated spans.

Metrics require an exact match of label and character boundaries. Rules use a training-only lexicon and a year pattern. The CRF uses local token features. Transformer encoders were fine-tuned for three epochs, with the checkpoint selected by validation F1. The model configurations and training code are in the repository.

## Results

| Method | Precision | Recall | Micro F1 |
|---|---:|---:|---:|
| Rules | 0.667 | 0.351 | 0.460 |
| CRF | 0.714 | 0.614 | 0.660 |
| DziriBERT | 0.347 | 0.439 | 0.388 |
| XLM-R | 0.316 | 0.316 | 0.316 |

The CRF learning curve gave test F1 of 0.526, 0.642 and 0.660 with 25%, 50% and 100% of the training groups respectively. These are single-seed observations on the same small test set.

The test sample had no CONDITION spans, so it cannot establish performance on that label. Per-label counts and metrics are in the accompanying JSON files.

## Repeated baseline evaluation

Ten grouped holdouts with seeds 42–51 gave the following descriptive results.

| Method | Mean F1 | Sample SD | Range |
|---|---:|---:|---:|
| Rules | 0.523 | 0.052 | 0.460–0.593 |
| CRF | 0.658 | 0.053 | 0.564–0.758 |

The holdouts overlap and are statistically dependent. These values do not form a confidence interval. Full runs are in `private-repeated-baselines.json`.

## Error inspection

A greedy overlap-based inspection of the CRF test predictions found 12 boundary errors, 10 missed spans and 2 spurious spans. This diagnostic groups overlapping spans separately from the exact-match metric. The local `errors` command exports individual examples for review.

## Limitations and next steps

The test set is very small, the labels are provisional, and results may change substantially with another split or annotation pass. These numbers do not establish that one model is generally superior. Exact spans do not measure semantic normalization or vehicle compatibility.

The next steps are independent annotation and adjudication, broader sampling and error analysis by language and spelling variation. The demo currently uses synthetic examples by default. A deployment should route uncertain or missing fields to a human reviewer.

## Reproduction

Run `sourcy-nlp evaluate PRIVATE_ANNOTATIONS.jsonl --learning-curve` for the rules and CRF, and the transformer commands in the README for the encoders. The private annotations are required to reproduce the real-data pilot. Only aggregate outputs are published.
