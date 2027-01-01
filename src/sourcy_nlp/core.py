"""Tokenization, span validation, BIO conversion and exact-span evaluation."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
import regex

LABELS = ("PART", "MAKE", "MODEL", "YEAR", "ENGINE", "SIDE", "CONDITION")
TOKEN = regex.compile(r"\p{L}[\p{L}\p{M}]*|\p{N}+|[^\s]")
YEAR = regex.compile(r"(?:19[5-9]\d|20[0-3]\d)\Z")


def tokenize(text):
    return [(m.group(), m.start(), m.end()) for m in TOKEN.finditer(text)]


def redact(text):
    """Remove common contact patterns before local annotation. Review manually too."""
    text = regex.sub(r"https?://\S+|www\.\S+", "[URL]", str(text))
    text = regex.sub(r"(?<!\d)(?:\+?213|0)[567](?:[ .()-]*\d){8}(?!\d)", "[PHONE]", text)
    text = regex.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", "[EMAIL]", text)
    return " ".join(text.split())


def validate(record):
    text = record["text"]
    bounds = {(s, e) for _, s, e in tokenize(text)}
    starts = {s for s, _ in bounds}
    ends = {e for _, e in bounds}
    last = -1
    for span in sorted(record["spans"], key=lambda x: x["start"]):
        s, e = span["start"], span["end"]
        if span["label"] not in LABELS or s not in starts or e not in ends or s >= e:
            raise ValueError(f"Invalid span {span!r} in record {record.get('id')}")
        if s < last:
            raise ValueError(f"Overlapping spans in record {record.get('id')}: {span!r}")
        last = e
    return record


def bio(record):
    validate(record)
    tokens = tokenize(record["text"])
    tags = ["O"] * len(tokens)
    for span in record["spans"]:
        indices = [i for i, (_, s, e) in enumerate(tokens) if s >= span["start"] and e <= span["end"]]
        for j, i in enumerate(indices):
            tags[i] = ("B-" if j == 0 else "I-") + span["label"]
    return tokens, tags


def decode(tokens, tags):
    spans = []
    active = None
    for (_, start, end), tag in zip(tokens, tags):
        if tag == "O" or "-" not in tag:
            active = None
            continue
        prefix, label = tag.split("-", 1)
        if label not in LABELS:
            active = None
            continue
        if prefix == "I" and active is not None and active["label"] == label:
            active["end"] = end
        else:
            active = {"start": start, "end": end, "label": label}
            spans.append(active)
    return spans


def score(records, predictions):
    if len(records) != len(predictions):
        raise ValueError("Prediction count differs from record count")
    counts = {label: Counter() for label in LABELS}
    for record, predicted in zip(records, predictions):
        gold = {(s["start"], s["end"], s["label"]) for s in record["spans"]}
        pred = {(s["start"], s["end"], s["label"]) for s in predicted}
        for label in LABELS:
            g = {s for s in gold if s[2] == label}
            p = {s for s in pred if s[2] == label}
            counts[label].update(tp=len(g & p), fp=len(p - g), fn=len(g - p))

    def metrics(c):
        p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0
        r = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0
        return {"precision": round(p, 4), "recall": round(r, 4),
                "f1": round(2*p*r/(p+r), 4) if p+r else 0,
                "support": c["tp"] + c["fn"], "tp": c["tp"], "fp": c["fp"], "fn": c["fn"]}
    total = sum(counts.values(), Counter())
    return {"micro": metrics(total), "per_label": {k: metrics(v) for k, v in counts.items()}}


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [validate(json.loads(line)) for line in f if line.strip()]


def write_jsonl(path, records):
    with Path(path).open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(validate(record), ensure_ascii=False) + "\n")


def fields(text, spans):
    result = {}
    for span in spans:
        result.setdefault(span["label"].lower(), []).append(text[span["start"]:span["end"]])
    return result
