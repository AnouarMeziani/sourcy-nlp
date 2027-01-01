"""Diagnostic exact-span errors for local inspection."""
from .experiment import split
from .models import CRF, Rules


def classify(gold, predicted):
    remaining = [dict(p) for p in predicted]
    missing = []
    errors = []
    for g in gold:
        if g in remaining:
            remaining.remove(g)
        else:
            missing.append(g)
    for g in missing:
        overlaps = [(i,p) for i,p in enumerate(remaining)
                    if max(g["start"], p["start"]) < min(g["end"], p["end"])]
        if not overlaps:
            errors.append({"kind": "missed", "gold": g})
            continue
        i,p = max(overlaps, key=lambda x: min(g["end"], x[1]["end"]) - max(g["start"], x[1]["start"]))
        remaining.pop(i)
        same_bounds = (g["start"], g["end"]) == (p["start"], p["end"])
        same_label = g["label"] == p["label"]
        kind = "label" if same_bounds else "boundary" if same_label else "boundary_and_label"
        errors.append({"kind": kind, "gold": g, "prediction": p})
    errors.extend({"kind": "spurious", "prediction": p} for p in remaining)
    return errors


def inspect(records, seed=42, model="crf"):
    parts = split(records, seed)
    estimator = (CRF if model == "crf" else Rules)().fit(parts["train"])
    test = parts["test"]
    predictions = estimator.predict([r["text"] for r in test])
    return [{"id": r["id"], "text": r["text"], "errors": classify(r["spans"], p)}
            for r,p in zip(test, predictions)]
