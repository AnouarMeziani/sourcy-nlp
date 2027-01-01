"""Deterministic, group-aware splits and baseline experiments."""
import hashlib
import json
from difflib import SequenceMatcher
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from .core import score
from .models import CRF, Rules, norm


def groups(records, threshold=0.88):
    """Connected components of similar normalized titles, without using labels."""
    texts = [" ".join(norm(r["text"]).split()) for r in records]
    parent = list(range(len(texts)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, a in enumerate(texts):
        for j in range(i):
            b = texts[j]
            if SequenceMatcher(None, a, b, autojunk=False).ratio() >= threshold:
                parent[root(i)] = root(j)
    return [root(i) for i in range(len(texts))]


def split(records, seed=42):
    group = groups(records)
    if len(set(group)) < 5:
        raise ValueError("At least five distinct title groups are needed")
    idx = list(range(len(records)))
    first = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train, rest = next(first.split(idx, groups=group))
    second = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 1)
    val, test = next(second.split(rest, groups=[group[i] for i in rest]))
    return {"train": [records[i] for i in train],
            "validation": [records[rest[i]] for i in val],
            "test": [records[rest[i]] for i in test]}


def run(records, seed=42, learning_curve=False):
    parts = split(records, seed)
    train, test = parts["train"], parts["test"]
    texts = [r["text"] for r in test]
    result = {"seed": seed, "split_sizes": {k: len(v) for k,v in parts.items()},
              "method": "strict character-span micro F1; grouped by title similarity >= 0.88",
              "models": {}}
    for cls in (Rules, CRF):
        model = cls().fit(train)
        result["models"][cls.__name__] = score(test, model.predict(texts))
    if learning_curve:
        import random
        # Sampling entire groups prevents related titles crossing a training subset boundary.
        gs = groups(train)
        unique = sorted(set(gs))
        random.Random(seed).shuffle(unique)
        curve = {}
        for fraction in (0.25, 0.5, 1.0):
            chosen = set(unique[:max(1, round(len(unique)*fraction))])
            subset = [r for r,g in zip(train,gs) if g in chosen]
            model = CRF().fit(subset)
            curve[str(fraction)] = {"training_records": len(subset),
                                    "test": score(test, model.predict(texts))["micro"]}
        result["crf_learning_curve"] = curve
    return result


def digest(record):
    return hashlib.sha256(record["text"].encode("utf-8")).hexdigest()[:12]
