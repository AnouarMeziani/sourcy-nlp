"""Blind review packs and agreement summaries for local annotation."""
import random
from collections import Counter
from sklearn.metrics import cohen_kappa_score
from .core import bio, score


def review_pack(records, count=40, seed=17):
    if not 1 <= count <= len(records):
        raise ValueError("Review count must be between 1 and the number of records")
    indices = sorted(random.Random(seed).sample(range(len(records)), count))
    return [{"id": records[i]["id"], "text": records[i]["text"], "spans": []} for i in indices]


def agreement(reference, review, reviewed_ids=None):
    original = {r["id"]: r for r in reference}
    if len(original) != len(reference) or len({r["id"] for r in review}) != len(review):
        raise ValueError("Record IDs must be unique")
    gold, predicted = [], []
    y1, y2 = [], []
    for row in review:
        if reviewed_ids is not None and row["id"] not in reviewed_ids:
            continue
        if row["id"] not in original or original[row["id"]]["text"] != row["text"]:
            raise ValueError("Review IDs or text differ from the reference")
        ref = original[row["id"]]
        gold.append(ref)
        predicted.append(row["spans"])
        y1.extend(bio(ref)[1])
        y2.extend(bio(row)[1])
    if not gold or not y1:
        raise ValueError("No reviewed tokens to compare")
    return {"records": len(gold), "tokens": len(y1),
            "exact_span": score(gold, predicted),
            "bio_token_cohen_kappa": round(float(cohen_kappa_score(y1, y2)), 4)
                if len(set(y1 + y2)) > 1 else None,
            "note": "Agreement is not accuracy. AI-assisted reference versus reviewer unless both were independently human-labelled."}


def merge_review(reference, review, reviewed_ids):
    """Replace only explicitly completed annotations. Other rows remain provisional."""
    # Also validates identity and duplicate IDs.
    agreement(reference, review, reviewed_ids)
    candidates = {r["id"]: r for r in review}
    if not reviewed_ids or not reviewed_ids.issubset(candidates):
        raise ValueError("Reviewed IDs must be nonempty and present in the review file")
    return [dict(r, spans=candidates[r["id"]]["spans"]) if r["id"] in reviewed_ids else r
            for r in reference]
