"""Create private, redacted title templates from a SOURCY CSV export."""
import csv
import numpy as np
from .core import redact, write_jsonl


def prepare(source, destination, limit=120, seed=42):
    with open(source, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("type", "").strip() == "request"]
    order = np.random.RandomState(seed).permutation(len(rows))
    records = [{"id": f"local-{i:03d}", "text": redact(rows[int(j)].get("title", "")), "spans": []}
               for i,j in enumerate(order[:limit])]
    write_jsonl(destination, records)
    return len(records)
