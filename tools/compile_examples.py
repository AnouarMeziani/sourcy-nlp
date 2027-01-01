"""Compile hand-written synthetic examples into character spans."""
import json
import re
from pathlib import Path
from sourcy_nlp.core import validate, write_jsonl

root = Path(__file__).resolve().parents[1]
pattern = re.compile(r"\[\[([A-Z]+)\|(.+?)\]\]")
records = []
for i, line in enumerate((root / "data/synthetic.txt").read_text(encoding="utf-8").splitlines()):
    text, spans, pos = "", [], 0
    for m in pattern.finditer(line):
        text += line[pos:m.start()]
        start = len(text)
        text += m.group(2)
        spans.append({"start": start, "end": len(text), "label": m.group(1)})
        pos = m.end()
    text += line[pos:]
    records.append(validate({"id": f"synthetic-{i:03d}", "text": text, "spans": spans}))
write_jsonl(root / "data/synthetic.jsonl", records)
