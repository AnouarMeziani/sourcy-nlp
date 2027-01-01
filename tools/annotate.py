"""Local annotation editor. Run with streamlit and set SOURCY_ANNOTATION_FILE."""
import json
import os
from pathlib import Path
import streamlit as st
from sourcy_nlp.core import LABELS, read_jsonl, validate, write_jsonl

st.set_page_config(page_title="SOURCY annotation", layout="centered")
st.title("Request annotation")
path = Path(os.environ.get("SOURCY_ANNOTATION_FILE", "private/annotated.jsonl"))
if not path.exists():
    st.error("Set SOURCY_ANNOTATION_FILE to an existing local JSONL file.")
    st.stop()
records = read_jsonl(path)
if not records:
    st.error("The annotation file is empty.")
    st.stop()
review_path = path.with_suffix(path.suffix + ".reviewed.json")
reviewed = set(json.loads(review_path.read_text())) if review_path.exists() else set()
st.caption(f"{len(reviewed)} / {len(records)} reviewed · changes saved locally")
i = st.number_input("Record number", min_value=1, max_value=len(records), value=1) - 1
record = records[i]
text = record["text"]
st.code(text, language=None)
st.caption("Enter exact text spans separated by |. Leave absent fields empty. "
           "For repeated text, the first occurrence is used.")
values = {}
for label in LABELS:
    existing = [text[s["start"]:s["end"]] for s in record["spans"] if s["label"] == label]
    values[label] = st.text_input(label, " | ".join(existing), key=f"{i}-{label}")
advanced = st.checkbox("Edit exact offsets instead")
offset_json = st.text_area("Span JSON", json.dumps(record["spans"], ensure_ascii=False, indent=2),
                           key=f"offsets-{i}") if advanced else None
if st.button("Save annotation"):
    spans = []
    try:
        for label, value in ({} if advanced else values).items():
            for phrase in (p.strip() for p in value.split("|")):
                if not phrase:
                    continue
                start = text.find(phrase)
                if start < 0:
                    raise ValueError(f"{label}: phrase not found in text")
                spans.append({"start": start, "end": start+len(phrase), "label": label})
        if advanced:
            spans = json.loads(offset_json)
        updated = dict(record, spans=sorted(spans, key=lambda x:x["start"]))
        validate(updated)
        records[i] = updated
        write_jsonl(path, records)
        reviewed.add(record["id"])
        review_path.write_text(json.dumps(sorted(reviewed)), encoding="utf-8")
        st.success("Saved.")
    except (ValueError, KeyError, TypeError) as exc:
        st.error(str(exc))
with st.expander("Current character offsets"):
    st.json(record["spans"])
