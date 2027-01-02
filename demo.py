"""Local Streamlit demo. Defaults to hand-written synthetic training examples."""
import os
from pathlib import Path
import streamlit as st
from sourcy_nlp.core import fields, read_jsonl, redact
from sourcy_nlp.models import CRF, Rules

st.set_page_config(page_title="SOURCY NLP", page_icon="🚘", layout="centered")
st.title("SOURCY NLP")
st.caption("Multilingual automotive request extraction · local research demo")
source = os.environ.get("SOURCY_TRAINING_JSONL", str(Path(__file__).parent / "data/synthetic.jsonl"))
synthetic = "SOURCY_TRAINING_JSONL" not in os.environ
st.info("Models are trained on synthetic examples for this demo." if synthetic else
        "Using your local annotated training file. Predictions require human review.")

@st.cache_resource
def train(path, model_name):
    return (CRF if model_name == "CRF" else Rules)().fit(read_jsonl(path))

model_name = st.radio("Extraction method", ["CRF", "Rules"], horizontal=True)
example = "Khasni parchoc Toyota Fortuner 2018"
text = st.text_area("Besoin", example, max_chars=500, height=100)
if st.button("Extract fields", type="primary"):
    text = redact(text)
    if not text:
        st.warning("Enter a request first.")
    else:
        model = train(source, model_name)
        spans = (model.predict_with_confidence([text]) if model_name == "CRF" else model.predict([text]))[0]
        st.subheader("Extracted fields")
        st.json(fields(text, spans))
        st.subheader("Evidence in the request")
        st.dataframe([{"field": s["label"], "text": text[s["start"]:s["end"]],
                       "start": s["start"], "end": s["end"],
                       **({"model score": s["confidence"]} if "confidence" in s else {})} for s in spans],
                     use_container_width=True, hide_index=True)
        if model_name == "CRF":
            st.caption("Model scores combine token probabilities. They have not been calibrated against accuracy.")
        st.caption("Fields are copied from the text. Missing fields are omitted. "
                   "Predictions may be wrong, especially on unfamiliar spellings.")
