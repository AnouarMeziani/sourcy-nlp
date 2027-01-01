"""Export a CRF trained exclusively on the public synthetic examples."""
import json
from pathlib import Path
from sourcy_nlp.core import read_jsonl
from sourcy_nlp.models import CRF

root = Path(__file__).resolve().parents[1]
model = CRF().fit(read_jsonl(root / "data/synthetic.jsonl")).model
state = {}
for (attribute, label), weight in model.state_features_.items():
    state.setdefault(attribute, {})[label] = weight
out = {"labels": model.classes_, "state": state,
       "transitions": {f"{a}|{b}": w for (a,b),w in model.transition_features_.items()},
       "training": "public synthetic examples only"}
(root / "docs/model.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
records = read_jsonl(root / "data/synthetic.jsonl")
from sourcy_nlp.models import CRF as BrowserCRF
predictor = BrowserCRF()
predictor.model = model
expected = predictor.predict([r["text"] for r in records])
(root / "tests/browser_expected.json").write_text(json.dumps(expected, ensure_ascii=False), encoding="utf-8")
