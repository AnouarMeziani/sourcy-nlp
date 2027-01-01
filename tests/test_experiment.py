from pathlib import Path
from sourcy_nlp.core import bio, decode, read_jsonl, validate
from sourcy_nlp.experiment import groups, split
from sourcy_nlp.models import Rules, CRF

DATA = Path(__file__).parents[1] / "data/synthetic.jsonl"


def test_examples_roundtrip():
    for record in read_jsonl(DATA):
        tokens, tags = bio(record)
        assert decode(tokens, tags) == record["spans"]


def test_split_keeps_duplicates_together():
    records = read_jsonl(DATA)
    records += [dict(records[0], id="duplicate")]
    parts = split(records)
    memberships = {r["id"]: p for p, rows in parts.items() for r in rows}
    assert memberships[records[0]["id"]] == memberships["duplicate"]
    assert sum(map(len, parts.values())) == len(records)


def test_models_predict_valid_spans():
    records = read_jsonl(DATA)
    for cls in (Rules, CRF):
        model = cls().fit(records[:25])
        for r, spans in zip(records[25:28], model.predict([r["text"] for r in records[25:28]])):
            validate(dict(r, spans=spans))


def test_group_similarity():
    rows = [{"text": "Ford Focus"}, {"text": "Ford Focus"}, {"text": "Renault Clio"}]
    g = groups(rows)
    assert g[0] == g[1] != g[2]


def test_error_categories():
    from sourcy_nlp.analysis import classify
    gold = [{"start": 0, "end": 4, "label": "MAKE"}]
    pred = [{"start": 0, "end": 4, "label": "MODEL"}]
    assert classify(gold, pred)[0]["kind"] == "label"
    assert classify(gold, [])[0]["kind"] == "missed"
