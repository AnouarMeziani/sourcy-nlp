import pytest
from sourcy_nlp.review import review_pack, agreement
from sourcy_nlp.core import read_jsonl
from sourcy_nlp.repeated import repeated_evaluation
from pathlib import Path

DATA = Path(__file__).parents[1] / "data/synthetic.jsonl"


def test_blind_pack_and_agreement():
    rows = read_jsonl(DATA)
    pack = review_pack(rows, 5)
    assert len(pack) == 5
    assert all(not r["spans"] for r in pack)
    assert pack == review_pack(rows, 5)
    ids = {r["id"] for r in pack}
    same = [r for r in rows if r["id"] in ids]
    assert agreement(rows, same)["exact_span"]["micro"]["f1"] == 1
    assert agreement(rows, same)["bio_token_cohen_kappa"] == 1


def test_reject_modified_review_text():
    rows = read_jsonl(DATA)
    pack = review_pack(rows, 1)
    pack[0]["text"] += " changed"
    with pytest.raises(ValueError):
        agreement(rows, pack)


def test_repeat_rejects_duplicate_seeds():
    with pytest.raises(ValueError):
        repeated_evaluation(read_jsonl(DATA), [42, 42])


def test_merge_only_completed_records():
    from sourcy_nlp.review import merge_review
    rows = read_jsonl(DATA)
    pack = review_pack(rows, 5)
    completed = {pack[0]["id"]}
    result = merge_review(rows, pack, completed)
    for before, after in zip(rows, result):
        assert after["spans"] == ([] if before["id"] in completed else before["spans"])
