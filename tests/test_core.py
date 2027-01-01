import pytest
from sourcy_nlp.core import bio, decode, redact, score, tokenize, validate


def test_unicode_bio_roundtrip():
    r = {"id": "a", "text": "خصني phare Toyota 2018",
         "spans": [{"start": 5, "end": 10, "label": "PART"},
                   {"start": 11, "end": 17, "label": "MAKE"},
                   {"start": 18, "end": 22, "label": "YEAR"}]}
    tokens, tags = bio(r)
    assert decode(tokens, tags) == r["spans"]
    assert score([r], [decode(tokens, tags)])["micro"]["f1"] == 1


def test_invalid_overlap():
    with pytest.raises(ValueError):
        validate({"text": "Ford Focus", "spans": [
            {"start": 0, "end": 4, "label": "MAKE"},
            {"start": 0, "end": 10, "label": "MODEL"}]})


def test_partial_token_rejected():
    with pytest.raises(ValueError):
        validate({"text": "Toyota", "spans": [{"start": 0, "end": 3, "label": "MAKE"}]})


def test_invalid_i_recovered():
    tokens = tokenize("Ford Focus")
    assert decode(tokens, ["I-MAKE", "I-MODEL"]) == [
        {"start": 0, "end": 4, "label": "MAKE"},
        {"start": 5, "end": 10, "label": "MODEL"}]


def test_redaction():
    result = redact("appel 0770123456 https://example.org/a test@example.org")
    assert result == "appel [PHONE] [URL] [EMAIL]"


def test_empty_prediction_penalty():
    r = {"text": "Ford", "spans": [{"start": 0, "end": 4, "label": "MAKE"}]}
    assert score([r], [[]])["micro"]["fn"] == 1


def test_mismatched_predictions():
    with pytest.raises(ValueError):
        score([{"text": "", "spans": []}], [])
