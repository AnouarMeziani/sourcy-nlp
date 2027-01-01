import json
import shutil
import subprocess
from pathlib import Path
import pytest
from sourcy_nlp.core import read_jsonl

ROOT = Path(__file__).parents[1]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is optional")
def test_browser_matches_python_reference():
    records = read_jsonl(ROOT / "data/synthetic.jsonl")
    model = json.loads((ROOT / "docs/model.json").read_text())
    payload = {"model": model, "texts": [r["text"] for r in records]}
    result = subprocess.check_output(["node", str(ROOT / "tools/check_browser.mjs")],
                                     input=json.dumps(payload).encode())
    expected = json.loads((ROOT / "tests/browser_expected.json").read_text())
    assert json.loads(result) == expected
