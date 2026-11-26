import json
from collections import Counter
from pathlib import Path

cases = json.loads((Path(__file__).parent / "docs" / "dataset.json").read_text(encoding="utf-8"))

print("Total cases:", len(cases))
print(Counter(c["category"] for c in cases))

ids = [c["id"] for c in cases]
assert len(ids) == len(set(ids)), "Duplicate ids!"
for c in cases:
    assert c["question"].strip() and c["expected_answer"].strip(), f"Empty field in {c['id']}"
print("Dataset looks valid.")