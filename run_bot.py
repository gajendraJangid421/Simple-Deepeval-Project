import json
import time
from pathlib import Path

from bot import ask

HERE = Path(__file__).parent
cases = json.loads((HERE / "docs" / "dataset.json").read_text(encoding="utf-8"))
out_path = HERE / "results.json"

results = []
for c in cases:
    try:
        answer, ctx = ask(c["question"])
    except Exception as e:
        answer, ctx = f"ERROR: {e}", []
    results.append({**c, "actual_output": answer, "retrieval_context": ctx})
    print(c["id"], "->", answer[:70].replace("\n", " "))

    # Save after every case so a crash doesn't lose finished work
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    time.sleep(4)  # stay under the free-tier rate limit