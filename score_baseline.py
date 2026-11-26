import json
import time
from pathlib import Path

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase

HERE = Path(__file__).parent
results = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
out_path = HERE / "scores.json"

# Resume support: skip cases that were already scored in an earlier run
scores = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else []
done = {s["id"] for s in scores}


def run_metric(metric, case):
    try:
        metric.measure(case)
        return {"score": metric.score, "reason": metric.reason}
    except Exception as e:
        return {"score": None, "reason": f"ERROR: {e}"}


for r in results:
    if r["id"] in done:
        continue
    if r["actual_output"].startswith("ERROR:"):
        print(r["id"], "skipped (the bot itself failed on this case)")
        continue

    case = LLMTestCase(
        input=r["question"],
        actual_output=r["actual_output"],
        retrieval_context=r["retrieval_context"],
    )
    rel = run_metric(AnswerRelevancyMetric(threshold=0.7, async_mode=False), case)
    faith = run_metric(FaithfulnessMetric(threshold=0.7, async_mode=False), case)

    if rel["score"] is None or faith["score"] is None:
        print(r["id"], "FAILED, rerun the script later to retry:", rel["reason"][:80], faith["reason"][:80])
        continue

    scores.append({"id": r["id"], "category": r["category"], "relevancy": rel, "faithfulness": faith})
    out_path.write_text(json.dumps(scores, indent=2, ensure_ascii=False), encoding="utf-8")
    print(r["id"], "relevancy =", rel["score"], "| faithfulness =", faith["score"])
    time.sleep(2)