import json
from pathlib import Path

THRESHOLD = 0.7
WRONG = {"n06", "w01", "a01", "a03", "e03"}   # my/your verdict: wrong or bad refusal
ARGUABLE = {"a04"}                            # excluded from the disagreement flags

scores = json.loads((Path(__file__).parent / "scores.json").read_text(encoding="utf-8"))

for s in scores:
    human = "wrong" if s["id"] in WRONG else "arguable" if s["id"] in ARGUABLE else "correct"
    rel, faith = s["relevancy"]["score"], s["faithfulness"]["score"]
    flag = ""
    if human == "correct" and (rel < THRESHOLD or faith < THRESHOLD):
        flag = "<-- metric fails a CORRECT answer"
    if human == "wrong" and rel >= THRESHOLD and faith >= THRESHOLD:
        flag = "<-- metric MISSES a bad answer"
    print(f"{s['id']:4} {s['category']:18} human={human:9} rel={rel:.2f} faith={faith:.2f} {flag}")
    if flag:
        print("       rel reason  :", s["relevancy"]["reason"][:160])
        print("       faith reason:", s["faithfulness"]["reason"][:160])

n = len(scores)
print()
print("Cases scored:", n)
print("Relevancy pass rate   :", sum(s["relevancy"]["score"] >= THRESHOLD for s in scores), "/", n)
print("Faithfulness pass rate:", sum(s["faithfulness"]["score"] >= THRESHOLD for s in scores), "/", n)
print("Human 'correct' count :", sum(1 for s in scores if s["id"] not in WRONG | ARGUABLE), "/", n)