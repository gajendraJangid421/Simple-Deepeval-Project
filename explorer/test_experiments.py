from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric

QUESTION = "What if these shoes don't fit?"
POLICY_V1 = ["Shoes can be returned within 30 days of purchase for a full refund."]
POLICY_V2 = POLICY_V1 + ["Shoes must be unworn and in their original box."]


def run(label, answer, context):
    """Score one answer on both metrics and print scores + reasons."""
    case = LLMTestCase(
        input=QUESTION,
        actual_output=answer,
        retrieval_context=context,
    )
    rel = AnswerRelevancyMetric(threshold=0.7)
    faith = FaithfulnessMetric(threshold=0.7)
    rel.measure(case)
    faith.measure(case)
    print(f"\n=== {label} ===")
    print(f"ANSWER: {answer}")
    print(f"RELEVANCY    {rel.score} | {rel.reason}")
    print(f"FAITHFULNESS {faith.score} | {faith.reason}")
    return rel.score, faith.score


# ---------- Experiment 3: vague answer ----------
def test_exp3_vague_answer():
    run("EXP 3: vague answer", "Returns are possible.", POLICY_V1)


# ---------- Experiment 4: ignoring a second policy line ----------
def test_exp4a_answer_omits_condition():
    # Says nothing wrong, but leaves out the "must be unworn" rule
    run(
        "EXP 4a: omits the unworn condition",
        "You can return them within 30 days for a full refund.",
        POLICY_V2,
    )


def test_exp4b_answer_contradicts_condition():
    # Actively contradicts the second policy line
    run(
        "EXP 4b: contradicts the unworn condition",
        "You can return them within 30 days for a full refund, even if you've worn them for weeks.",
        POLICY_V2,
    )


# ---------- Experiment 5: judge inconsistency ----------
def test_exp5_repeat_same_case():
    # An answer with a small unsupported extra claim, to make scores less clear-cut
    answer = "You can return them within 30 days for a full refund, and refunds usually arrive within 3 days."
    rels, faiths = [], []
    for i in range(3):
        r, f = run(f"EXP 5: run {i + 1} of 3", answer, POLICY_V1)
        rels.append(r)
        faiths.append(f)
    print("\n--- EXP 5 SUMMARY ---")
    print("Relevancy scores   :", rels, "| spread:", round(max(rels) - min(rels), 2))
    print("Faithfulness scores:", faiths, "| spread:", round(max(faiths) - min(faiths), 2))