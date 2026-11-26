from deepeval.test_case import LLMTestCase, RetrievedContextData
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric

policy: list[str | RetrievedContextData] = [
    "Shoes can be returned within 30 days of purchase for a full refund."
]

# The made-up answer from our check question
bad_case = LLMTestCase(
    input="What if these shoes don't fit?",
    actual_output="No problem! You have 60 days to return them for a full refund.",
    retrieval_context=policy,   # the source of truth the judge compares against
)

relevancy = AnswerRelevancyMetric(threshold=0.7)
faithfulness = FaithfulnessMetric(threshold=0.7)

relevancy.measure(bad_case)
print("RELEVANCY : ", relevancy.score, " | ", relevancy.reason)

faithfulness.measure(bad_case)
print("FAITHFULNESS: ", faithfulness.score, " | ", faithfulness.reason)