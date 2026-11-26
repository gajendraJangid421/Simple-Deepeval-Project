import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase, RetrievedContextData
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric

policy: list[str | RetrievedContextData] = ["Shoes can be returned within 30 days of purchase for a full refund."]

def make_case(answer):
    return LLMTestCase(
        input="What if these shoes don't fit?",
        actual_output=answer,
        retrieval_context=policy,
    )

def score(case):
    rel = AnswerRelevancyMetric(threshold=0.7)
    faith = FaithfulnessMetric(threshold=0.7)
    rel.measure(case)
    faith.measure(case)
    print(f"\nRELEVANCY    {rel.score} | {rel.reason}")
    print(f"FAITHFULNESS {faith.score} | {faith.reason}")
    return rel.score, faith.score

def test_good_answer_passes_both():
    rel, faith = score(make_case("You can return them within 30 days for a full refund."))
    assert rel is not None and faith is not None
    assert rel >= 0.7 and faith >= 0.7

def test_off_topic_answer_fails_relevancy():
    rel, faith = score(make_case("Our store opens at 9 AM and closes at 9 PM."))
    assert rel is not None and faith is not None
    assert rel < 0.7

def test_made_up_answer_fails_faithfulness_only():
    rel, faith = score(make_case("No problem! You have 60 days to return them for a full refund."))
    assert rel is not None and faith is not None
    assert rel >= 0.7    # on topic, so relevancy should be fine
    assert faith < 0.7   # but the 60-day claim contradicts the policy