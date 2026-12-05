"""
Automated tests for the Mood Machine. Run with:  pytest

Most tests build the router with use_llm=False so they never call the API.
The LLM vote is tested with a fake LLM, so pytest needs no key or internet.
"""

import pytest

from mood_analyzer import MoodAnalyzer
from mood_router import MoodRouter, REVIEW_LABEL, REJECTED_LABEL


@pytest.fixture(scope="module")
def router():
    return MoodRouter(log=False, use_llm=False)


# --- rule-based model ------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("I am not happy about this", "negative"),        # negation flips a positive word
    ("Not bad at all, honestly", "positive"),          # negation flips a negative word
    ("it isnt good", "negative"),                      # negation without an apostrophe
    ("Feeling tired but kind of hopeful", "mixed"),    # contrast word + both sides
    ("nothing to do 😢", "negative"),                  # emojis are never negated
])
def test_rule_based_labels(text, expected):
    assert MoodAnalyzer().predict_label(text) == expected


# --- guardrails ----------------------------------------------------------

@pytest.mark.parametrize("bad_input", ["", "   ", "?!?! ...", "a" * 300, None, 42])
def test_guardrails_reject_bad_input(router, bad_input):
    result = router.analyze(bad_input)
    assert result.label == REJECTED_LABEL
    assert result.confidence == 0.0
    assert result.reasons[0].startswith("guardrail:")


def test_post_at_length_limit_is_accepted(router):
    assert router.analyze("good " * 56).label != REJECTED_LABEL   # 280 characters


# --- confidence and routing ---------------------------------------------

def test_strong_agreed_post_is_answered_with_high_confidence(router):
    result = router.analyze("ugh mondays 💀")
    assert result.label == "negative"
    assert result.confidence >= 0.9


def test_post_with_no_recognized_words_is_low_confidence(router):
    _, conf, reason = router.rule_confidence("My phone screen shattered this morning")
    assert conf == 0.40
    assert "no sentiment" in reason


def test_disagreement_sends_post_to_review(router):
    result = router.analyze("My phone screen shattered this morning")
    assert result.rule_label != result.ml_label
    assert result.label == REVIEW_LABEL
    assert result.suggested_label == result.rule_label   # reviewer still sees a suggestion


def test_threshold_zero_never_defers():
    always_answer = MoodRouter(threshold=0.0, log=False, use_llm=False)
    assert always_answer.analyze("My phone screen shattered this morning").label != REVIEW_LABEL


def test_confidence_is_always_between_0_and_1(router):
    for text in ["I love it", "k.", "😢😢", "great but terrible", "The meeting moved to 3pm"]:
        assert 0.0 <= router.analyze(text).confidence <= 1.0


def test_same_input_gives_same_decision(router):
    first = router.analyze("lol that was hilarious 😂")
    second = router.analyze("lol that was hilarious 😂")
    assert (first.label, first.confidence) == (second.label, second.confidence)


# --- logging -------------------------------------------------------------

def test_decisions_are_logged(tmp_path, monkeypatch):
    import logging
    import mood_router

    logger = logging.getLogger("mood_machine_test")
    handler = logging.FileHandler(tmp_path / "test.log", encoding="utf-8")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    monkeypatch.setattr(mood_router, "get_logger", lambda: logger)

    MoodRouter(use_llm=False).analyze("So excited for the weekend")
    MoodRouter(use_llm=False).analyze("")
    handler.flush()
    text = (tmp_path / "test.log").read_text(encoding="utf-8")
    assert '"label": "positive"' in text
    assert '"label": "rejected"' in text


# --- three-model vote (fake LLM, no API calls) ----------------------------

class FakeLLM:
    """Stands in for LLMClassifier: returns a fixed label, or None for 'no answer'."""

    def __init__(self, label, failure="api_error"):
        self.label = label
        self.last_failure = None if label else failure

    def classify(self, text):
        return (self.label, "fake reason") if self.label else None


def test_all_three_agree_gives_high_confidence():
    # rules: negative, ML: negative (it's a training post)
    result = MoodRouter(log=False, llm=FakeLLM("negative")).analyze("ugh mondays 💀")
    assert result.label == "negative"
    assert result.confidence == 0.90


def test_llm_plus_one_model_answers():
    # rules: neutral (no known words), ML: negative, LLM: negative
    result = MoodRouter(log=False, llm=FakeLLM("negative")).analyze("I failed my driving test again")
    assert result.rule_label != result.llm_label == result.ml_label
    assert result.label == "negative"
    assert result.confidence == 0.70


def test_weaker_models_cannot_outvote_the_llm():
    # rules and ML both say positive; the LLM alone says negative -> review, not "positive"
    result = MoodRouter(log=False, llm=FakeLLM("negative")).analyze("Wow, great job breaking the printer again")
    assert result.rule_label == result.ml_label == "positive"
    assert result.label == REVIEW_LABEL
    assert result.confidence == 0.40
    assert result.suggested_label == "negative"   # reviewer sees the LLM's label


def test_llm_with_no_answer_falls_back_to_two_models():
    fallback = MoodRouter(log=False, llm=FakeLLM(None)).analyze("I failed my driving test again")
    two_model = MoodRouter(log=False, use_llm=False).analyze("I failed my driving test again")
    assert fallback.llm_label is None
    assert (fallback.label, fallback.confidence) == (two_model.label, two_model.confidence)
    assert any("no answer" in r for r in fallback.reasons)


def test_rejected_input_never_reaches_the_llm():
    class CountingLLM(FakeLLM):
        calls = 0

        def classify(self, text):
            CountingLLM.calls += 1
            return super().classify(text)

    MoodRouter(log=False, llm=CountingLLM("positive")).analyze("")
    assert CountingLLM.calls == 0
