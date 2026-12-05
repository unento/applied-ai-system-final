"""
Tests for llm_classifier.py. A fake API client stands in for Claude,
so these run without a key or internet.
"""

from llm_classifier import LLMClassifier


class _Block:
    def __init__(self, text):
        self.type = "text"
        self.text = text


class _Response:
    def __init__(self, text, stop_reason="end_turn"):
        self.content = [_Block(text)] if text else []
        self.stop_reason = stop_reason


class FakeClient:
    def __init__(self, reply):
        self.reply = reply
        self.calls = 0
        self.messages = self

    def create(self, **kwargs):
        self.calls += 1
        return _Response(self.reply)


def make(tmp_path, reply, **kwargs):
    client = FakeClient(reply)
    clf = LLMClassifier(client=client, cache_file=tmp_path / "cache.json", **kwargs)
    return clf, client


def test_valid_reply_is_parsed(tmp_path):
    clf, _ = make(tmp_path, 'Sure: {"label": "Negative", "reason": "bad day"}')
    assert clf.classify("Today was a terrible day") == ("negative", "bad day")


def test_answers_are_cached(tmp_path):
    clf, client = make(tmp_path, '{"label": "positive", "reason": "x"}')
    clf.classify("I love it")
    clf.classify("I love it")
    assert client.calls == 1


def test_invalid_or_empty_reply_gives_no_answer(tmp_path):
    for reply in ['{"label": "happy"}', "no json here", ""]:
        clf, _ = make(tmp_path, reply)
        assert clf.classify("some post") is None
        assert clf.last_failure == "invalid_reply"


def test_post_is_never_its_own_example(tmp_path):
    clf, _ = make(tmp_path, "")
    prompt = clf.build_prompt("Today was a terrible day")
    assert "Today was a terrible day" not in prompt
    assert "I love this class so much" in prompt


def test_zero_shot_prompt_has_no_examples(tmp_path):
    clf, _ = make(tmp_path, "", few_shot=False)
    assert "Examples:" not in clf.build_prompt("anything")


def test_missing_key_gives_no_answer(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    clf = LLMClassifier(cache_file=tmp_path / "empty.json")
    assert clf.classify("hello there") is None
    assert clf.last_failure == "unavailable"
