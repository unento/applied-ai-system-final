"""
LLM classifier for the Mood Machine (third opinion in the router).

Sends a post to Claude and gets back a mood label plus a one-line reason.

Two prompt styles, so the effect of the examples can be measured:
  - few_shot=True:  the prompt includes the labeled posts from dataset.py
                    as examples (the "specialized" version)
  - few_shot=False: same instructions, no examples (the baseline)

Reliability details:
  - the post being classified is never shown as one of its own examples
  - every response is cached in logs/llm_cache.json, so the same post always
    gets the same answer, reruns are free, and anyone can reproduce the
    evaluation without an API key
  - if there is no API key, or the call fails, classify() returns None
    and logs why, instead of crashing; the router then uses its other two models

Setup: put ANTHROPIC_API_KEY=... in a .env file in the project root.
Optional: MOOD_LLM_MODEL=... in .env to use a different Claude model.

Quick check of LLM accuracy on both post sets:
  python llm_classifier.py
"""

import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv

from dataset import SAMPLE_POSTS, TRUE_LABELS

load_dotenv()

LABELS = ("positive", "negative", "neutral", "mixed")
DEFAULT_MODEL = "claude-haiku-5-5"
CACHE_FILE = Path(__file__).parent / "logs" / "llm_cache.json"

logger = logging.getLogger("mood_machine.llm")

INSTRUCTIONS = """You label the mood of short social-media posts.

Choose exactly one label:
- positive: the writer mainly feels good
- negative: the writer mainly feels bad
- neutral: no clear feeling either way
- mixed: the writer clearly feels both good and bad

Label the mood the writer most likely meant, not the surface words. Sarcasm counts as what it really means: "I absolutely love getting stuck in traffic" is negative.

Reply with only a JSON object, no other text:
{"label": "<one of: positive, negative, neutral, mixed>", "reason": "<one short sentence>"}"""


def _cache_key(model: str, prompt: str, text: str) -> str:
    raw = json.dumps([model, prompt, text], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class LLMClassifier:
    def __init__(
        self,
        example_texts: Optional[List[str]] = None,
        example_labels: Optional[List[str]] = None,
        few_shot: bool = True,
        model: Optional[str] = None,
        cache_file: Path = CACHE_FILE,
        client=None,
    ) -> None:
        self.example_texts = example_texts if example_texts is not None else SAMPLE_POSTS
        self.example_labels = example_labels if example_labels is not None else TRUE_LABELS
        self.few_shot = few_shot
        self.model = model or os.getenv("MOOD_LLM_MODEL") or DEFAULT_MODEL
        self.cache_file = cache_file
        self._cache: Dict[str, dict] = self._load_cache()
        self._client = client          # tests pass a fake client here
        self._client_error: Optional[str] = None
        # Why the last classify() returned None:
        # "unavailable" (no key/client), "api_error" (call failed), "invalid_reply"
        self.last_failure: Optional[str] = None

    # -----------------------------------------------------------------
    # Prompt
    # -----------------------------------------------------------------

    def build_prompt(self, text: str) -> str:
        """Instructions, then (few-shot only) the labeled examples, minus the post itself."""
        if not self.few_shot:
            return INSTRUCTIONS
        lines = [INSTRUCTIONS, "", "Examples:"]
        for example, label in zip(self.example_texts, self.example_labels):
            if example.strip() == text.strip():
                continue  # never show the post as its own example
            lines.append(json.dumps({"post": example, "label": label}, ensure_ascii=False))
        return "\n".join(lines)

    # -----------------------------------------------------------------
    # Cache
    # -----------------------------------------------------------------

    def _load_cache(self) -> Dict[str, dict]:
        try:
            return json.loads(self.cache_file.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _save_cache(self) -> None:
        self.cache_file.parent.mkdir(exist_ok=True)
        self.cache_file.write_text(
            json.dumps(self._cache, ensure_ascii=False, indent=1, sort_keys=True),
            encoding="utf-8",
        )

    # -----------------------------------------------------------------
    # API
    # -----------------------------------------------------------------

    def _get_client(self):
        if self._client is not None or self._client_error:
            return self._client
        if not os.getenv("ANTHROPIC_API_KEY"):
            self._client_error = "no ANTHROPIC_API_KEY in environment or .env"
            return None
        try:
            import anthropic
            self._client = anthropic.Anthropic()
        except Exception as exc:
            self._client_error = f"could not create API client: {exc}"
        return self._client

    @staticmethod
    def _parse(reply: str) -> Optional[Tuple[str, str]]:
        """Pull {"label", "reason"} out of the reply; None if it isn't valid."""
        start, end = reply.find("{"), reply.rfind("}")
        if start == -1 or end == -1:
            return None
        try:
            data = json.loads(reply[start:end + 1])
        except json.JSONDecodeError:
            return None
        label = str(data.get("label", "")).strip().lower()
        if label not in LABELS:
            return None
        return label, str(data.get("reason", "")).strip()

    def classify(self, text: str) -> Optional[Tuple[str, str]]:
        """
        Return (label, reason), or None if the LLM is unavailable or gave a
        reply that isn't a valid label. Never raises.
        """
        prompt = self.build_prompt(text)
        key = _cache_key(self.model, prompt, text)
        if key in self._cache:
            hit = self._cache[key]
            return hit["label"], hit["reason"]

        self.last_failure = None
        client = self._get_client()
        if client is None:
            logger.warning("LLM unavailable: %s", self._client_error)
            self.last_failure = "unavailable"
            return None

        try:
            response = client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=prompt,
                messages=[{"role": "user", "content": f"Post: {text}"}],
            )
            reply = "".join(block.text for block in response.content if block.type == "text")
        except Exception as exc:
            logger.warning("LLM call failed: %s: %s", type(exc).__name__, exc)
            self.last_failure = "api_error"
            return None

        parsed = self._parse(reply)
        if parsed is None:
            block_types = [block.type for block in response.content]
            logger.warning(
                "LLM reply was not a valid label (stop_reason=%s, blocks=%s): %r",
                getattr(response, "stop_reason", None), block_types, reply[:200],
            )
            self.last_failure = "invalid_reply"
            return None

        self._cache[key] = {"label": parsed[0], "reason": parsed[1], "text": text}
        self._save_cache()
        return parsed

    @property
    def unavailable_reason(self) -> Optional[str]:
        return self._client_error


# ---------------------------------------------------------------------
# Quick accuracy check:  python llm_classifier.py
# ---------------------------------------------------------------------

def _accuracy(classifier: LLMClassifier, posts: List[str], labels: List[str]) -> Tuple[int, int, List[str]]:
    right, failed, misses = 0, 0, []
    for text, truth in zip(posts, labels):
        result = classifier.classify(text)
        if result is None and classifier.last_failure == "invalid_reply":
            misses.append(f'  NO ANSWER  "{text}" (see the warning above)')
        elif result is None:
            failed += 1
            misses.append(f'  ERROR  "{text}" (stopping: see the warning above)')
            break
        elif result[0] == truth:
            right += 1
        else:
            misses.append(f'  wrong  "{text}"  true={truth}  llm={result[0]}  ({result[1]})')
    return right, failed, misses


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    from holdout_set import HOLDOUT_POSTS, HOLDOUT_LABELS

    print(f"Model: {LLMClassifier().model}\n")
    for few_shot in (True, False):
        name = "Few-shot (24 examples)" if few_shot else "Zero-shot (no examples)"
        clf = LLMClassifier(few_shot=few_shot)
        for set_name, posts, labels in [
            ("development set (24, each post left out of its own examples)", SAMPLE_POSTS, TRUE_LABELS),
            ("held-out set (20 unseen posts)", HOLDOUT_POSTS, HOLDOUT_LABELS),
        ]:
            right, failed, misses = _accuracy(clf, posts, labels)
            no_answer = sum("NO ANSWER" in m for m in misses)
            print(f"{name}, {set_name}: {right}/{len(posts)} correct"
                  + (f", {no_answer} no answer" if no_answer else "")
                  + (f", stopped on an API error" if failed else ""))
            for line in misses:
                print(line)
            if failed:
                if clf.unavailable_reason:
                    print(f"  reason: {clf.unavailable_reason}")
                return
        print()


if __name__ == "__main__":
    main()
