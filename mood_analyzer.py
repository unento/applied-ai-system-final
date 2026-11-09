# mood_analyzer.py
"""
Rule based mood analyzer for short text snippets.

This class starts with very simple logic:
  - Preprocess the text
  - Look for positive and negative words
  - Compute a numeric score
  - Convert that score into a mood label
"""
import re
from typing import List, Dict, Tuple, Optional

from dataset import POSITIVE_WORDS, NEGATIVE_WORDS, SIGNAL_WEIGHTS, MIXED_SIGNALS

TOKEN_PATTERN = re.compile(
    r"[:;=]-?[)(dp/|\\]"                       # emoticons: :)  :(  ;)  :-d  :p  :/
    r"|[\U0001F300-\U0001FAFF\u2600-\u27BF]"   # one emoji per token
    r"|[a-z0-9]+(?:'[a-z]+)?"                  # words, keeping contractions (can't, i'm)
)

NEGATIONS = {
    "not", "no", "never", "nothing",
    "isn't", "wasn't", "aren't", "weren't", "ain't",
    "don't", "doesn't", "didn't", "can't", "won't",
    "wouldn't", "couldn't", "shouldn't", "haven't", "hasn't",
    # Same words typed without the apostrophe, which is common in texting.
    # Without these, "it isnt good" scored as positive.
    "isnt", "wasnt", "arent", "werent", "aint",
    "dont", "doesnt", "didnt", "cant", "wont",
    "wouldnt", "couldnt", "shouldnt", "havent", "hasnt",
}
NEGATION_WINDOW = 3  # a negation can reach up to 3 tokens ahead

# Words that join two opposing feelings: "tired BUT hopeful".
CONTRAST_WORDS = {"but", "though", "although", "yet"}

# Multi-word slang/idioms joined into one token before tokenizing, so the
# negation logic doesn't misread them ("no" in "no cap", "can't" in "can't wait").
PHRASES = {
    "no cap": "nocap",
    "can't wait": "cantwait",
    "cant wait": "cantwait",
}

class MoodAnalyzer:
    """
    A very simple, rule based mood classifier.
    """

    def __init__(
        self,
        positive_words: Optional[List[str]] = None,
        negative_words: Optional[List[str]] = None,
        signal_weights: Optional[Dict[str, int]] = None,
    ) -> None:
        # Use the default lists from dataset.py if none are provided.
        positive_words = positive_words if positive_words is not None else POSITIVE_WORDS
        negative_words = negative_words if negative_words is not None else NEGATIVE_WORDS
        signal_weights = signal_weights if signal_weights is not None else SIGNAL_WEIGHTS

        # Store as sets for faster lookup.
        self.positive_words = set(w.lower() for w in positive_words)
        self.negative_words = set(w.lower() for w in negative_words)
        self.signal_weights = {k.lower(): v for k, v in signal_weights.items()}
        self.mixed_signals = set(MIXED_SIGNALS)

    # ---------------------------------------------------------------------
    # Preprocessing
    # ---------------------------------------------------------------------

    def preprocess(self, text: str) -> List[str]:
        """
        Convert raw text into a list of tokens the model can work with.

        TODO: Improve this method.

        Right now, it does the minimum:
          - Strips leading and trailing whitespace
          - Converts everything to lowercase
          - Splits on spaces

        Ideas to improve:
          - Remove punctuation
          - Handle simple emojis separately (":)", ":-(", "🥲", "😂")
          - Normalize repeated characters ("soooo" -> "soo")
        """
        cleaned = text.strip().lower()
        cleaned = cleaned.replace("\u2019", "'")              # curly apostrophe -> straight
        cleaned = re.sub(r"([a-z])\1{2,}", r"\1\1", cleaned)  # soooo -> soo
        for phrase, joined in PHRASES.items():
            cleaned = re.sub(rf"\b{re.escape(phrase)}\b", joined, cleaned)
        return TOKEN_PATTERN.findall(cleaned)

    # ---------------------------------------------------------------------
    # Scoring logic
    # ---------------------------------------------------------------------

    def _analyze(self, tokens: List[str]) -> Tuple[int, int, List[str], List[str]]:
        """
        Shared scoring logic used by score_text, predict_label, and explain.

        Returns (positive_total, negative_total, positive_hits, negative_hits).
        negative_total is zero or below. Keeping the two sides separate is what
        lets predict_label tell "mixed" (both sides) apart from "neutral" (neither).
        """
        positive_total = 0
        negative_total = 0
        positive_hits: List[str] = []
        negative_hits: List[str] = []
        negate_left = 0  # tokens left that the current negation still applies to
        negator = ""     # the negation word, so explain() can show "not bad"

        for token in tokens:
            if token in NEGATIONS:
                negate_left = NEGATION_WINDOW
                negator = token
                continue

            # Bittersweet emojis like 🥲 count on both sides.
            if token in self.mixed_signals:
                positive_total += 1
                negative_total -= 1
                positive_hits.append(token)
                negative_hits.append(token)
                negate_left = max(negate_left - 1, 0)
                continue

            # Weighted emojis/slang first, then the plain word lists.
            if token in self.signal_weights:
                value = self.signal_weights[token]
            elif token in self.positive_words:
                value = 1
            elif token in self.negative_words:
                value = -1
            else:
                value = 0

            hit = token
            # Only words get negated. Emojis/emoticons state the writer's mood
            # directly, so in "nothing to do 😢" the 😢 should stay negative.
            if value != 0 and negate_left > 0 and token[0].isalnum():
                value = -value
                hit = f"{negator} {token}"
                negate_left = 0  # one negation flips only one sentiment word

            if value > 0:
                positive_total += value
                positive_hits.append(hit)
            elif value < 0:
                negative_total += value
                negative_hits.append(hit)

            negate_left = max(negate_left - 1, 0)

        return positive_total, negative_total, positive_hits, negative_hits

    def score_text(self, text: str) -> int:
        """
        Compute a numeric "mood score" for the given text.

        Positive words increase the score.
        Negative words decrease the score.

        Modeling improvements implemented (see _analyze):
          - Negation: "not happy" counts as negative, "not bad" as positive
          - Weighted emojis, emoticons, and slang (SIGNAL_WEIGHTS in dataset.py)
          - Bittersweet emojis count on both sides (MIXED_SIGNALS in dataset.py)
        """
        positive_total, negative_total, _, _ = self._analyze(self.preprocess(text))
        return positive_total + negative_total

    # ---------------------------------------------------------------------
    # Label prediction
    # ---------------------------------------------------------------------

    def predict_label(self, text: str) -> str:
        """
        Turn the numeric score for a piece of text into a mood label.

        The default mapping is:
          - score > 0  -> "positive"
          - score < 0  -> "negative"
          - score == 0 -> "neutral"

        Added rule, checked first:
          - positive AND negative evidence, joined by a contrast word
            ("tired but hopeful") -> "mixed"
        The contrast word is required so that posts where one side clearly
        wins (sarcasm like "love ... traffic 🙄") keep their dominant label.
        """
        tokens = self.preprocess(text)
        positive_total, negative_total, _, _ = self._analyze(tokens)

        has_contrast = any(t in CONTRAST_WORDS for t in tokens)
        if positive_total > 0 and negative_total < 0 and has_contrast:
            return "mixed"

        score = positive_total + negative_total
        if score > 0:
            return "positive"
        if score < 0:
            return "negative"
        return "neutral"

    # ---------------------------------------------------------------------
    # Explanations (optional but recommended)
    # ---------------------------------------------------------------------

    def explain(self, text: str) -> str:
        """
        Return a short string explaining WHY the model chose its label.

        TODO:
          - Look at the tokens and identify which ones counted as positive
            and which ones counted as negative.
          - Show the final score.
          - Return a short human readable explanation.

        Example explanation (your exact wording can be different):
          'Score = 2 (positive words: ["love", "great"]; negative words: [])'

        Uses the same _analyze helper as score_text, so the explanation
        always agrees with the score.
        """
        positive_total, negative_total, positive_hits, negative_hits = self._analyze(
            self.preprocess(text)
        )
        score = positive_total + negative_total

        return (
            f"Score = {score} "
            f"(positive: {positive_hits or '[]'}, "
            f"negative: {negative_hits or '[]'})"
        )
