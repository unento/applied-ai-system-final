"""
Reliability layer for the Mood Machine.

The MoodRouter is the main entry point of the system. For every post it:

  1. Checks the input against guardrails (empty, too long, nothing readable).
  2. Asks the rule-based MoodAnalyzer for a label and scores how much
     evidence that label rests on (rule confidence).
  3. Asks the ML model (bag of words + logistic regression) for a second
     opinion and its probability (ML confidence).
  4. Combines the two into a final confidence. If the final confidence is
     below the threshold, the router does NOT guess: it returns
     "needs_review" so a human makes the call.
  5. Logs every decision, with the reasons, to logs/mood_machine.log.

Why the rule-based model is primary and the ML model is only a second
opinion: on posts it was not trained on, the ML model is right about as
often as a coin flip (see model_card.md, section 4), while the rules are
explainable and held up better on new posts. The ML model is still useful
as a check: when the two disagree, that disagreement is a strong signal
that the post is hard and a human should look at it.
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional

from dataset import SAMPLE_POSTS, TRUE_LABELS
from ml_experiments import train_ml_model
from mood_analyzer import MoodAnalyzer

# ---------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------

REVIEW_LABEL = "needs_review"
REJECTED_LABEL = "rejected"

DEFAULT_THRESHOLD = 0.5   # below this, a human reviews the post
MAX_CHARS = 280           # one social-media post; longer text is out of scope

# How much the second opinion moves the confidence.
AGREE_BONUS = 0.15
DISAGREE_PENALTY = 0.15

LOG_DIR = Path(__file__).parent / "logs"
LOG_FILE = LOG_DIR / "mood_machine.log"


def get_logger() -> logging.Logger:
    """Logger that writes one JSON line per decision to logs/mood_machine.log."""
    logger = logging.getLogger("mood_machine")
    if not logger.handlers:
        LOG_DIR.mkdir(exist_ok=True)
        handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


# ---------------------------------------------------------------------
# Result object
# ---------------------------------------------------------------------

@dataclass
class MoodResult:
    text: str
    label: str                        # final answer, "needs_review" or "rejected"
    confidence: float                 # final confidence, 0 to 1
    rule_label: Optional[str] = None
    rule_confidence: Optional[float] = None
    ml_label: Optional[str] = None
    ml_confidence: Optional[float] = None
    suggested_label: Optional[str] = None   # what the rules would say, shown to the reviewer
    reasons: List[str] = field(default_factory=list)

    @property
    def needs_human(self) -> bool:
        return self.label == REVIEW_LABEL

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------

class MoodRouter:
    """
    Combines the rule-based and ML models and decides when to defer to a human.
    """

    def __init__(
        self,
        train_texts: Optional[List[str]] = None,
        train_labels: Optional[List[str]] = None,
        threshold: float = DEFAULT_THRESHOLD,
        log: bool = True,
    ) -> None:
        train_texts = train_texts if train_texts is not None else SAMPLE_POSTS
        train_labels = train_labels if train_labels is not None else TRUE_LABELS

        self.rules = MoodAnalyzer()
        self.vectorizer, self.ml_model = train_ml_model(train_texts, train_labels)
        self.threshold = threshold
        self.logger = get_logger() if log else None

    # -----------------------------------------------------------------
    # Guardrails
    # -----------------------------------------------------------------

    def check_input(self, text) -> Optional[str]:
        """Return a reason string if the input should be rejected, else None."""
        if not isinstance(text, str):
            return f"input must be text, got {type(text).__name__}"
        if not text.strip():
            return "input is empty"
        if len(text) > MAX_CHARS:
            return f"input is {len(text)} characters; the limit is {MAX_CHARS} (one short post)"
        if not self.rules.preprocess(text):
            return "input has no words, emojis or emoticons the system can read"
        return None

    # -----------------------------------------------------------------
    # Confidence scores
    # -----------------------------------------------------------------

    def rule_confidence(self, text: str):
        """
        How much evidence the rule-based label rests on.

        - No sentiment tokens at all: 0.40. A "neutral" here means "I recognized
          nothing", which is weak evidence (e.g. "Got the job!!! 😭😭").
        - "mixed": 0.60. Both sides were found, but mixed is the hardest label.
        - Otherwise: 0.50 + 0.15 per point of score, capped at 0.95.
          Score 1 -> 0.65, score 2 -> 0.80, score 3+ -> 0.95.

        Returns (label, confidence, reason).
        """
        tokens = self.rules.preprocess(text)
        pos_total, neg_total, pos_hits, neg_hits = self.rules._analyze(tokens)
        label = self.rules.predict_label(text)
        score = pos_total + neg_total

        if not pos_hits and not neg_hits:
            return label, 0.40, "rules recognized no sentiment words or emojis"
        if label == "mixed":
            return label, 0.60, f"rules found both sides: +{pos_hits} / -{neg_hits}"
        if score == 0:
            # Evidence on both sides that cancels out, with no contrast word.
            return label, 0.45, f"rules found evidence that cancels out: +{pos_hits} / -{neg_hits}"
        conf = min(0.95, 0.50 + 0.15 * abs(score))
        return label, round(conf, 2), f"rules score {score:+d} from {pos_hits + neg_hits}"

    def ml_opinion(self, text: str):
        """ML label and its predicted probability."""
        X = self.vectorizer.transform([text])
        probs = self.ml_model.predict_proba(X)[0]
        best = probs.argmax()
        return str(self.ml_model.classes_[best]), round(float(probs[best]), 2)

    # -----------------------------------------------------------------
    # Main entry point
    # -----------------------------------------------------------------

    def analyze(self, text) -> MoodResult:
        """Classify one post, or defer it to a human, and log the decision."""
        problem = self.check_input(text)
        if problem:
            result = MoodResult(
                text=text if isinstance(text, str) else repr(text),
                label=REJECTED_LABEL,
                confidence=0.0,
                reasons=[f"guardrail: {problem}"],
            )
            self._log(result, level=logging.WARNING)
            return result

        rule_label, rule_conf, rule_reason = self.rule_confidence(text)
        ml_label, ml_conf = self.ml_opinion(text)
        reasons = [rule_reason]

        if ml_label == rule_label:
            confidence = min(0.99, rule_conf + AGREE_BONUS)
            reasons.append(f"ML model agrees ({ml_label}, p={ml_conf})")
        else:
            confidence = max(0.0, rule_conf - DISAGREE_PENALTY)
            reasons.append(f"ML model disagrees: says {ml_label} (p={ml_conf})")

        confidence = round(confidence, 2)

        if confidence >= self.threshold:
            label = rule_label
            reasons.append(f"confidence {confidence} >= threshold {self.threshold}: answered")
        else:
            label = REVIEW_LABEL
            reasons.append(f"confidence {confidence} < threshold {self.threshold}: sent to human review")

        result = MoodResult(
            text=text,
            label=label,
            confidence=confidence,
            rule_label=rule_label,
            rule_confidence=rule_conf,
            ml_label=ml_label,
            ml_confidence=ml_conf,
            suggested_label=rule_label,
            reasons=reasons,
        )
        self._log(result)
        return result

    def _log(self, result: MoodResult, level: int = logging.INFO) -> None:
        if self.logger:
            self.logger.log(level, json.dumps(result.to_dict(), ensure_ascii=False))


def format_result(result: MoodResult) -> str:
    """Human-readable, multi-line view of a decision (used by main.py and evaluate.py)."""
    shown = result.text if len(result.text) <= 80 else result.text[:77] + "..."
    lines = [f'Input:      "{shown}"']
    if result.label == REJECTED_LABEL:
        lines.append("Decision:   REJECTED")
    elif result.needs_human:
        lines.append(f"Decision:   NEEDS HUMAN REVIEW (rules suggest: {result.suggested_label})")
    else:
        lines.append(f"Decision:   {result.label}")
    lines.append(f"Confidence: {result.confidence:.2f}")
    if result.rule_label is not None:
        lines.append(f"Rules:      {result.rule_label} ({result.rule_confidence:.2f})")
        lines.append(f"ML model:   {result.ml_label} (p={result.ml_confidence:.2f})")
    lines.append("Why:")
    lines.extend(f"  - {r}" for r in result.reasons)
    return "\n".join(lines)
