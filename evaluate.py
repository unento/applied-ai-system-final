"""
Evaluation harness for the Mood Machine.

Runs the full system on predefined inputs and prints a reliability summary:

  1. Development set (the 24 posts in dataset.py), using leave-one-out:
     for each post, the ML model is retrained on the other 23, so it is
     never graded on a post it memorized.
  2. Held-out set (the 20 posts in holdout_set.py), never used for tuning.
  3. Threshold sweep on the development set, to show the trade-off between
     answering more posts and answering them correctly.
  4. Guardrail cases: bad inputs that must be rejected, not classified.
  5. Consistency: the same input must always give the same decision.

The full report is also saved to logs/evaluation_report.txt.

Usage:
  python evaluate.py
"""

import sys
from pathlib import Path
from statistics import mean
from typing import List

from dataset import SAMPLE_POSTS, TRUE_LABELS
from holdout_set import HOLDOUT_POSTS, HOLDOUT_LABELS, GUARDRAIL_CASES
from mood_router import MoodRouter, MoodResult, REJECTED_LABEL, DEFAULT_THRESHOLD

REPORT_FILE = Path(__file__).parent / "logs" / "evaluation_report.txt"
_lines: List[str] = []


def out(line: str = "") -> None:
    print(line)
    _lines.append(line)


def short(text, width: int = 46) -> str:
    text = text if isinstance(text, str) else repr(text)
    return text if len(text) <= width else text[: width - 3] + "..."


# ---------------------------------------------------------------------
# Running the system
# ---------------------------------------------------------------------

def run_leave_one_out(threshold: float) -> List[MoodResult]:
    """Router decisions on the dev set, retraining the ML model without each post."""
    results = []
    for i, text in enumerate(SAMPLE_POSTS):
        train_texts = SAMPLE_POSTS[:i] + SAMPLE_POSTS[i + 1:]
        train_labels = TRUE_LABELS[:i] + TRUE_LABELS[i + 1:]
        router = MoodRouter(train_texts, train_labels, threshold=threshold, log=False)
        results.append(router.analyze(text))
    return results


def summarize(results: List[MoodResult], labels: List[str]) -> dict:
    n = len(results)
    rules_right = sum(r.rule_label == y for r, y in zip(results, labels))
    ml_right = sum(r.ml_label == y for r, y in zip(results, labels))
    answered = [(r, y) for r, y in zip(results, labels) if not r.needs_human]
    answered_right = sum(r.label == y for r, y in answered)
    reviewed = [(r, y) for r, y in zip(results, labels) if r.needs_human]
    caught = sum(r.suggested_label != y for r, y in reviewed)
    return {
        "n": n,
        "rules_right": rules_right,
        "ml_right": ml_right,
        "answered": len(answered),
        "answered_right": answered_right,
        "reviewed": len(reviewed),
        "caught": caught,
        "rule_errors": n - rules_right,
        "avg_conf": mean(r.confidence for r in results),
    }


def pct(a: int, b: int) -> str:
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else f"{a}/{b}"


def print_table(results: List[MoodResult], labels: List[str]) -> None:
    out(f"{'Post':<46} {'True':<8} {'Rules':<8} {'ML':<8} {'Conf':>4}  Decision")
    out("-" * 100)
    for r, y in zip(results, labels):
        if r.needs_human:
            decision = "REVIEW"
            mark = "(rules wrong: caught)" if r.suggested_label != y else "(rules right: extra work)"
        else:
            decision = r.label
            mark = "PASS" if r.label == y else "FAIL"
        out(f"{short(r.text):<46} {y:<8} {r.rule_label:<8} {r.ml_label:<8} {r.confidence:>4.2f}  {decision} {mark}")


def print_summary(s: dict, ml_note: str) -> None:
    out("")
    out(f"Rules alone:          {pct(s['rules_right'], s['n'])} correct")
    out(f"ML alone {ml_note}: {pct(s['ml_right'], s['n'])} correct")
    out(f"Router answered:      {pct(s['answered'], s['n'])} of posts")
    out(f"  accuracy on those:  {pct(s['answered_right'], s['answered'])}")
    out(f"Sent to human review: {s['reviewed']} posts; "
        f"{s['caught']} of the {s['rule_errors']} rule errors were caught there")
    out(f"Average confidence:   {s['avg_conf']:.2f}")


# ---------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------

def section_dev() -> None:
    out("=" * 100)
    out(f"1. DEVELOPMENT SET: dataset.py, {len(SAMPLE_POSTS)} posts, leave-one-out, threshold {DEFAULT_THRESHOLD}")
    out("=" * 100)
    results = run_leave_one_out(DEFAULT_THRESHOLD)
    print_table(results, TRUE_LABELS)
    print_summary(summarize(results, TRUE_LABELS), "(leave-one-out)")


def section_holdout() -> None:
    out("")
    out("=" * 100)
    out(f"2. HELD-OUT SET: holdout_set.py, {len(HOLDOUT_POSTS)} unseen posts, threshold {DEFAULT_THRESHOLD}")
    out("=" * 100)
    router = MoodRouter(threshold=DEFAULT_THRESHOLD, log=False)
    results = [router.analyze(t) for t in HOLDOUT_POSTS]
    print_table(results, HOLDOUT_LABELS)
    print_summary(summarize(results, HOLDOUT_LABELS), "(unseen posts)")


def section_sweep() -> None:
    out("")
    out("=" * 100)
    out("3. THRESHOLD SWEEP on the development set (leave-one-out)")
    out("   Higher threshold = fewer automatic answers, but more of them correct.")
    out("=" * 100)
    out(f"{'Threshold':>9}  {'Answered':>14}  {'Accuracy when answered':>24}  {'Rule errors caught':>18}")
    for threshold in [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        s = summarize(run_leave_one_out(threshold), TRUE_LABELS)
        out(f"{threshold:>9.1f}  {pct(s['answered'], s['n']):>14}  "
            f"{pct(s['answered_right'], s['answered']):>24}  "
            f"{str(s['caught']) + '/' + str(s['rule_errors']):>18}")


def section_guardrails() -> int:
    out("")
    out("=" * 100)
    out("4. GUARDRAILS: bad inputs must be rejected, not classified")
    out("=" * 100)
    router = MoodRouter(log=False)
    passed = 0
    for text, description in GUARDRAIL_CASES:
        try:
            r = router.analyze(text)
            ok = r.label == REJECTED_LABEL
            detail = r.reasons[0]
        except Exception as exc:  # a crash is a failure, not a rejection
            ok = False
            detail = f"crashed: {type(exc).__name__}: {exc}"
        passed += ok
        out(f"{'PASS' if ok else 'FAIL'}  {description:<40} {detail}")
    out(f"\nGuardrails: {passed}/{len(GUARDRAIL_CASES)} passed")
    return passed


def section_consistency() -> int:
    out("")
    out("=" * 100)
    out("5. CONSISTENCY: same input, 5 runs, two separately built routers")
    out("=" * 100)
    a, b = MoodRouter(log=False), MoodRouter(log=False)
    posts = HOLDOUT_POSTS + SAMPLE_POSTS
    stable = 0
    for text in posts:
        decisions = {(r.label, r.confidence) for r in (a.analyze(text) for _ in range(5))}
        decisions |= {(b.analyze(text).label, b.analyze(text).confidence)}
        stable += len(decisions) == 1
    out(f"{stable}/{len(posts)} posts gave the identical decision and confidence on every run")
    return stable


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    section_dev()
    section_holdout()
    section_sweep()
    section_guardrails()
    section_consistency()
    REPORT_FILE.parent.mkdir(exist_ok=True)
    REPORT_FILE.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    print(f"\nReport saved to {REPORT_FILE.relative_to(Path(__file__).parent)}")


if __name__ == "__main__":
    main()
