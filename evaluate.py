"""
Evaluation harness for the Mood Machine.

Runs the full system on predefined inputs and prints a reliability summary:

  1. Development set (the 24 posts in dataset.py), using leave-one-out:
     for each post, the ML model is retrained on the other 23 and the LLM's
     examples leave that post out, so no model is graded on a post it has seen.
  2. Held-out set (the 20 posts in holdout_set.py), never used for tuning.
  3. Two-model router (rules + ML) vs three-model router (+ LLM).
  4. LLM few-shot prompt vs zero-shot prompt (does the specialization help?).
  5. Threshold sweep on the development set.
  6. Guardrail cases: bad inputs that must be rejected, not classified.
  7. Consistency: the same input must always give the same decision.

LLM answers come from logs/llm_cache.json when available, so a rerun costs
nothing and works without an API key. Posts with no cached answer and no
key fall back to the two-model rule (the report says how many).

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
from llm_classifier import LLMClassifier
from mood_router import MoodRouter, MoodResult, REJECTED_LABEL, DEFAULT_THRESHOLD

REPORT_FILE = Path(__file__).parent / "logs" / "evaluation_report.txt"
_lines: List[str] = []


def out(line: str = "") -> None:
    print(line)
    _lines.append(line)


def short(text, width: int = 44) -> str:
    text = text if isinstance(text, str) else repr(text)
    return text if len(text) <= width else text[: width - 3] + "..."


def pct(a: int, b: int) -> str:
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else f"{a}/{b}"


def header(title: str, note: str = "") -> None:
    out("")
    out("=" * 104)
    out(title)
    if note:
        out(note)
    out("=" * 104)


# ---------------------------------------------------------------------
# Running the system
# ---------------------------------------------------------------------

def run_dev(threshold: float = DEFAULT_THRESHOLD, use_llm: bool = True) -> List[MoodResult]:
    """Router decisions on the dev set, leaving each post out of training and examples."""
    results = []
    for i, text in enumerate(SAMPLE_POSTS):
        train_texts = SAMPLE_POSTS[:i] + SAMPLE_POSTS[i + 1:]
        train_labels = TRUE_LABELS[:i] + TRUE_LABELS[i + 1:]
        router = MoodRouter(train_texts, train_labels, threshold=threshold, log=False, use_llm=use_llm)
        results.append(router.analyze(text))
    return results


def run_holdout(threshold: float = DEFAULT_THRESHOLD, use_llm: bool = True) -> List[MoodResult]:
    router = MoodRouter(threshold=threshold, log=False, use_llm=use_llm)
    return [router.analyze(t) for t in HOLDOUT_POSTS]


def summarize(results: List[MoodResult], labels: List[str]) -> dict:
    pairs = list(zip(results, labels))
    answered = [(r, y) for r, y in pairs if not r.needs_human]
    reviewed = [(r, y) for r, y in pairs if r.needs_human]
    return {
        "n": len(pairs),
        "rules_right": sum(r.rule_label == y for r, y in pairs),
        "ml_right": sum(r.ml_label == y for r, y in pairs),
        "llm_right": sum(r.llm_label == y for r, y in pairs),
        "llm_missing": sum(r.llm_label is None for r, _ in pairs),
        "answered": len(answered),
        "answered_right": sum(r.label == y for r, y in answered),
        "reviewed": len(reviewed),
        # a "would-be mistake" is a post where the system's candidate label was wrong
        "would_be_mistakes": sum(r.suggested_label != y for r, y in pairs),
        "caught": sum(r.suggested_label != y for r, y in reviewed),
        "avg_conf": mean(r.confidence for r in results),
    }


def print_table(results: List[MoodResult], labels: List[str]) -> None:
    out(f"{'Post':<44} {'True':<8} {'Rules':<8} {'ML':<8} {'LLM':<8} {'Conf':>4}  Decision")
    out("-" * 104)
    for r, y in zip(results, labels):
        if r.needs_human:
            mark = "(would have been wrong: caught)" if r.suggested_label != y else "(was right: extra work)"
            decision = f"REVIEW {mark}"
        else:
            decision = f"{r.label} {'PASS' if r.label == y else 'FAIL'}"
        out(f"{short(r.text):<44} {y:<8} {r.rule_label:<8} {r.ml_label:<8} "
            f"{(r.llm_label or '-'):<8} {r.confidence:>4.2f}  {decision}")


def print_summary(s: dict) -> None:
    out("")
    out(f"Rules alone:          {pct(s['rules_right'], s['n'])} correct")
    out(f"ML alone:             {pct(s['ml_right'], s['n'])} correct")
    llm_note = f"  ({s['llm_missing']} posts had no LLM answer)" if s["llm_missing"] else ""
    out(f"LLM alone:            {pct(s['llm_right'], s['n'])} correct{llm_note}")
    out(f"Router answered:      {pct(s['answered'], s['n'])} of posts")
    out(f"  accuracy on those:  {pct(s['answered_right'], s['answered'])}")
    out(f"Sent to human review: {s['reviewed']} posts; "
        f"{s['caught']} of the {s['would_be_mistakes']} would-be mistakes were caught there")
    out(f"Average confidence:   {s['avg_conf']:.2f}")


# ---------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------

def section_dev() -> None:
    header(f"1. DEVELOPMENT SET: dataset.py, {len(SAMPLE_POSTS)} posts, leave-one-out, threshold {DEFAULT_THRESHOLD}")
    results = run_dev()
    print_table(results, TRUE_LABELS)
    print_summary(summarize(results, TRUE_LABELS))


def section_holdout() -> None:
    header(f"2. HELD-OUT SET: holdout_set.py, {len(HOLDOUT_POSTS)} unseen posts, threshold {DEFAULT_THRESHOLD}")
    results = run_holdout()
    print_table(results, HOLDOUT_LABELS)
    print_summary(summarize(results, HOLDOUT_LABELS))


def section_compare_routers() -> None:
    header("3. TWO-MODEL ROUTER (rules + ML) vs THREE-MODEL ROUTER (+ LLM)")
    out(f"{'Set':<12} {'Router':<14} {'Answered':>14} {'Right when answered':>21} {'Mistakes caught':>17}")
    for set_name, runner, labels in [("development", run_dev, TRUE_LABELS),
                                     ("held-out", run_holdout, HOLDOUT_LABELS)]:
        for router_name, use_llm in [("two-model", False), ("three-model", True)]:
            s = summarize(runner(use_llm=use_llm), labels)
            out(f"{set_name:<12} {router_name:<14} {pct(s['answered'], s['n']):>14} "
                f"{pct(s['answered_right'], s['answered']):>21} "
                f"{str(s['caught']) + '/' + str(s['would_be_mistakes']):>17}")


def section_prompts() -> None:
    header("4. LLM PROMPT: few-shot (24 labeled examples) vs zero-shot (instructions only)",
           "   Does showing the model labeled examples change its answers?")
    for set_name, posts, labels in [("development", SAMPLE_POSTS, TRUE_LABELS),
                                    ("held-out", HOLDOUT_POSTS, HOLDOUT_LABELS)]:
        answers = {}
        for few_shot in (True, False):
            clf = LLMClassifier(few_shot=few_shot)
            answers[few_shot] = [clf.classify(t) for t in posts]
        for few_shot, name in [(True, "few-shot"), (False, "zero-shot")]:
            got = answers[few_shot]
            right = sum(a is not None and a[0] == y for a, y in zip(got, labels))
            missing = sum(a is None for a in got)
            note = f"  ({missing} no answer)" if missing else ""
            out(f"{set_name:<12} {name:<10} {pct(right, len(posts))} correct{note}")
        for text, y, a, b in zip(posts, labels, answers[True], answers[False]):
            la, lb = (a[0] if a else "-"), (b[0] if b else "-")
            if la != lb:
                out(f'   differs: "{text}"  true={y}  few-shot={la}  zero-shot={lb}')


def section_sweep() -> None:
    header("5. THRESHOLD SWEEP on the development set (leave-one-out)",
           "   Higher threshold = fewer automatic answers, but more of them correct.")
    out(f"{'Threshold':>9}  {'Answered':>14}  {'Accuracy when answered':>24}  {'Mistakes caught':>16}")
    for threshold in [0.0, 0.3, 0.5, 0.75, 0.95]:
        s = summarize(run_dev(threshold), TRUE_LABELS)
        out(f"{threshold:>9.2f}  {pct(s['answered'], s['n']):>14}  "
            f"{pct(s['answered_right'], s['answered']):>24}  "
            f"{str(s['caught']) + '/' + str(s['would_be_mistakes']):>16}")


def section_guardrails() -> int:
    header("6. GUARDRAILS: bad inputs must be rejected, not classified")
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
    header("7. CONSISTENCY: same input, 5 runs, two separately built routers")
    a, b = MoodRouter(log=False), MoodRouter(log=False)
    posts = HOLDOUT_POSTS + SAMPLE_POSTS
    stable = 0
    for text in posts:
        decisions = {(r.label, r.confidence) for r in (a.analyze(text) for _ in range(5))}
        decisions.add((b.analyze(text).label, b.analyze(text).confidence))
        stable += len(decisions) == 1
    out(f"{stable}/{len(posts)} posts gave the identical decision and confidence on every run")
    return stable


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    probe = LLMClassifier()
    out(f"LLM model: {probe.model}  (answers cached in logs/llm_cache.json)")
    section_dev()
    section_holdout()
    section_compare_routers()
    section_prompts()
    section_sweep()
    section_guardrails()
    section_consistency()
    REPORT_FILE.parent.mkdir(exist_ok=True)
    REPORT_FILE.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    print(f"\nReport saved to {REPORT_FILE.relative_to(Path(__file__).parent)}")


if __name__ == "__main__":
    main()
