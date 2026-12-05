# Mood Machine: A Self-Checking Mood Classifier

A mood classifier for short social-media posts that **knows when it doesn't know**. Every post is labeled `positive`, `negative`, `neutral` or `mixed` by an explainable rule-based model and double-checked by a machine-learning model. If the system's confidence is too low, it doesn't guess: it sends the post to a human reviewer and says why.

**Why it matters:** mood detection is easy to get confidently wrong. Sarcasm, slang and plain bad news without "sad words" ("I failed my driving test again") fool simple models. A system that hides those mistakes is worse than one that flags them. This project measures how often the classifier is right, and routes the cases it can't handle to a person.

## Original project

This extends **The Mood Machine** from CodePath AI110 Module 3. In the original lab I built a rule-based mood classifier (word lists, weighted emojis and slang, negation handling, a "mixed" rule) and compared it with a small scikit-learn model (bag of words + logistic regression) on 24 hand-labeled posts. It gave one label per post, with no confidence score, no input checks and no way to tell a confident answer from a guess, and its accuracy was measured on the same posts the rules were tuned on.

## What's new in the final project

| Added | File |
|---|---|
| Router that combines both models, scores confidence, and defers to a human below a threshold | `mood_router.py` |
| Input guardrails (empty, too long, unreadable, non-text) | `mood_router.py` |
| Logging of every decision, with reasons, as JSON lines | `logs/mood_machine.log` |
| Command-line interface | `main.py` |
| Streamlit web interface, where a reviewer can set the final label for deferred posts | `app.py` |
| 20-post held-out test set never used for tuning | `holdout_set.py` |
| Evaluation harness (leave-one-out, held-out, threshold sweep, guardrails, consistency) | `evaluate.py` |
| 19 automated tests | `tests/test_router.py` |
| Architecture diagram (Mermaid source) | `diagrams/architecture.mmd` |

## Architecture overview

```mermaid
flowchart TD
    IN[User post] --> G{Input guardrails}
    G -- bad input --> REJ[Rejected with reason]
    G -- ok --> MODELS

    D[(Labeled dataset)] -. training data and examples .-> MODELS

    subgraph MODELS[Three classifiers]
        R[Rule-based]
        M[ML model]
        L[LLM]
    end

    MODELS -- label + confidence from each --> C{Confidence scorer}
    C -- high --> OUT[Mood label + reasons]
    C -- low --> H[Human review]
    H -- reviewer decides --> FINAL[Final mood label]

    T[Testing: evaluation script + automated tests] -. checks .-> C
```

Source: [`diagrams/architecture.mmd`](diagrams/architecture.mmd)

1. **Input guardrails** check the post first. Bad input is rejected with a reason instead of being classified.
2. **The classifiers** each give their opinion:
   - The **rule-based model** labels the post and reports how much evidence it found. That becomes its confidence: 0.40 if it recognized nothing, 0.60 for `mixed`, otherwise 0.50 + 0.15 per point of score (capped at 0.95).
   - The **ML model**, trained on the labeled dataset, gives a second opinion with its probability.
   - The **LLM classifier** (in progress) will add a third opinion, using examples from the same dataset in its prompt.
3. The **confidence scorer** adds 0.15 when the models agree and subtracts 0.15 when they disagree.
4. At or above the **threshold (0.5)**, the system answers. Below it, the post goes to **human review**, with the rule-based label shown as a suggestion. In the Streamlit app, the reviewer picks the final label, and that decision is logged.
5. Every decision is **logged**. Separately, `evaluate.py` and `pytest` check the system's results against labeled data.

## Setup

Requires Python 3.9+.

```bash
git clone https://github.com/unento/applied-ai-system-project.git
cd applied-ai-system-project
python -m venv .venv
```

Activate the virtual environment:

```bash
.venv\Scripts\Activate.ps1        # Windows PowerShell
source .venv/Scripts/activate     # Windows Git Bash
source .venv/bin/activate         # macOS / Linux
```

Install and run:

```bash
pip install -r requirements.txt

python main.py "your post here"   # classify one or more posts from the command line
python main.py                    # interactive mode
streamlit run app.py              # web interface
python evaluate.py                # full reliability report
pytest                            # automated tests
```

## Sample interactions

Real output from:

```bash
python main.py "Had an amazing time at the beach with my family" "I failed my driving test again" "Excited for the trip but stressed about packing" "?!?! ..."
```

None of these posts are in the training data.

**1. Confident answer.** Both models agree.
```
Input:      "Had an amazing time at the beach with my family"
Decision:   positive
Confidence: 0.80
Rules:      positive (0.65)
ML model:   positive (p=0.56)
Why:
  - rules score +1 from ['amazing']
  - ML model agrees (positive, p=0.56)
  - confidence 0.8 >= threshold 0.5: answered
```

**2. Deferred to a human, catching a mistake.** The rules see no sentiment words and would have said `neutral`, which is wrong. The models disagree, confidence drops below the threshold, and the post goes to review instead of being answered wrong.
```
Input:      "I failed my driving test again"
Decision:   NEEDS HUMAN REVIEW (rules suggest: neutral)
Confidence: 0.25
Rules:      neutral (0.40)
ML model:   negative (p=0.56)
Why:
  - rules recognized no sentiment words or emojis
  - ML model disagrees: says negative (p=0.56)
  - confidence 0.25 < threshold 0.5: sent to human review
```

**3. Deferred even though the rules were right.** This is the cost of caution: the ML model disagrees, so a correct `mixed` label still goes to review.
```
Input:      "Excited for the trip but stressed about packing"
Decision:   NEEDS HUMAN REVIEW (rules suggest: mixed)
Confidence: 0.45
Rules:      mixed (0.60)
ML model:   positive (p=0.46)
Why:
  - rules found both sides: +['excited'] / -['stressed']
  - ML model disagrees: says positive (p=0.46)
  - confidence 0.45 < threshold 0.5: sent to human review
```

**4. Guardrail.**
```
Input:      "?!?! ..."
Decision:   REJECTED
Confidence: 0.00
Why:
  - guardrail: input has no words, emojis or emoticons the system can read
```

Each decision is also written to `logs/mood_machine.log` as one JSON line, for example:
```
2026-12-04 18:02:28,239 WARNING {"text": "", "label": "rejected", "confidence": 0.0, "rule_label": null, "rule_confidence": null, "ml_label": null, "ml_confidence": null, "suggested_label": null, "reasons": ["guardrail: input is empty"]}
```

<!-- Optional: add a Streamlit screenshot, e.g. ![Streamlit app](assets/streamlit.png) -->

## Reliability and evaluation

Full output: [`logs/evaluation_report.txt`](logs/evaluation_report.txt), produced by `python evaluate.py`.

**Summary:** On 20 posts it had never seen, the rules alone were right 15/20 times (75%) and the ML model 9/20 (45%). The router answered 12 of the 20 and was right on 10 of those (83%). It sent the other 8 to human review, which caught 3 of the rules' 5 errors. All 5 bad inputs were rejected, all 44 posts gave identical results on repeated runs, and all 19 automated tests pass.

| Measure | Development set (24 posts, leave-one-out) | Held-out set (20 unseen posts) |
|---|---|---|
| Rules alone | 19/24 (79%) | 15/20 (75%) |
| ML alone | 10/24 (42%) | 9/20 (45%) |
| Router: posts answered | 15/24 (62%) | 12/20 (60%) |
| Router: accuracy when answering | **14/15 (93%)** | **10/12 (83%)** |
| Rule errors caught by human review | 4 of 5 | 3 of 5 |
| Average confidence | 0.55 | 0.62 |

"Leave-one-out" means each development post was scored by an ML model retrained without that post, so the model is never graded on a post it memorized.

**Threshold trade-off** (development set). A higher threshold makes automatic answers more accurate, but more posts need a human:

```
Threshold        Answered    Accuracy when answered  Rule errors caught
      0.0    24/24 (100%)               19/24 (79%)                 0/5
      0.3     16/24 (67%)               15/16 (94%)                 4/5
      0.5     15/24 (62%)               14/15 (93%)                 4/5
      0.6     10/24 (42%)                9/10 (90%)                 4/5
      0.7      9/24 (38%)                9/9 (100%)                 5/5
```

**Guardrails and consistency:**
```
PASS  empty string                             guardrail: input is empty
PASS  whitespace only                          guardrail: input is empty
PASS  punctuation only, nothing readable       guardrail: input has no words, emojis or emoticons the system can read
PASS  longer than one post (300 characters)    guardrail: input is 300 characters; the limit is 280 (one short post)
PASS  not text at all                          guardrail: input must be text, got NoneType
Guardrails: 5/5 passed
44/44 posts gave the identical decision and confidence on every run
```

**Automated tests:**
```
$ pytest -q
...................                                                      [100%]
19 passed
```

**What worked:** using disagreement between the two models as a warning sign. Most of the rules' mistakes are posts with no sentiment words ("Dinner tonight was delicious", "My phone screen shattered this morning"), and those are exactly the posts where the models disagree.

**What didn't:** sarcasm with a positive word and no emoji ("Wow, great job breaking the printer again") fools *both* models, so they agree, confidence is high, and the wrong answer goes out. Agreement is not proof. The ML model also almost never predicts `neutral` on new posts, so correct neutral answers are often sent to review unnecessarily.

## Design decisions

- **Rules are primary, ML is a second opinion.** Leave-one-out showed the ML model is right only 42% of the time on posts it hasn't memorized. Letting it overrule the explainable rules would make the system worse, but its disagreement is still a useful warning signal.
- **Defer instead of guess.** For mood detection, a confident wrong answer (missing someone's distress, for example) is worse than asking a human. The cost is that about 40% of posts need review.
- **Threshold 0.5.** Chosen from the development-set sweep, not the held-out set, so the held-out numbers stay a fair test. 0.6 sends five more correct posts to review without catching any extra errors. 0.7 makes every automatic answer correct, but the system then answers only 38% of posts.
- **Leave-one-out plus a separate held-out set.** The original project reported accuracy on the same posts the rules were tuned on. The held-out posts were written after the rules were frozen and weren't used to tune anything.
- **A simple, hand-set confidence formula** instead of a learned calibration. With 24 training posts there isn't enough data to learn one, and a formula is easy to explain and test.
- **Reviewer decisions are logged.** In the Streamlit app, each human decision is saved to `logs/reviews.log` with whether the reviewer changed the suggested label. That makes the human-review step part of the system's record, not just a message on screen.

## Reflection

<!-- TODO (Jonathan): a few sentences on what this project taught you about AI and problem-solving.
     The graded responsible-AI reflection goes in model_card.md, not here. -->

## Portfolio

<!-- TODO (Jonathan): a short paragraph on what this project says about you as an AI engineer. -->

**Demo video:** <!-- optional: Loom link -->

## Repo structure

```
├── main.py                  # command-line interface
├── app.py                   # Streamlit web interface
├── mood_router.py           # guardrails, confidence, human-review routing, logging
├── mood_analyzer.py         # rule-based model (original project)
├── ml_experiments.py        # ML model (original project)
├── dataset.py               # word lists + 24 labeled posts (original project)
├── holdout_set.py           # 20 unseen test posts + guardrail cases
├── evaluate.py              # evaluation harness
├── tests/test_router.py     # automated tests
├── pytest.ini               # pytest settings
├── diagrams/architecture.mmd
├── assets/                  # images for the README
├── logs/evaluation_report.txt
├── model_card.md            # model details, limitations, ethics, reflection
└── reflection_notes.md      # raw notes from the original lab
```
