# Mood Machine: A Self-Checking Mood Classifier

A mood classifier for short social-media posts that **checks itself before it answers**. Every post is labeled `positive`, `negative`, `neutral` or `mixed` by three models: an explainable rule-based model, a small machine-learning model and an LLM (Claude). The LLM's answer goes out only if at least one other model agrees with it. Otherwise the system doesn't guess: it sends the post to a human reviewer and says why.

**Why it matters:** mood detection is easy to get confidently wrong. Sarcasm, slang and plain bad news without "sad words" ("I failed my driving test again") fool simple models. A system that hides those mistakes is worse than one that flags them. This project measures how often each model is right, and routes the cases where they disagree to a person.

## Original project

This extends **The Mood Machine** from CodePath AI110 Module 3. In the original lab I built a rule-based mood classifier (word lists, weighted emojis and slang, negation handling, a "mixed" rule) and compared it with a small scikit-learn model (bag of words + logistic regression) on 24 hand-labeled posts. It gave one label per post, with no confidence score, no input checks and no way to tell a confident answer from a guess.

## What's new in the final project

| Added | File |
|---|---|
| LLM classifier (Claude) with a few-shot prompt, response cache and safe failure | `llm_classifier.py` |
| Router: three-model vote, confidence score, human review below a threshold, two-model fallback | `mood_router.py` |
| Input guardrails (empty, too long, unreadable, non-text) | `mood_router.py` |
| Logging of every decision, with reasons, as JSON lines | `logs/mood_machine.log` |
| Command-line interface | `main.py` |
| Streamlit web interface, where a reviewer can set the final label for deferred posts | `app.py` |
| 20-post held-out test set never used for tuning | `holdout_set.py` |
| Evaluation harness (7 sections, see below) | `evaluate.py` |
| 30 automated tests (no API key needed) | `tests/` |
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

    MODELS -- label from each --> C{"Vote: LLM + at least one<br/>other model must agree"}
    C -- agree --> OUT[Mood label + reasons]
    C -- no agreement --> H[Human review]
    H -- reviewer decides --> FINAL[Final mood label]

    T[Testing: evaluation script + automated tests] -. checks .-> C
```

Source: [`diagrams/architecture.mmd`](diagrams/architecture.mmd)

1. **Input guardrails** check the post first. Bad input is rejected with a reason and never reaches any model, so it costs no API calls.
2. **Three classifiers** each give an opinion:
   - The **rule-based model** labels the post from its word lists and reports how much evidence it found.
   - The **ML model**, trained on the 24 labeled posts, gives its label and probability.
   - The **LLM** (Claude Haiku) gets the 24 labeled posts as examples in its prompt and returns a label and a one-line reason.
3. The **confidence scorer** runs a majority vote in which **the LLM must be on the winning side**:
   - all three agree: the LLM's label, confidence **0.90**
   - the LLM and one other model agree: the LLM's label, confidence **0.70**
   - no other model agrees with the LLM: confidence **0.40**

   If the LLM has no answer (no API key, API error, empty reply), the router falls back to rules + ML: the rules' label stands, and ML agreement raises its confidence by 0.15 or lowers it by 0.15.
4. At or above the **threshold (0.5)** the system answers. Below it, the post goes to **human review**, with a suggested label. In the Streamlit app, the reviewer picks the final label, and that decision is logged to `logs/reviews.log`.
5. Every decision is **logged**. Separately, `evaluate.py` and `pytest` check the system against labeled data.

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

Install:

```bash
pip install -r requirements.txt
```

**API key (optional).** To classify new posts with the LLM, create a file named `.env` in the project root containing:

```
ANTHROPIC_API_KEY=your-key-here
```

Without a key, everything still runs: the evaluation and the sample posts below use the saved LLM answers in `logs/llm_cache.json`, and new posts fall back to the rules + ML router.

Run:

```bash
python main.py "your post here"   # classify one or more posts from the command line
python main.py                    # interactive mode
streamlit run app.py              # web interface
python evaluate.py                # full reliability report
pytest                            # automated tests
```

## Sample interactions

Real output from:

```bash
python main.py "Had an amazing time at the beach with my family" "I failed my driving test again" "Wow, great job breaking the printer again" "?!?! ..."
```

None of these posts are in the training data.

**1. All three models agree.**
```
Input:      "Had an amazing time at the beach with my family"
Decision:   positive
Confidence: 0.90
Rules:      positive (0.65)
ML model:   positive (p=0.56)
LLM:        positive
Why:
  - rules score +1 from ['amazing']
  - LLM says positive: The writer describes an amazing time with family, expressing clearly good feelings with no negative undertone.
  - all three models agree
  - confidence 0.9 >= threshold 0.5: answered
```

**2. The LLM fixes the rules' blind spot.** The rules see no sentiment words and would say `neutral`. The LLM and the ML model agree on `negative`, so that answer goes out.
```
Input:      "I failed my driving test again"
Decision:   negative
Confidence: 0.70
Rules:      neutral (0.40)
ML model:   negative (p=0.56)
LLM:        negative
Why:
  - rules recognized no sentiment words or emojis
  - LLM says negative: The writer is disappointed about failing a driving test for the second time, with no positive feeling expressed.
  - LLM and ML agree; rules say neutral
  - confidence 0.7 >= threshold 0.5: answered
```

**3. Sent to human review.** The rules and the ML model take "great job" literally. The LLM reads the sarcasm, but no other model agrees with it, so the post goes to a human with the LLM's label as the suggestion. A plain majority vote would have answered `positive`.
```
Input:      "Wow, great job breaking the printer again"
Decision:   NEEDS HUMAN REVIEW (suggested: negative)
Confidence: 0.40
Rules:      positive (0.65)
ML model:   positive (p=0.57)
LLM:        negative
Why:
  - rules score +1 from ['great']
  - LLM says negative: The sarcastic "great job" is actually a complaint about the printer breaking again, so the writer is frustrated.
  - no other model agrees with the LLM
  - confidence 0.4 < threshold 0.5: sent to human review
```

**4. Guardrail.** Unreadable input is rejected before any model runs.
```
Input:      "?!?! ..."
Decision:   REJECTED
Confidence: 0.00
Why:
  - guardrail: input has no words, emojis or emoticons the system can read
```

Each decision is also written to `logs/mood_machine.log` as one JSON line, for example:
```
2026-12-04 18:02:28,239 WARNING {"text": "", "label": "rejected", "confidence": 0.0, ..., "reasons": ["guardrail: input is empty"]}
```

<!-- Optional: add a Streamlit screenshot, e.g. ![Streamlit app](assets/streamlit.png) -->

## Reliability and evaluation

Full output: [`logs/evaluation_report.txt`](logs/evaluation_report.txt), produced by `python evaluate.py`.

**Summary:** On 20 posts it had never seen, the LLM alone was right 20/20 times, the rules 15/20 and the ML model 9/20. The three-model router answered 17 of the 20 and was right on all 17. It sent 3 to human review, but the LLM had been right on all 3, so review added work without catching a mistake. On the 24 development posts, the router passed through all 3 of the LLM's errors, because another model agreed with each one. All 5 bad inputs were rejected, all 44 posts gave identical results on repeated runs, and all 30 automated tests pass.

**Each model alone:**

| Model | Development set (24 posts, leave-one-out) | Held-out set (20 unseen posts) |
|---|---|---|
| Rules | 19/24 (79%) | 15/20 (75%) |
| ML | 10/24 (42%) | 9/20 (45%) |
| LLM (few-shot) | 21/24 (88%) | 20/20 (100%) |

"Leave-one-out" means each development post was scored by an ML model retrained without it, and by an LLM prompt whose examples leave it out, so no model is graded on a post it has seen.

**Two-model router (rules + ML) vs three-model router (+ LLM):**

| Set | Router | Posts answered | Right when answered | Would-be mistakes caught by review |
|---|---|---|---|---|
| Development | two-model | 15/24 (62%) | 14/15 (93%) | 4 of 5 |
| Development | three-model | 22/24 (92%) | 19/22 (86%) | 0 of 3 |
| Held-out | two-model | 12/20 (60%) | 10/12 (83%) | 3 of 5 |
| Held-out | three-model | 17/20 (85%) | **17/17 (100%)** | 0 of 0 |

**Few-shot vs zero-shot prompt.** Showing the LLM the 24 labeled posts as examples did not improve it:

```
development  few-shot   21/24 (88%) correct
development  zero-shot  22/24 (92%) correct
   differs: "I'm fine. Everything's fine. :)"  true=negative  few-shot=neutral  zero-shot=negative
held-out     few-shot   20/20 (100%) correct
held-out     zero-shot  20/20 (100%) correct
```

**Threshold trade-off** (development set):

```
Threshold        Answered    Accuracy when answered   Mistakes caught
     0.00    24/24 (100%)               21/24 (88%)               0/3
     0.50     22/24 (92%)               19/22 (86%)               0/3
     0.75      8/24 (33%)                8/8 (100%)               3/3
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
..............................                                           [100%]
30 passed
```

**What worked:**
- The LLM fixed the rules' biggest blind spot: posts with no sentiment words ("I failed my driving test again", "My phone screen shattered this morning") are now answered correctly.
- Requiring the LLM to be on the winning side stopped the two weaker models from outvoting it on sarcasm ("Wow, great job breaking the printer again").
- The guardrails, cache and fallback make the system run the same way with or without an API key.

**What didn't:**
- Once the LLM was added, human review stopped catching mistakes. The review step was designed when the best model was right 75% of the time, and checking whether weaker models agree is a poor signal against a model that is right 88–100% of the time. The LLM's 3 development-set errors went out at 0.70 confidence, because one of the weaker models happened to agree with each. They are also posts whose correct label is debatable ("This is fine", "k.", "I'm fine. Everything's fine. :)").
- The few-shot examples didn't help. Haiku already handles this task without them.
- The held-out set is too easy for an LLM (20/20), so it can't show where the LLM struggles.

## Design decisions

- **The LLM must be on the winning side of the vote.** A plain majority vote let the rules and the ML model outvote a correct LLM twice on the held-out set (the printer sarcasm and "Just got promoted at work!!"). Requiring a second model to agree with the LLM keeps a check on it without letting weaker models overrule it.
- **Kept human review even though it caught nothing here.** It still matters when the LLM is unavailable (the two-model fallback caught 3 of 5 rule errors on the held-out set) and on harder posts than this test set has. The evaluation reports the cost honestly: 5 correct answers deferred across both sets.
- **Two-model fallback instead of failing.** If there is no API key or the call fails, the system still answers with rules + ML and says so in its reasons.
- **Cached LLM answers.** Every response is saved in `logs/llm_cache.json`, so the evaluation is reproducible without a key, reruns are free, and the same post always gets the same answer.
- **Threshold 0.5.** With the three-model vote, confidence is 0.90, 0.70 or 0.40, so 0.5 means "answer if a second model agrees with the LLM". A threshold of 0.75 catches all 3 development-set errors, but the system then answers only a third of posts.
- **Leave-one-out plus a separate held-out set.** No model is graded on a post it trained on or saw as an example, and the held-out posts weren't used to tune anything.
- **Reviewer decisions are logged.** In the Streamlit app, each human decision is saved with whether the reviewer changed the suggested label.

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
├── mood_router.py           # guardrails, three-model vote, human-review routing, logging
├── llm_classifier.py        # LLM classifier (Claude), prompt, cache
├── mood_analyzer.py         # rule-based model (original project)
├── ml_experiments.py        # ML model (original project)
├── dataset.py               # word lists + 24 labeled posts (original project)
├── holdout_set.py           # 20 unseen test posts + guardrail cases
├── evaluate.py              # evaluation harness
├── tests/                   # automated tests (pytest)
├── pytest.ini               # pytest settings
├── diagrams/architecture.mmd
├── assets/                  # images for the README
├── logs/evaluation_report.txt
├── logs/llm_cache.json      # saved LLM answers (lets the evaluation run without a key)
├── model_card.md            # model details, limitations, ethics, reflection
└── reflection_notes.md      # raw notes from the original lab
```
