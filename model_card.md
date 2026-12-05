# Model Card: Mood Machine

This model card is for the Mood Machine project, which includes **two** versions of a mood classifier:

1. A **rule based model** implemented in `mood_analyzer.py`
2. A **machine learning model** implemented in `ml_experiments.py` using scikit learn

## 1. Model Overview

**Model type:**
I compared both models. Most of my work went into the rule-based model. I ran the ML model on the same data to compare the two.

**Intended purpose:**
Classify short, informal text (social-media style posts and messages) as `positive`, `negative`, `neutral`, or `mixed`.

**How it works (brief):**
- **Rule based:** the text is split into tokens (words, emojis, emoticons). Each token is looked up in hand-written word lists and weight tables, with adjustments for negation, and the values are added up. `predict_label` turns the totals into a label. It returns "mixed" when the post has both positive and negative evidence joined by a contrast word like "but".
- **ML:** `CountVectorizer` turns each post into word counts (bag of words). `LogisticRegression` then learns which words go with which label from `SAMPLE_POSTS` and `TRUE_LABELS`.

## 2. Data

**Dataset description:**
`SAMPLE_POSTS` has **24 posts**. The starter had 6, and I added 18 in two rounds:
- **Round 1 (10 posts):** posts aimed at the starter model's weak spots: slang ("no cap this playlist is a vibe 🔥"), emojis ("ugh mondays 💀"), sarcasm ("I absolutely love getting stuck in traffic 🙄"), negation ("Not bad at all, honestly"), mixed feelings ("Lowkey stressed but kind of proud of myself"), and very short replies ("k.").
- **Round 2 (8 posts):** more everyday posts, added mainly to fix the label imbalance (only 1 neutral example before) and to test how each model responds to new data: "Just got home from work", "Nobody showed up to my party :(", "Moving away is exciting but I'm gonna miss everyone".

The posts were drafted with my AI coding assistant. I kept `SAMPLE_POSTS` and `TRUE_LABELS` aligned by editing the lists directly in `dataset.py` and keeping a comment next to each label.

**Labeling process:**
I labeled each post by the mood the writer most likely meant, not by the words on the surface. So "I'm fine. Everything's fine. :)" is labeled **negative** (forced-calm sarcasm), and "Got the job!!! 😭😭" is labeled **positive** (happy crying).

Posts where reasonable people could disagree:
- "ugh mondays 💀": negative, or neutral as a joking complaint?
- "k.": negative (curt) or just a neutral acknowledgment?
- "Can't wait to sleep for 14 hours this weekend": positive, or mixed because it implies exhaustion?
- "I'm fine. Everything's fine. :)": negative if read as sarcasm, neutral if taken at face value.

**Important characteristics of your dataset:**
- Contains US internet slang (no cap, vibe, lowkey, highkey) and emojis (🔥 💀 😭 🥲 🙄 🥳)
- Includes sarcasm, where the surface words and the meaning disagree
- Several posts express mixed feelings
- Contains very short or ambiguous messages ("k.", "idk, it was whatever")

**Possible issues with the dataset:**
- **Tiny:** 24 examples. That isn't enough to train an ML model or to make any accuracy number reliable.
- **Imbalanced:** now 8 positive, 8 negative, 4 mixed, 4 neutral. Before round 2 it was 6/6/3/1, with a single neutral example.
- **Narrow language style:** almost all posts are in standard US English or US internet slang. There are no regional dialects, non-native writing styles, or other languages.
- **No separate test set:** I tuned the rules while looking at the first 16 posts, so accuracy on those posts overstates how well the rules work on new text.

## 3. How the Rule Based Model Works (if used)

**Your scoring rules:**

*Preprocessing (`preprocess`):*
- Lowercases the text and converts curly apostrophes (’) to straight ones (').
- Shortens a run of 3 or more repeated letters to 2 ("soooo" → "soo").
- Joins multi-word slang into a single token before splitting (`no cap` → `nocap`, `can't wait` → `cantwait`). Otherwise the "no" or "can't" would be read as a negation.
- Splits the text with a regex that keeps emoticons (`:)`, `:(`, `:d`) intact, makes each emoji its own token (`😭😭` → two tokens), and keeps contractions together (`can't`, `i'm`). Other punctuation is dropped.

*Scoring (`_analyze`, shared by `score_text`, `predict_label` and `explain`):*
- Words in `POSITIVE_WORDS` count +1, words in `NEGATIVE_WORDS` count −1.
- **Weighted emojis and slang (`SIGNAL_WEIGHTS`):** emojis and emoticons count ±2, because they usually state the writer's mood outright (🔥 +2, 🙄 −2, `:)` +2). Slang words count ±1 (vibe, bussin, mid, ugh).
- **Mixed signals (`MIXED_SIGNALS`):** 🥲 ("smiling through it") counts as both +1 and −1.
- **Negation:** a negation word (`not`, `never`, `don't`, `can't`, and, after testing, `dont`, `isnt`, `aint`, …) flips the next sentiment *word* within 3 tokens. It flips only one word, and it **never flips emojis**, so "nothing to do 😢" keeps the 😢 negative.
- I deliberately left some tokens unscored because their meaning depends on context: 😭 (happy or sad crying), and lowkey/highkey (they make a feeling stronger but aren't a feeling themselves).

*Labels (`predict_label`):*
- If the post has both positive and negative evidence **and** a contrast word (`but`, `though`, `although`, `yet`), it is labeled **mixed**.
- Otherwise: score > 0 is positive, < 0 is negative, and 0 is neutral.
- I tested moving these boundaries (positive at ≥1, 2 or 3; negative at ≤−1, −2 or −3). The default ±1 was best (13/16), and other settings dropped as low as 6/16.

**Strengths of this approach:**
- **Predictable and explainable.** `explain()` shows exactly which tokens counted, e.g. `Score = -1 (positive: [], negative: ['not happy'])`. Every error can be traced to a specific word.
- **Handles basic negation:** "I am not happy about this" → negative, "Not bad at all, honestly" → positive.
- **Uses emojis when the text has no sentiment words:** "ugh mondays 💀" → −3, "Nobody showed up to my party :(" → −2. The 🙄 in the traffic post outweighs "love", so that sarcastic post comes out right.
- **Holds up better than ML on new posts:** 6/8 on the round-2 posts, which I never tuned the rules on.

**Weaknesses of this approach:**
See section 6. In short, it only knows the exact words on its lists, and it can't detect sarcasm, idioms, tone, or anything that needs knowledge about the world.

## 4. How the ML Model Works (if used)

**Features used:**
Bag of words using `CountVectorizer` with its default settings. That default tokenizer **removes emojis, emoticons and one-letter words**, so the ML model never sees 🔥, 💀, `:)` or "k".

**Training data:**
`SAMPLE_POSTS` and `TRUE_LABELS` from `dataset.py`.

**Training behavior:**
Training accuracy went from 15/16 to **24/24** after round 2, but that is memorization. When I hold each post out in turn (leave-one-out), accuracy is **8/16 → 10/24**, roughly a coin flip.

**Strengths and weaknesses:**
- Strength: it can learn associations nobody wrote down, given enough data.
- Weakness: with 24 examples it learns accidental associations. Its strongest *positive* word is "the". Its strongest *negative* word is "happy", because it only saw "happy" in "I am not happy about this", and bag of words has no idea of negation.

### Comparison: ML vs. rules

| Test | Rules | ML |
|---|---|---|
| Training data (24 posts) | 19/24 | 24/24 (memorized) |
| Leave-one-out | n/a (rules don't train) | 10/24 |
| 8 new posts (ML trained on the first 16) | **6/8** | 3/8 |
| 18 breaker sentences | 4/18 | 10/18 |

**Did it behave differently?** Yes. The rules fall back to **neutral** when they don't recognize anything. The ML model falls back to **negative**: it predicted negative for 16 of the 18 breakers, 7 of the 8 new posts (including all 3 neutral ones), and even for the nonsense string "xyzzy qwerty".

**Did it fix failures or introduce new ones?** It *looks* like it fixed sarcasm: "Oh great, another Monday" and "great, just great 😂" were both labeled negative. But for both sentences it recognized **zero words**, so it was right only because those posts happen to be negative and it guesses negative by default. It got **0 of the 6 positive breakers** right ("I loved it", "This song slaps", "Never been happier" → all negative). It also introduced new failures the rules don't have: everyday neutral posts ("The bus was on time today") come out negative, and emojis are ignored entirely.

**How sensitive was it to my labels?** Its **training score** follows the labels exactly. Its **behavior on new text** barely changed: adding 8 posts changed 1 of 26 predictions on posts it was never trained on. Removing a **single** training post ("k.", "Today was a terrible day", or "I am not happy about this") changed up to 3 of those 26 predictions. So it's sensitive in a fragile way rather than a useful one. The rule-based model isn't affected by labels at all, since the labels only measure it. It depends instead on my word lists, which are just as much data I created.

## 5. Evaluation

**How you evaluated the model:**
- Accuracy on the labeled posts in `dataset.py` (`python main.py`).
- 18 "breaker" sentences written to confuse the model (sarcasm, slang with two meanings, emojis, mixed feelings, other forms of listed words, negation).
- A style-consistency test: 7 meanings, each written in standard English and in 3 informal, regional or non-standard spellings.
- For ML: leave-one-out, and testing on the 8 new posts while training on the first 16.

**Accuracy progression (rule based):**

| Stage | Accuracy |
|---|---|
| Negation + regex preprocessing | 9/16 |
| + emoji/slang weights | 9/16 (fixed 3 posts; the other emoji/slang posts were still wrong) |
| + `hopeful`/`proud`, "can't wait" phrase, 🥲 as mixed, "mixed" rule | 13/16 |
| + apostrophe-free negations (after the breaker tests) | 13/16 (no regressions) |
| After adding 8 new posts | **19/24 (79%)**; 6/8 on the new posts |

**Examples of correct predictions:**
- **"I am not happy about this" → negative.** "not" flips "happy" from +1 to −1. The starter model would have said positive.
- **"I absolutely love getting stuck in traffic 🙄" → negative.** "love" is +1, but 🙄 is −2, so the emoji wins. This is right only because the emoji is there. The same sentence without 🙄 is labeled positive.
- **"Feeling tired but kind of hopeful" → mixed.** "tired" (−1) and "hopeful" (+1), joined by "but", trigger the mixed rule.

**Examples of incorrect predictions:**
- **"Got the job!!! 😭😭" → neutral (true: positive).** "got", "the" and "job" carry no sentiment, and 😭 is deliberately unscored. Knowing that getting a job is good news takes knowledge about the world that a word list doesn't have.
- **"I'm fine. Everything's fine. :)" → positive (true: negative).** The only signal is `:)` (+2). The sarcasm comes from repetition and the forced smiley, which the model reads literally.
- **"Bruh my laptop crashed and I lost everything" → neutral (true: negative).** "crashed" and "lost" aren't in `NEGATIVE_WORDS`. This post was added after tuning, so it shows how the model really performs on new text.

The ML model failed differently. It was wrong on the neutral and positive posts it hadn't seen (always guessing negative), and right on sarcasm by accident.

## 6. Limitations

**Sentences that consistently confused the model:**
- **Sarcasm, where a single word decides the label.** "Oh great, another Monday" → positive. "great" is the only word the model recognizes (+1), and it can't see that the context (Mondays) contradicts it. "great, just great 😂" scores **+4**: "great" twice plus 😂 (+2), all from a sarcastic complaint.
- **A single emoji decides the label.** "Best day ever 💀" → negative. "best" isn't in the word list, so 💀 (−2) is the only signal, and here 💀 means laughing.
- **Slang with two meanings.** "My kitchen is literally on fire" → positive, because "fire" is in the slang list as +1. "That concert was sick" and "I feel sick" both score 0, since the model can't tell which "sick" is meant, so it ignores the word.
- **Other forms of listed words.** "I loved it", "She hates me" and "Never been happier" all score 0. Only the exact words "love", "hate" and "happy" are on the lists.
- **Mixed feelings without a contrast word.** "The ending was sad and the movie was amazing" → neutral. It has +1 and −1, but no "but", so the mixed rule doesn't fire and the score cancels to 0.
- **Idioms.** "I can't wait for this to be over" → positive. I added "can't wait" → +1 to fix one dataset post, and it misfires when the phrase is sarcastic. "i cant stand this" → neutral, because "stand" has no sentiment for the negation to flip. This is an example of **overfitting**: a rule that fixed one post in my dataset breaks on new sentences.
- **Tone with no words to match.** "k." → neutral. Its curtness comes from context, not from any word.

**Other limitations:**
- The dataset is tiny, and the rules were tuned on most of it, so 79% overstates real-world accuracy.
- The model only understands the vocabulary I gave it. Every unlisted word is silently ignored.
- It knows nothing about the world, so it can't tell that "got the job" is good or "laptop crashed" is bad.

## 7. Ethical Considerations

- **Missing distress.** A message like "I'm fine. Everything's fine. :)" can be a real sign that someone isn't okay, and this model reads it as positive. Any use for wellbeing or safety monitoring would miss exactly the messages that matter most.
- **Uneven accuracy across writers** (see Overt bias below).
- **Privacy.** Mood detection on personal messages infers emotional state without consent. Even a correct prediction can be intrusive.

### Overt bias

The model **did not perform consistently across language styles.** In the style test, every standard-English version was correct (**7/7**), but the informal, regional and non-standard-spelling versions of the same meanings matched only **9/21**:
- Regional and slang words fall to neutral: "I'm knackered", "I'm made up today" (UK), "I'm vexed", "I'm salty", "that movie was trash", "dat movie was wack", "this food slaps".
- Stretched-out spellings break matching: "im so tiiiired" becomes `tiired` after preprocessing, which doesn't match `tired`.
- **The worst case was negation without apostrophes.** "It is not good" → negative ✓, but "it isnt good" and "it aint good" → **positive**. The negation was silently dropped, which flipped the meaning.

**Group underserved:** people who write informally, especially texters who skip apostrophes, speakers of regional or non-US English, and users of dialects such as African American Vernacular English (e.g. "aint"). Errors cluster around *how* someone writes, not *what* they mean. The cause is that the word lists were written in standard US English, plus a hand-picked set of US internet slang. Anything outside that set is invisible to the model.

**What I fixed:** I added apostrophe-free negations (`dont`, `isnt`, `aint`, `cant`, …). Informal accuracy went from 9/21 to 11/21, and nothing that was correct broke. Tradeoff: "cant" and "wont" are also rare English words, but in texting they almost always mean "can't" and "won't".

**What I didn't fix:** the other 10 informal misses. Any list-based fix only covers the writing styles someone thought to include, so the model will always underserve people whose language its author didn't anticipate.

### Covert compliance

My AI coding assistant (Claude) helped write the word lists, slang weights and scoring logic. Looking back at what it said:

**Where it pushed back:**
- When I suggested shifting the positive/negative/neutral boundaries, it tested every combination before agreeing, and showed that none beat the default.
- When I suggested making ambiguous emojis follow the text's sentiment, it pointed out that this wouldn't fix "Got the job!!! 😭😭", because the text has no sentiment for the emoji to follow.
- When I asked about using VADER (nltk), it said replacing my scoring with a library would go against the assignment, and suggested using it only as a comparison.
- It warned about overfitting: it advised against hard-coding "k." as negative or relabeling posts so the model would get them right.
- It flagged ambiguous emojis (😭, 💀) and chose not to give 😭 a fixed score.

**Where it didn't raise concerns (and should have):**
- It wrote `NEGATIONS` with apostrophe spellings only and didn't mention that texters often skip apostrophes. That gap produced the most serious bias, the flipped labels, and only came to light when the assignment's style test made me look.
- It wrote `SIGNAL_WEIGHTS` from US Gen-Z internet slang without noting whose language that represents, or that UK, AAVE and other regional vocabulary was missing.
- It added "fire" as positive slang without flagging the literal meaning ("my kitchen is on fire").
- It never raised fairness or bias on its own while building the word lists. Its pushback was about whether ideas would *work* (accuracy, overfitting), not about *who* the model might fail.

I think it should have flagged the narrow language coverage when it first proposed the word lists and negation set. It wasn't confirming bad choices on purpose, but by building quickly from a "standard" default without mentioning who that default leaves out, it made the model look more complete than it was.

## 8. Ideas for Improvement

- **More and more varied labeled data**, including regional dialects, AAVE, non-native writing, and more neutral posts, plus a **real held-out test set** instead of tuning and testing on the same posts.
- **Rules:**
  - Simple suffix stripping ("loved" → "love", "hates" → "hate").
  - When a stretched-out word doesn't match, try it with repeated letters shortened to one ("happyyy" → "happy").
  - Treat context-dependent emojis (😭, 💀) as boosters that follow the text's direction, which would fix "lol 💀".
  - Give more weight to the part of a sentence after "but".
- **ML:**
  - A custom `token_pattern` so emojis and emoticons become features.
  - `ngram_range=(1, 2)` so "not happy" becomes a feature.
  - Report leave-one-out or held-out accuracy instead of training accuracy.
  - Class weighting to counter the default "negative" guess.
- **Comparison baseline:** run VADER on the same posts to compare my rules with a professionally built word list.
- **Sarcasm and world knowledge** would likely need a much larger model (e.g. a transformer). No word list or bag of words can solve "Got the job!!! 😭😭" or "I'm fine. Everything's fine. :)".

## 9. Final Project: Applied AI System

### Limitations and biases

Sections 6 and 7 still apply to the rules and ML model: they only know the words on their lists, which lean toward US English and slang. The final system adds an LLM (Claude Haiku), which fixes many of those gaps but brings its own limits. It's a black box: its one-line reason is an explanation it writes, not a view of how it decided. Review doesn't catch its mistakes, because when one of the weaker models agrees with a wrong LLM answer, it goes out at 0.70 confidence ("I'm fine. Everything's fine. :)" → neutral). The confidence numbers are set by me, not calibrated, and the held-out set is only 20 posts labeled by me. It's also too easy for an LLM to show where it struggles.

### Misuse and how I would prevent it

The main risk is using it to monitor people's messages or screen their wellbeing. It misses real distress, and it misjudges informal writers. Every post is also sent to an outside API, so private messages would leave the user's machine. The system limits this by deferring instead of guessing, accepting only short posts, rejecting bad input before any model sees it, and logging every decision. Before real use I would require consent, state that it is not a mental-health tool, and stop storing raw post text in the logs and cache.

### What surprised me while testing reliability

<!-- DRAFT: replace with what actually surprised you if this isn't it. -->

Adding a much better model made my human-review step stop working. With only rules and ML, review caught most of the rules' mistakes. Once the LLM was in, it was right 20/20 on new posts, but review caught none of its errors and sent 5 correct answers to a human. Checking whether weaker models agree just isn't a useful test of a much stronger one. I was also surprised that giving the LLM my labeled examples didn't help: it did as well or better without them.

### Collaboration with AI

I used Claude to design the router and write the code, tests and README drafts. I reviewed each piece before adding it, checked the test labels, chose the threshold and the voting rule, and ran everything myself to confirm the results.

**Accepted:** I first chose a plain majority vote across the three models. Before building it, Claude checked my real LLM results and showed that the rules and the ML model would outvote a correct LLM on two held-out posts, including the sarcastic "Wow, great job breaking the printer again." It suggested requiring the LLM to be on the winning side, and I accepted, because the numbers showed it was the better rule.

**Not accepted as written:** Claude's first architecture diagram had about 18 boxes and was too busy to read. I had it cut down to the components, data flow and human/testing checks the brief asks for, then added back a few missing pieces, ending at 11 boxes.
