# Reflection Notes

Raw findings collected while building the rule-based model, to draw on when filling in `model_card.md`.
Section references point to where each note fits in the model card.

## Accuracy progression (rule-based, on the 16 posts in `dataset.py`)

| Stage | Correct |
|---|---|
| Negation + basic preprocessing | 9/16 |
| + emoji/slang weights (`SIGNAL_WEIGHTS`) | 9/16 (fixed 🙄 traffic, "no cap … 🔥", "ugh mondays 💀") |
| + `hopeful`/`proud`, "can't wait" phrase, 🥲 as mixed, "mixed" rule | 13/16 (81%) |

Caveat (§5, §8): the rules were tuned while looking at these same 16 posts, so 81% overstates how well they generalize. There is no separate test set.

## Ideas considered but not implemented (§8)

- **Context-dependent emojis.** 😭 and 💀 flip meaning depending on context: "so happy 😭" vs. "so sad 😭", "lol 💀" vs. "ugh mondays 💀". Idea: give these emojis no fixed sign and have them strengthen whatever direction the rest of the text already has.
  - It would fix "lol 💀". That post is currently negative, because 💀 is fixed at −2.
  - It would **not** fix "Got the job!!! 😭😭". The text scores 0 ("got", "the", "job" are neutral), so there is no direction for the emoji to follow.
  - The same idea could treat `!!!` as an intensity booster.
- **Shifting the label thresholds.** Tested every combination of positive at ≥1/2/3 and negative at ≤−1/−2/−3. The default (±1) was best at 13/16, and the others dropped as low as 6/16.
  - A threshold can't change which posts score higher than others. "k." and "Got the job" both score 0 but need opposite labels.
  - The sarcastic ":)" post (+2) sits between correct positives at +1 and +3.
  - Raising the bar breaks posts that have a single sentiment word, which is most short posts.
  - Thresholds would matter more for long posts, where scores add up (or the score could be divided by post length).
- **VADER (nltk) as a third baseline.** It's a professional sentiment lexicon with negation, slang and emoji handling. Using it in place of my own rules would defeat the purpose of the lab, but comparing its accuracy against mine and the ML model would be informative.

## Failure modes (§3 weaknesses, §5 incorrect predictions, §6)

- **World knowledge.** "Got the job!!! 😭😭" means good news, but no individual word says so. Rules that look at words one at a time can't know that getting a job is good.
- **Sarcasm.** "I'm fine. Everything's fine. :)" → positive. The smiley means the opposite of what it says.
  - "I absolutely love getting stuck in traffic 🙄" is correct only because 🙄 (−2) outweighs "love" (+1). Without the emoji, it would be wrong.
- **Curt or terse tone.** "k." → neutral. Its meaning comes from tone and context, not from any word in it.
- **Vocabulary dependence.** "exhausted but proud" → positive, not mixed, because "exhausted" isn't in the word list. The mixed rule works, but only when both sides are in the vocabulary.
- **Overfitting example.** Adding "can't wait" → +1 fixed "Can't wait to sleep for 14 hours", but it wrongly marks "I can't wait for this to be over" as positive. A rule that fixes one post in the dataset can break unseen posts.

## Breaker tests (§3 weaknesses, §5, §6, §7)

18 sentences built to confuse the model: 3/18 correct.
- **One keyword decides the label.** "Oh great, another Monday" → positive (great). "Wow I just love being ignored" → positive (love). "My kitchen is literally on fire" → positive (the slang meaning of "fire").
- **One emoji decides the label.** "Best day ever 💀" → negative. "best" isn't in the word list, so 💀 (−2) was the only signal.
- **Repeated words stack up.** "great, just great 😂" → +4 from a sarcastic post.
- **Other word forms are ignored.** "I loved it", "She hates me" and "Never been happier" all score 0, because only the exact word in the list matches.
- **Words with two meanings are ignored.** "That concert was sick" and "I feel sick" both score 0.
- **The mixed rule misses posts without a contrast word.** "The ending was sad and the movie was amazing" → neutral (+1 −1 = 0).

### Style consistency / bias test

Same meaning, different style. The standard-English versions were 7/7 correct; the informal, slang, regional and non-standard-spelling versions matched only **9/21**.
- Most misses quietly fall to neutral: trash, wack, slaps, mad, salty, knackered (UK), vexed, made up (UK).
- **Missing apostrophes flip negation:** "it isnt good" and "it aint good" → **positive**, while "It is not good" and "I ain't happy" are correct. Dropping apostrophes is very common in texting, so these writers get the *opposite* label.
- Elongated spellings ("happyyy", "tiiiired") collapse to "happyy" and "tiired" in preprocessing and no longer match the word list.

**Main failure pattern:** the model only recognizes words spelled exactly as in its standard-English lists. Anything else is silently ignored. Errors cluster around informal and regional writers, so it is a systematic bias tied to *how* someone writes, not *what* they mean. In a real application (e.g. flagging distress), these users would be misread more often.

### Fix chosen: apostrophe-free negations

Added `dont`, `isnt`, `aint`, `cant`, `wont`, etc. to `NEGATIONS` (and "cant wait" to `PHRASES`).

| Test | Before | After |
|---|---|---|
| Breakers | 3/18 | 4/18 ("I dont love it" → negative) |
| Style consistency (informal) | 9/21 | 11/21 ("it isnt good", "it aint good" → negative) |
| Original dataset | 13/16 | 13/16 (no regressions) |

Spot checks on new sentences: "i dont hate it" → positive, "it wont be boring" → positive, "cant wait for the weekend" → positive. "i cant stand this" → neutral, because "can't stand" is an idiom and "stand" has no sentiment.

Why this one: it was the most serious failure (it produced the *opposite* label, not just neutral), it is tied to writing style, and it is a general fix rather than a patch for one post.

What's still unfixed: the other 10 informal misses (trash, wack, slaps, mad, salty, knackered, vexed, made up, happyyy, tiiiired). They all fall to neutral. Possible next steps: when an elongated word doesn't match, also try it with repeated letters collapsed to one; simple suffix stripping (loved → love); more slang. Every list-based fix still only covers the styles someone thought to include.

## ML model vs. rules (§4, §5, §6)

| Test | ML | Rules |
|---|---|---|
| Training accuracy (what `ml_experiments.py` reports) | 15/16 | 13/16 |
| Leave-one-out (train on 15, test on the 1 held out) | **8/16** | 13/16 |
| Breakers (unseen) | 10/18 | 4/18 |

- **The training score is memorization.** `ml_experiments.py` evaluates on the posts it trained on. With each post held out, ML drops to 50%.
- **The breaker "win" is a default guess.** ML predicted negative for 16/18 breakers and got 0/6 positives right. It also predicts negative for text with no known words ("xyzzy qwerty"). It gets the sarcastic posts right because they are negative and it guesses negative, not because it understands them. For "Oh great, another Monday" and "great, just great 😂" it recognized zero words.
- **It learns accidental associations.** "happy" is its strongest *negative* word (seen only in "I am not happy about this"; bag-of-words ignores negation). "the" is its strongest *positive* word.
- **It is blind to emojis.** CountVectorizer's default tokenizer drops emojis, emoticons and 1-letter words: "Got the job!!! 😭😭" → ['got', 'the', 'job'], "k." → [], ":)" disappears.
- **Label imbalance:** 6 positive, 6 negative, 3 mixed, 1 neutral. With only one neutral example, neutral almost never gets predicted.
- **Takeaway:** the rules are wrong in predictable ways you can trace to a word. ML is right on the posts it memorized and close to random on new ones. With 16 examples, the rules generalize better. ML would need far more data, plus a real held-out test set.

### Adding 8 more posts (16 → 24): which model is more sensitive to the data?

New posts: 3 neutral, 2 positive, 2 negative, 1 mixed. Label balance went from 6/6/3/1 to 8/8/4/4 (pos/neg/mixed/neutral). Rules unchanged.

| | Before (16) | After (24) |
|---|---|---|
| Rules on dataset | 13/16 | 19/24 |
| ML training accuracy | 15/16 | 24/24 |
| ML leave-one-out | 8/16 | 10/24 |
| Rules on 26 unseen posts (breakers + standard-English baselines + 2 plain neutral sentences) | 12/26 | 12/26 |
| ML on the same 26 posts | 15/26 | 15/26 |

- **Cleanest test:** ML trained on the original 16, then both models tested on the 8 new posts → **rules 6/8, ML 3/8**. ML said negative for 7/8, including all 3 neutral posts.
- On the 26 unseen posts ML scores higher only because 13 of them are negative and it guessed negative 20 times.
- **ML is more sensitive, but fragile, not improving.** Its training accuracy rises to 100% through memorization. Its predictions on unseen posts barely moved (1/26 changed). Removing a single training post ("k.", "Today was a terrible day", "I am not happy about this") flips up to 3 unseen-post predictions.
- **The rules are unaffected by labeled posts**, which only measure them. But they depend just as much on data I wrote: the word lists. The two new misses are vocabulary gaps ("crashed", "lost", and "exciting", since only "excited" is listed).
- **Summary:** ML depends on the labeled examples, and 24 isn't enough to generalize. The rules depend on the vocabulary, so they are only as good as what's on the lists.

Possible ML improvements (not tried): a custom `token_pattern` that keeps emojis; `ngram_range=(1, 2)` so "not happy" becomes a feature; more and more balanced data; report held-out accuracy instead of training accuracy.

## Design tradeoffs (§3 scoring rules)

- **"Mixed" needs a contrast word** (but/though/although/yet) as well as both polarities. Without that requirement, "love … traffic 🙄" would also become mixed. Downside: mixed posts without a contrast word are missed.
- **Negation flips words but not emojis.** Otherwise "nothing to do 😢" would flip the 😢 to positive.
- **"no cap" is joined into one token.** Otherwise the "no" acts as a negation and flips the next sentiment word.
- **Emojis weigh ±2, words ±1.** This assumes emojis state the writer's mood more directly than words do.
- **😭 is deliberately unscored.** Making it positive to fix "Got the job" would mislabel every post where it really means sad.

## Ambiguous labels (§2 labeling process)

Posts where reasonable people could disagree on the "true" label:
- "ugh mondays 💀": negative, or neutral as a joking complaint?
- "k.": negative (curt) or neutral (just an acknowledgment)?
- "Can't wait to sleep for 14 hours": positive, or mixed since it implies exhaustion?
- "I'm fine. Everything's fine. :)": negative (sarcasm) or neutral if taken at face value?
