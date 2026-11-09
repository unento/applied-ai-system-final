"""
Shared data for the Mood Machine lab.

This file defines:
  - POSITIVE_WORDS: starter list of positive words
  - NEGATIVE_WORDS: starter list of negative words
  - SIGNAL_WEIGHTS: weighted emojis, emoticons, and slang
  - MIXED_SIGNALS: bittersweet signals that count as both positive and negative
  - SAMPLE_POSTS: short example posts for evaluation and training
  - TRUE_LABELS: human labels for each post in SAMPLE_POSTS
"""

# ---------------------------------------------------------------------
# Starter word lists
# ---------------------------------------------------------------------

POSITIVE_WORDS = [
    "happy",
    "great",
    "good",
    "love",
    "excited",
    "awesome",
    "fun",
    "chill",
    "relaxed",
    "amazing",
    "hopeful",
    "proud",
]

NEGATIVE_WORDS = [
    "sad",
    "bad",
    "terrible",
    "awful",
    "angry",
    "upset",
    "tired",
    "stressed",
    "hate",
    "boring",
]

# Emojis, emoticons, and slang, each with a weight.
# MoodAnalyzer checks these before the word lists above.
#   - Emojis/emoticons get +/-2: they usually state the writer's mood outright.
#   - Slang words get +/-1, the same as regular words.
# Keys must match what MoodAnalyzer.preprocess produces: lowercase, so ":D" -> ":d".
# Deliberately left out because their meaning depends on context:
#   😭 (happy crying vs. sad crying),
#   "lowkey"/"highkey" (intensifiers, not sentiment).
SIGNAL_WEIGHTS = {
    # positive emojis / emoticons
    "😊": 2, "😁": 2, "😍": 2, "🥰": 2, "😂": 2, "🥳": 2, "🎉": 2,
    "🔥": 2, "👍": 2, "🙌": 2, "✨": 2,
    "❤": 2,  # ❤️ (stored without the invisible variation selector, which preprocess drops)
    ":)": 2, ":-)": 2, ":d": 2, ";)": 2,
    # negative emojis / emoticons
    "😢": -2, "😞": -2, "😩": -2, "😤": -2, "😡": -2, "🙄": -2,
    "💔": -2, "👎": -2,
    "💀": -2,  # ambiguous: can mean "dying of laughter"
    ":(": -2, ":-(": -2, ":/": -2,
    # positive slang
    "vibe": 1, "fire": 1, "lit": 1, "goat": 1, "slay": 1, "dope": 1,
    "bussin": 1, "yay": 1, "lol": 1, "lmao": 1,
    "cantwait": 1,  # "can't wait", joined into one token by MoodAnalyzer.preprocess
    # negative slang
    "ugh": -1, "meh": -1, "mid": -1, "cringe": -1, "yikes": -1,
    "smh": -1, "oof": -1, "fml": -1,
}

# Bittersweet signals that count as BOTH +1 and -1.
# 🥲 literally means "smiling through it", so it is evidence for both feelings.
MIXED_SIGNALS = [
    "🥲",
]

# ---------------------------------------------------------------------
# Starter labeled dataset
# ---------------------------------------------------------------------

# Short example posts written as if they were social media updates or messages.
SAMPLE_POSTS = [
    "I love this class so much",
    "Today was a terrible day",
    "Feeling tired but kind of hopeful",
    "This is fine",
    "So excited for the weekend",
    "I am not happy about this",
    "Lowkey stressed but kind of proud of myself",
    "I absolutely love getting stuck in traffic 🙄",
    "no cap this playlist is a vibe 🔥",
    "Got the job!!! 😭😭",
    "ugh mondays 💀",
    "Not bad at all, honestly",
    "Finished my finals but now I have nothing to do 🥲",
    "k.",
    "Can't wait to sleep for 14 hours this weekend",
    "I'm fine. Everything's fine. :)",
    "Just got home from work",
    "The bus was on time today",
    "idk, it was whatever",
    "Highkey the best birthday I've ever had 🥳",
    "My dog learned a new trick today and I'm so proud",
    "Nobody showed up to my party :(",
    "Bruh my laptop crashed and I lost everything",
    "Moving away is exciting but I'm gonna miss everyone",
]

# Human labels for each post above.
# Allowed labels in the starter:
#   - "positive"
#   - "negative"
#   - "neutral"
#   - "mixed"
TRUE_LABELS = [
    "positive",  # "I love this class so much"
    "negative",  # "Today was a terrible day"
    "mixed",     # "Feeling tired but kind of hopeful"
    "neutral",   # "This is fine"
    "positive",  # "So excited for the weekend"
    "negative",  # "I am not happy about this"
    "mixed",     # "Lowkey stressed but kind of proud of myself"
    "negative",  # "I absolutely love getting stuck in traffic 🙄"
    "positive",  # "no cap this playlist is a vibe 🔥"
    "positive",  # "Got the job!!! 😭😭"
    "negative",  # "ugh mondays 💀"
    "positive",  # "Not bad at all, honestly"
    "mixed",     # "Finished my finals but now I have nothing to do 🥲"
    "negative",  # "k."
    "positive",  # "Can't wait to sleep for 14 hours this weekend"
    "negative",   # "I'm fine. Everything's fine. :)"
    "neutral",   # "Just got home from work"
    "neutral",   # "The bus was on time today"
    "neutral",   # "idk, it was whatever"
    "positive",  # "Highkey the best birthday I've ever had 🥳"
    "positive",  # "My dog learned a new trick today and I'm so proud"
    "negative",  # "Nobody showed up to my party :("
    "negative",  # "Bruh my laptop crashed and I lost everything"
    "mixed",     # "Moving away is exciting but I'm gonna miss everyone"
]

# TODO: Add 5-10 more posts and labels.
#
# Requirements:
#   - For every new post you add to SAMPLE_POSTS, you must add one
#     matching label to TRUE_LABELS.
#   - SAMPLE_POSTS and TRUE_LABELS must always have the same length.
#   - Include a variety of language styles, such as:
#       * Slang ("lowkey", "highkey", "no cap")
#       * Emojis (":)", ":(", "🥲", "😂", "💀")
#       * Sarcasm ("I absolutely love getting stuck in traffic")
#       * Ambiguous or mixed feelings
#
# Tips:
#   - Try to create some examples that are hard to label even for you.
#   - Make a note of any examples that you and a friend might disagree on.
#     Those "edge cases" are interesting to inspect for both the rule based
#     and ML models.
#
# Example of how you might extend the lists:
#
# SAMPLE_POSTS.append("Lowkey stressed but kind of proud of myself")
# TRUE_LABELS.append("mixed")
#
# Remember to keep them aligned:
#   len(SAMPLE_POSTS) == len(TRUE_LABELS)