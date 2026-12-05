"""
Held-out test posts for evaluate.py.

None of these posts were used to write the rules or to train the ML model.
They exist so the accuracy numbers in the README are measured on text the
system has never seen. Do NOT tune word lists or rules against these posts:
once you do, they stop being a fair test.

Labels follow the same convention as dataset.py: the mood the writer most
likely meant, not the surface words.
"""

HOLDOUT_POSTS = [
    # clear cases with words the rules know
    "Had an amazing time at the beach with my family",
    "This traffic is making me so angry",
    "Ugh, I hate waiting in line at the DMV",
    "The new album is awesome 😍",
    "Feeling sad that summer is over :(",
    # clear cases with words the rules do NOT know
    "Just got promoted at work!!",
    "My phone screen shattered this morning",
    "Dinner tonight was delicious",
    "I failed my driving test again",
    # neutral
    "Going to the store later",
    "The meeting moved to 3pm",
    "Reading a book on the couch",
    # mixed
    "Excited for the trip but stressed about packing",
    "The food was great but the service was terrible",
    # sarcasm / tone
    "Oh wonderful, it's raining on my day off 🙄",
    "Wow, great job breaking the printer again",
    # slang and emoji-only
    "this pizza is bussin fr 🔥",
    "mid movie tbh 👎",
    "😢😢",
    "lol that was hilarious 😂",
]

HOLDOUT_LABELS = [
    "positive",  # "Had an amazing time at the beach with my family"
    "negative",  # "This traffic is making me so angry"
    "negative",  # "Ugh, I hate waiting in line at the DMV"
    "positive",  # "The new album is awesome 😍"
    "negative",  # "Feeling sad that summer is over :("
    "positive",  # "Just got promoted at work!!"
    "negative",  # "My phone screen shattered this morning"
    "positive",  # "Dinner tonight was delicious"
    "negative",  # "I failed my driving test again"
    "neutral",   # "Going to the store later"
    "neutral",   # "The meeting moved to 3pm"
    "neutral",   # "Reading a book on the couch"
    "mixed",     # "Excited for the trip but stressed about packing"
    "mixed",     # "The food was great but the service was terrible"
    "negative",  # "Oh wonderful, it's raining on my day off 🙄"
    "negative",  # "Wow, great job breaking the printer again"
    "positive",  # "this pizza is bussin fr 🔥"
    "negative",  # "mid movie tbh 👎"
    "negative",  # "😢😢"
    "positive",  # "lol that was hilarious 😂"
]

# Inputs the guardrails should reject, with the reason they should fail.
GUARDRAIL_CASES = [
    ("", "empty string"),
    ("     ", "whitespace only"),
    ("?!?! ...", "punctuation only, nothing readable"),
    ("a" * 300, "longer than one post (300 characters)"),
    (None, "not text at all"),
]
