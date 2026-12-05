"""
Entry point for the Mood Machine.

Usage:
  python main.py "Feeling tired but kind of hopeful"     # classify one or more posts
  python main.py "post one" "post two"
  python main.py                                         # interactive mode

Every post goes through the MoodRouter (mood_router.py): input guardrails,
rule-based label with a confidence score, ML second opinion, and a decision
to answer or send the post to human review. Each decision is also written
to logs/mood_machine.log.

To measure reliability on labeled data, run: python evaluate.py
"""

import sys

from mood_router import MoodRouter, format_result


def run_interactive_loop(router: MoodRouter) -> None:
    print("=== Mood Machine ===")
    print("Type a short post to analyze its mood.")
    print("Type 'quit' or press Enter on an empty line to exit.\n")

    while True:
        try:
            user_input = input("You: ")
        except EOFError:
            break
        if user_input.strip() == "" or user_input.strip().lower() == "quit":
            break
        print(format_result(router.analyze(user_input)))
        print()
    print("Goodbye from the Mood Machine.")


def main(argv) -> None:
    router = MoodRouter()
    if argv:
        for text in argv:
            print(format_result(router.analyze(text)))
            print()
    else:
        run_interactive_loop(router)


if __name__ == "__main__":
    # Windows terminals default to a code page that can't print emojis.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
