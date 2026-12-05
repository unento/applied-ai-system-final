"""
Streamlit interface for the Mood Machine.

Run with:  streamlit run app.py

The page sends each post through the same MoodRouter as main.py
(rules + ML model + LLM). Posts are sent to the Claude API unless the
answer is already cached in logs/llm_cache.json. When the
router defers a post to a human, the page lets a reviewer choose the final
label, and that decision is logged to logs/reviews.log.
"""

import copy
import json
from datetime import datetime

import streamlit as st

from mood_router import (
    MoodRouter,
    DEFAULT_THRESHOLD,
    LOG_DIR,
    REJECTED_LABEL,
)

LABELS = ["positive", "negative", "neutral", "mixed"]
REVIEW_LOG = LOG_DIR / "reviews.log"


@st.cache_resource
def load_router() -> MoodRouter:
    """Build (and train) the router once, then reuse it on every click."""
    return MoodRouter()


def router_with_threshold(threshold: float) -> MoodRouter:
    """A shallow copy that shares the trained models but uses its own threshold,
    so the demo slider never changes the cached router."""
    router = copy.copy(load_router())
    router.threshold = threshold
    return router


def log_review(result, final_label: str) -> None:
    """Append the reviewer's decision to logs/reviews.log as one JSON line."""
    LOG_DIR.mkdir(exist_ok=True)
    entry = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "text": result.text,
        "suggested_label": result.suggested_label,
        "final_label": final_label,
        "reviewer_changed_label": final_label != result.suggested_label,
        "confidence": result.confidence,
    }
    with open(REVIEW_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------

st.set_page_config(page_title="Mood Machine", page_icon="🧭")
st.title("Mood Machine")
st.write(
    "Classifies the mood of a short post with three models: rules, a small ML model "
    "and an LLM. When they don't agree enough, it sends the post to a human instead of guessing."
)

with st.sidebar:
    st.header("Demo setting")
    threshold = st.slider(
        "Confidence threshold",
        min_value=0.0, max_value=0.95, value=DEFAULT_THRESHOLD, step=0.05,
        help="Posts below this confidence go to human review.",
    )
    st.caption(
        f"Demo only. The system default is {DEFAULT_THRESHOLD}; "
        "reloading the page resets it."
    )

with st.form("analyze"):
    text = st.text_area("Post", max_chars=400, placeholder="e.g. Feeling tired but kind of hopeful")
    submitted = st.form_submit_button("Analyze")

if submitted:
    st.session_state["result"] = router_with_threshold(threshold).analyze(text)
    st.session_state["reviewed"] = None

result = st.session_state.get("result")

if result is not None:
    st.divider()

    # Decision
    if result.label == REJECTED_LABEL:
        st.error(f"**Rejected.** {result.reasons[0].removeprefix('guardrail: ').capitalize()}.")
    elif result.needs_human:
        st.warning(f"**Needs human review.** Suggested label: **{result.suggested_label}**.")
    else:
        st.success(f"**{result.label.capitalize()}**")

    if result.label != REJECTED_LABEL:
        st.progress(result.confidence, text=f"Confidence: {result.confidence:.2f} (threshold {threshold:.2f})")

        col1, col2, col3 = st.columns(3)
        col1.metric("Rule-based model", result.rule_label, f"confidence {result.rule_confidence:.2f}", delta_color="off")
        col2.metric("ML model", result.ml_label, f"probability {result.ml_confidence:.2f}", delta_color="off")
        col3.metric("LLM", result.llm_label or "no answer", "Claude" if result.llm_label else "using rules + ML", delta_color="off")

    st.markdown("**Why**")
    st.markdown("\n".join(f"- {reason}" for reason in result.reasons))

    # Human review
    if result.needs_human:
        st.divider()
        st.subheader("Reviewer decision")
        reviewed = st.session_state.get("reviewed")
        if reviewed:
            st.success(f"Final label: **{reviewed}** (saved to logs/reviews.log)")
        else:
            with st.form("review"):
                final_label = st.radio(
                    "Final label",
                    LABELS,
                    index=LABELS.index(result.suggested_label),
                    horizontal=True,
                )
                if st.form_submit_button("Save decision"):
                    log_review(result, final_label)
                    st.session_state["reviewed"] = final_label
                    st.rerun()
