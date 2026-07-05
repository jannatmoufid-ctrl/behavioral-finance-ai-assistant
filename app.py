"""
app.py

Streamlit UI for the Behavioral Finance AI Assistant.

Flow:
  1. User uploads a transaction CSV (date, merchant, amount, category)
     or clicks "Use sample data" to try it instantly.
  2. bias_detection.py runs the three rule-based detectors.
  3. For each DETECTED bias, we call the Claude API to generate a short,
     personalized coaching message grounded in the actual evidence found
     (not generic advice -- it references the real numbers).
  4. Results are displayed with confidence levels and the underlying
     evidence, so the user can see *why* each bias was flagged.
"""

import streamlit as st
import pandas as pd
import os
import requests

from bias_detection import load_transactions, run_all_detectors

st.set_page_config(page_title="Behavioral Finance AI Assistant", page_icon="💸", layout="centered")

BIAS_DISPLAY_NAMES = {
    "loss_aversion": "Loss Aversion",
    "present_bias": "Present Bias",
    "mental_accounting": "Mental Accounting",
}

BIAS_DESCRIPTIONS = {
    "loss_aversion": "Keeping a subscription or recurring charge going, even after it stops "
                     "being worth it, because cancelling feels like 'losing' the money already spent.",
    "present_bias": "Overweighting immediate spending right after payday and underweighting "
                    "the needs of your future (end-of-cycle) self.",
    "mental_accounting": "Treating 'bonus' or windfall money (refunds, gifts, bonuses) as more "
                         "spendable than regular income, even though money is money.",
}


def call_claude_for_coaching(bias_key, result):
    """
    Calls the Anthropic API to generate a short, personalized coaching
    message grounded in the specific evidence the detector found.
    Falls back to a template message if no API key is configured, so the
    app still works end-to-end for demo purposes without a key.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    bias_name = BIAS_DISPLAY_NAMES[bias_key]
    evidence = result["evidence"]

    if not api_key:
        return (
            f"[Demo mode -- no API key set] Based on the evidence found ({evidence}), "
            f"consider revisiting this pattern. Setting ANTHROPIC_API_KEY as an environment "
            f"variable will enable real personalized AI coaching here."
        )

    prompt = (
        f"You are a warm, non-judgmental financial coach. A user's transaction data shows "
        f"evidence of '{bias_name}': {evidence}\n\n"
        f"Write a short (3-4 sentence), specific, encouraging coaching message that: "
        f"1) names the pattern in plain language, 2) explains briefly why it happens "
        f"psychologically, 3) gives ONE concrete, small action they could take this week. "
        f"Do not be preachy or use financial jargon. Reference the specific numbers/evidence given."
    )

    try:
        response = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": "claude-sonnet-4-6",
                "max_tokens": 300,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=20,
        )
        response.raise_for_status()
        data = response.json()
        text_blocks = [b["text"] for b in data.get("content", []) if b.get("type") == "text"]
        return "\n".join(text_blocks) if text_blocks else "Could not generate coaching message."
    except Exception as e:
        return f"(Could not reach AI coaching service: {e})"


def render_results(df):
    with st.spinner("Analyzing your transaction patterns..."):
        results = run_all_detectors(df)

    detected_any = any(r["detected"] for r in results.values())

    st.subheader("Your Behavioral Finance Report")
    if not detected_any:
        st.success("No strong behavioral bias signals detected in this data. Nice work!")
        return

    for bias_key, result in results.items():
        display_name = BIAS_DISPLAY_NAMES[bias_key]
        with st.container(border=True):
            if result["detected"]:
                st.markdown(f"### ⚠️ {display_name} — detected ({result['confidence']} confidence)")
            else:
                st.markdown(f"### ✅ {display_name} — not detected")

            st.caption(BIAS_DESCRIPTIONS[bias_key])
            st.write(f"**Evidence:** {result['evidence']}")

            if result["detected"]:
                with st.spinner("Generating personalized coaching..."):
                    coaching = call_claude_for_coaching(bias_key, result)
                st.info(coaching)


def main():
    st.title("💸 Behavioral Finance AI Assistant")
    st.write(
        "Most budgeting apps categorize your spending. This tool goes further: it detects "
        "**behavioral finance biases** — loss aversion, present bias, mental accounting — "
        "directly from your transaction patterns, and coaches you specifically for *your* bias, "
        "not generic advice."
    )

    st.divider()

    col1, col2 = st.columns([2, 1])
    with col1:
        uploaded_file = st.file_uploader("Upload your transactions CSV", type="csv")
    with col2:
        st.write("")
        st.write("")
        use_sample = st.button("Use sample data instead", use_container_width=True)

    with st.expander("What columns should my CSV have?"):
        st.code("date,merchant,amount,category\n2025-01-05,Netflix,-13.99,Entertainment", language="text")
        st.write(
            "`amount` should be negative for spending and positive for income. "
            "`category` should be one of: Groceries, Entertainment, Subscription, Transport, "
            "Shopping, Dining, Utilities, Housing, Income, Other."
        )

    df = None
    if uploaded_file is not None:
        try:
            df = load_transactions(uploaded_file)
        except Exception as e:
            st.error(f"Could not parse this CSV: {e}")
    elif use_sample:
        df = load_transactions("sample_transactions.csv")

    if df is not None:
        st.divider()
        st.write(f"Loaded **{len(df)}** transactions from **{df['date'].min().date()}** to **{df['date'].max().date()}**.")
        render_results(df)


if __name__ == "__main__":
    main()
