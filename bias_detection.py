"""
bias_detection.py

Core IP of the project: three rule-based detectors that infer behavioral
finance biases directly from raw transaction data. No self-reported surveys.

Each detector returns a dict:
    {
        "detected": bool,
        "confidence": "low" | "medium" | "high",
        "evidence": str (human-readable explanation),
        "raw_data": dict (numbers backing the evidence, for transparency)
    }
"""

import pandas as pd
from collections import defaultdict


def load_transactions(path_or_buffer):
    """Load a transactions CSV into a clean, typed DataFrame."""
    df = pd.read_csv(path_or_buffer, parse_dates=["date"])
    df["amount"] = df["amount"].astype(float)
    df["is_income"] = df["amount"] > 0
    df = df.sort_values("date").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 1. LOSS AVERSION
# ---------------------------------------------------------------------------
def detect_loss_aversion(df, min_months=6, price_increase_tolerance=0.0):
    """
    Flags recurring subscription-like charges (same merchant, similar amount,
    ~monthly cadence) that persist for a long stretch with no sign of
    cancellation -- especially if the price increased and the user still
    didn't cancel. This is the classic "sunk cost / loss aversion" pattern:
    people keep paying for things they're not using rather than take the
    (perceived) loss of "wasting" what they already paid.

    Essential bills (Housing, Utilities) are excluded on purpose -- you can't
    meaningfully "cancel" rent or electricity, so they're not evidence of a
    behavioral bias. This detector targets discretionary recurring charges
    (subscriptions, memberships) that the user *could* cancel but doesn't.
    """
    NON_DISCRETIONARY = {"Housing", "Utilities"}
    spend = df[(df["amount"] < 0) & (~df["category"].isin(NON_DISCRETIONARY))].copy()
    spend["month"] = spend["date"].dt.to_period("M")

    merchant_months = defaultdict(set)
    merchant_amounts = defaultdict(list)
    for _, row in spend.iterrows():
        merchant_months[row["merchant"]].add(row["month"])
        merchant_amounts[row["merchant"]].append(abs(row["amount"]))

    flagged = []
    for merchant, months in merchant_months.items():
        if len(months) >= min_months:
            amounts = merchant_amounts[merchant]
            avg_amount = sum(amounts) / len(amounts)
            variance = sum((a - avg_amount) ** 2 for a in amounts) / len(amounts)
            std_dev = variance ** 0.5
            coefficient_of_variation = std_dev / avg_amount if avg_amount else 0

            # A TRUE subscription/membership has low amount variance (it's a
            # fixed fee each cycle). High variance (e.g. Starbucks visits of
            # different sizes) means it's incidental frequent spending, not a
            # recurring charge -- exclude those from this detector entirely.
            is_true_subscription = coefficient_of_variation < 0.15
            if not is_true_subscription:
                continue

            price_increased = max(amounts) > min(amounts) * (1 + price_increase_tolerance)
            flagged.append({
                "merchant": merchant,
                "months_active": len(months),
                "price_increased": price_increased,
                "avg_amount": avg_amount,
            })

    if not flagged:
        return {
            "detected": False,
            "confidence": "n/a",
            "evidence": "No long-running recurring charges found.",
            "raw_data": {},
        }

    # Prioritize ones where price increased and user still never cancelled
    flagged.sort(key=lambda x: (x["price_increased"], x["months_active"]), reverse=True)
    top = flagged[0]

    confidence = "high" if top["price_increased"] else "medium"
    evidence = (
        f"'{top['merchant']}' has been charged for {top['months_active']} consecutive months "
        f"averaging ~{top['avg_amount']:.2f} per charge"
    )
    if top["price_increased"]:
        evidence += ", and the price increased during that time with no cancellation."
    else:
        evidence += " with no interruption -- a candidate for reassessment."

    return {
        "detected": True,
        "confidence": confidence,
        "evidence": evidence,
        "raw_data": {"flagged_merchants": flagged},
    }


# ---------------------------------------------------------------------------
# 2. PRESENT BIAS (hyperbolic discounting)
# ---------------------------------------------------------------------------
def detect_present_bias(df, early_window=7, late_window_start=20):
    """
    Compares discretionary spending volume in the days right after each
    paycheck (early_window) vs. the days right before the next one
    (from late_window_start to end of month). A strong early spike
    followed by a late-month pullback signals hyperbolic discounting --
    overweighting immediate gratification vs. future/next-cycle needs.
    """
    income = df[df["is_income"]].copy()
    if income.empty:
        return {"detected": False, "confidence": "n/a",
                "evidence": "No income transactions found to anchor pay cycles.", "raw_data": {}}

    spend = df[df["amount"] < 0].copy()
    discretionary_categories = {"Shopping", "Dining", "Entertainment", "Transport"}
    spend = spend[spend["category"].isin(discretionary_categories)]

    early_totals, late_totals = [], []

    pay_dates = sorted(income["date"].tolist())
    for pay_date in pay_dates:
        month_end = (pay_date + pd.offsets.MonthEnd(0))
        early_mask = (spend["date"] >= pay_date) & (spend["date"] < pay_date + pd.Timedelta(days=early_window))
        late_mask = (spend["date"] >= pay_date + pd.Timedelta(days=late_window_start)) & (spend["date"] <= month_end)

        early_totals.append(abs(spend.loc[early_mask, "amount"].sum()))
        late_totals.append(abs(spend.loc[late_mask, "amount"].sum()))

    avg_early = sum(early_totals) / len(early_totals)
    avg_late = sum(late_totals) / len(late_totals)

    if avg_late == 0:
        ratio = float("inf") if avg_early > 0 else 1.0
    else:
        ratio = avg_early / avg_late

    detected = ratio >= 2.0  # early-cycle spend at least 2x late-cycle spend
    if ratio >= 4.0:
        confidence = "high"
    elif ratio >= 2.0:
        confidence = "medium"
    else:
        confidence = "low"

    evidence = (
        f"Average discretionary spend in the first {early_window} days after payday is "
        f"{avg_early:.2f}, vs. {avg_late:.2f} in the final days of the cycle "
        f"({ratio:.1f}x higher early on)."
    )

    return {
        "detected": detected,
        "confidence": confidence,
        "evidence": evidence,
        "raw_data": {"avg_early_spend": avg_early, "avg_late_spend": avg_late, "ratio": ratio},
    }


# ---------------------------------------------------------------------------
# 3. MENTAL ACCOUNTING
# ---------------------------------------------------------------------------
def detect_mental_accounting(df, windfall_multiplier=1.5, post_window_days=14):
    """
    Detects irregular, one-off income deposits ("windfalls" -- bonuses,
    refunds, gifts) that are larger and less regular than the user's typical
    salary pattern. Then checks whether discretionary spending spikes in the
    following window compared to the user's baseline discretionary rate --
    evidence that "windfall" money is mentally accounted for differently
    than regular income (treated as more spendable / less "real").
    """
    income = df[df["is_income"]].copy()
    if income.empty or len(income) < 2:
        return {"detected": False, "confidence": "n/a",
                "evidence": "Not enough income data to establish a baseline.", "raw_data": {}}

    # Establish "regular" income as the most common recurring amount.
    # A windfall is any income deposit that DEVIATES from this regular
    # amount beyond a tolerance -- it can be larger OR smaller than the
    # usual paycheck (a refund is often smaller than salary but is still
    # an irregular, one-off deposit psychologically treated as a "bonus").
    amount_counts = income["amount"].round(0).value_counts()
    regular_amount = amount_counts.idxmax()
    tolerance = 0.15  # +/- 15% of regular amount still counts as "regular" income
    lower_bound = regular_amount * (1 - tolerance)
    upper_bound = regular_amount * (1 + tolerance)
    windfalls = income[(income["amount"] < lower_bound) | (income["amount"] > upper_bound)]

    if windfalls.empty:
        return {"detected": False, "confidence": "n/a",
                "evidence": "No irregular windfall deposits detected.", "raw_data": {}}

    spend = df[df["amount"] < 0].copy()
    discretionary_categories = {"Shopping", "Dining", "Entertainment", "Transport"}
    disc_spend = spend[spend["category"].isin(discretionary_categories)]

    # Baseline: average discretionary spend per post_window_days-length window across the dataset
    total_days = (df["date"].max() - df["date"].min()).days or 1
    baseline_total = abs(disc_spend["amount"].sum())
    baseline_rate = baseline_total / total_days * post_window_days

    spike_ratios = []
    for _, w in windfalls.iterrows():
        window_mask = (disc_spend["date"] > w["date"]) & (disc_spend["date"] <= w["date"] + pd.Timedelta(days=post_window_days))
        window_spend = abs(disc_spend.loc[window_mask, "amount"].sum())
        ratio = window_spend / baseline_rate if baseline_rate > 0 else 0
        spike_ratios.append(ratio)

    avg_ratio = sum(spike_ratios) / len(spike_ratios)
    detected = avg_ratio >= 1.5

    if avg_ratio >= 2.5:
        confidence = "high"
    elif avg_ratio >= 1.5:
        confidence = "medium"
    else:
        confidence = "low"

    evidence = (
        f"Found {len(windfalls)} irregular windfall deposit(s) (e.g., refunds/bonuses) "
        f"averaging {windfalls['amount'].mean():.2f}, roughly {avg_ratio:.1f}x more discretionary "
        f"spending followed in the {post_window_days} days after vs. the normal baseline rate."
    )

    return {
        "detected": detected,
        "confidence": confidence,
        "evidence": evidence,
        "raw_data": {
            "windfall_count": len(windfalls),
            "avg_windfall_amount": windfalls["amount"].mean(),
            "spend_spike_ratio": avg_ratio,
        },
    }


def run_all_detectors(df):
    """Convenience wrapper: run all three detectors and return a combined dict."""
    return {
        "loss_aversion": detect_loss_aversion(df),
        "present_bias": detect_present_bias(df),
        "mental_accounting": detect_mental_accounting(df),
    }


if __name__ == "__main__":
    df = load_transactions("sample_transactions.csv")
    results = run_all_detectors(df)
    for bias_name, result in results.items():
        print(f"\n=== {bias_name} ===")
        print(f"Detected: {result['detected']} (confidence: {result['confidence']})")
        print(f"Evidence: {result['evidence']}")
