"""
generate_synthetic_data.py

Generates a realistic 6-month synthetic transaction history for ONE fake user,
with three behavioral biases deliberately encoded so we can verify our
detection rules actually catch them:

  1. Loss Aversion    -> an unused gym subscription that's never cancelled
  2. Present Bias      -> heavy discretionary spending right after payday,
                          tightening before the next paycheck
  3. Mental Accounting -> a tax refund windfall triggers a discretionary
                          spending spike relative to normal salary income

Run this file directly to produce sample_transactions.csv
"""

import random
import csv
from datetime import date, timedelta

random.seed(42)  # reproducible fake data

START_DATE = date(2025, 1, 1)
NUM_MONTHS = 6
MONTHLY_SALARY = 2200.00

MERCHANT_CATEGORIES = {
    "Whole Foods":       "Groceries",
    "Mercadona":         "Groceries",
    "Netflix":           "Entertainment",
    "Spotify":           "Entertainment",
    "PlanetFitness Gym": "Subscription",
    "Uber":              "Transport",
    "Renfe":             "Transport",
    "Zara":              "Shopping",
    "H&M":               "Shopping",
    "Starbucks":         "Dining",
    "Local Cafe":        "Dining",
    "Restaurant XYZ":    "Dining",
    "Amazon":            "Shopping",
    "Electric Company":  "Utilities",
    "Phone Plan Co":     "Utilities",
    "Rent Payment":      "Housing",
    "Employer Payroll":  "Income",
    "Tax Refund":        "Income",
}

DISCRETIONARY_MERCHANTS = ["Zara", "H&M", "Starbucks", "Local Cafe",
                            "Restaurant XYZ", "Amazon", "Uber"]


def add_transaction(rows, txn_date, merchant, amount, category=None):
    """amount should be negative for spending, positive for income."""
    rows.append({
        "date": txn_date.isoformat(),
        "merchant": merchant,
        "amount": round(amount, 2),
        "category": category or MERCHANT_CATEGORIES.get(merchant, "Other"),
    })


def generate():
    rows = []
    current = START_DATE

    for month_index in range(NUM_MONTHS):
        # --- Fixed monthly bills (same day, same amount every month) ---
        paycheck_date = current.replace(day=1)
        add_transaction(rows, paycheck_date, "Employer Payroll", MONTHLY_SALARY)

        add_transaction(rows, current.replace(day=2), "Rent Payment", -900.00)
        add_transaction(rows, current.replace(day=3), "Electric Company", -45.00 + random.uniform(-5, 5))
        add_transaction(rows, current.replace(day=3), "Phone Plan Co", -25.00)

        # --- BIAS #1: Loss Aversion -----------------------------------
        # Gym membership charged every month, but user never uses it
        # (no related "gym visit" transactions ever appear) and never cancels
        # even though the price crept up in month 4.
        gym_price = -30.00 if month_index < 4 else -35.00
        add_transaction(rows, current.replace(day=5), "PlanetFitness Gym", gym_price)

        # Streaming subs, used normally (kept for realism, not a bias signal)
        add_transaction(rows, current.replace(day=6), "Netflix", -13.99)
        add_transaction(rows, current.replace(day=6), "Spotify", -9.99)

        # --- BIAS #2: Present Bias --------------------------------------
        # Days 1-7 after payday: frequent discretionary splurges.
        # Days 20-28: spending tightens sharply (barely any discretionary txns).
        for day_offset in range(1, 8):
            if random.random() < 0.7:  # high chance of spending right after payday
                merchant = random.choice(DISCRETIONARY_MERCHANTS)
                amt = -round(random.uniform(15, 80), 2)
                add_transaction(rows, current.replace(day=min(day_offset + 3, 28)), merchant, amt)

        for day_offset in range(20, 28):
            if random.random() < 0.15:  # much lower chance late in the cycle
                merchant = random.choice(DISCRETIONARY_MERCHANTS)
                amt = -round(random.uniform(10, 30), 2)
                add_transaction(rows, current.replace(day=min(day_offset, 28)), merchant, amt)

        # Groceries spread more evenly across the month (not a bias signal)
        for day in [8, 15, 22]:
            add_transaction(rows, current.replace(day=day), random.choice(["Whole Foods", "Mercadona"]),
                             -round(random.uniform(40, 70), 2))

        # --- BIAS #3: Mental Accounting ----------------------------------
        # A one-off tax refund "windfall" arrives in month 3, and the user's
        # discretionary spending spikes hard in the two weeks after,
        # despite treating regular salary far more conservatively.
        if month_index == 2:
            add_transaction(rows, current.replace(day=10), "Tax Refund", 650.00)
            for day_offset in range(11, 20):
                if random.random() < 0.6:
                    merchant = random.choice(DISCRETIONARY_MERCHANTS)
                    amt = -round(random.uniform(40, 150), 2)  # bigger than usual splurges
                    add_transaction(rows, current.replace(day=min(day_offset, 28)), merchant, amt)

        # advance to next month
        if current.month == 12:
            current = current.replace(year=current.year + 1, month=1)
        else:
            current = current.replace(month=current.month + 1)

    rows.sort(key=lambda r: r["date"])
    return rows


def write_csv(rows, path="sample_transactions.csv"):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["date", "merchant", "amount", "category"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} transactions to {path}")


if __name__ == "__main__":
    txns = generate()
    write_csv(txns)
