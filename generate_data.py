
import numpy as np
import pandas as pd


def generate_credit_data(n=12000, random_state=42):
    rng = np.random.default_rng(random_state)

    age = rng.integers(21, 76, n)

    gender = rng.choice(
        ["Female", "Male", "Other"],
        n,
        p=[0.48, 0.49, 0.03]
    )

    race = rng.choice(
        ["Group A", "Group B", "Group C", "Group D"],
        n
    )

    annual_income = np.clip(
        rng.normal(65000, 22000, n),
        18000,
        200000
    )

    employment_years = np.clip(
        rng.gamma(2.5, 3.0, n),
        0,
        35
    )

    credit_history_months = rng.integers(6, 361, n)

    debt_to_income_ratio = rng.beta(2.3, 5.0, n)

    credit_utilization = rng.beta(2.1, 2.8, n)

    missed_payments_12m = np.clip(
        rng.poisson(1.2, n),
        0,
        12
    )

    previous_defaults = rng.binomial(
        1, 0.15, n
    )

    loan_amount = rng.uniform(
        3000, 50000, n
    )

    savings_balance = rng.lognormal(
        9.0, 0.9, n
    )

    loan_to_income_ratio = (
        loan_amount / annual_income
    )

    risk_score = (
        -3.5
        + 2.0 * debt_to_income_ratio
        + 2.0 * credit_utilization
        + 0.4 * missed_payments_12m
        + 1.4 * previous_defaults
        + 0.7 * loan_to_income_ratio
    )

    default_probability = (
        1 / (1 + np.exp(-risk_score))
    )

    default = rng.binomial(
        1, default_probability
    )

    data = pd.DataFrame({
        "application_id": range(1, n + 1),
        "age": age,
        "gender": gender,
        "race": race,
        "annual_income": annual_income.round(2),
        "employment_years": employment_years.round(2),
        "credit_history_months": credit_history_months,
        "debt_to_income_ratio": debt_to_income_ratio.round(4),
        "credit_utilization": credit_utilization.round(4),
        "missed_payments_12m": missed_payments_12m,
        "previous_defaults": previous_defaults,
        "loan_amount": loan_amount.round(2),
        "savings_balance": savings_balance.round(2),
        "default": default
    })

    return data


def main():
    data = generate_credit_data()

    data.to_csv(
        "credit_scoring_data.csv",
        index=False
    )

    print("Credit dataset generated successfully!")
    print("Total records:", len(data))
    print("\nDataset columns:")
    print(data.columns.tolist())

    print("\nDefault distribution:")
    print(data["default"].value_counts())

    print("\nSample records:")
    print(data.head())

    print("\nSaved: credit_scoring_data.csv")


if __name__ == "__main__":
    main()
