"""
NEO Data Quality Auditor - Demo Data Generator

Creates a realistic CSV with intentional quality issues:
- Missing values in various columns
- Duplicate rows
- Outliers in numeric columns
- Format violations (emails, phone numbers, dates)
- Demographic bias in outcomes
- Mixed data types
- Skewed distributions
"""

import os
import numpy as np
import pandas as pd

from config import DEMO_DATA_PATH

np.random.seed(42)


def generate_demo_data(
    n_rows: int = 1000,
    output_path: str = DEMO_DATA_PATH,
) -> str:
    """Generate a demo CSV with intentional quality issues.

    Args:
        n_rows: Number of rows to generate.
        output_path: Path to save the CSV.

    Returns:
        Path to the generated CSV file.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # ── Basic clean columns ──
    data = {
        "employee_id": [f"EMP{i:04d}" for i in range(n_rows)],
        "first_name": np.random.choice(
            ["Alice", "Bob", "Charlie", "Diana", "Eve", "Frank", "Grace",
             "Henry", "Iris", "Jack", "Karen", "Leo", "Maria", "Noah",
             "Olivia", "Paul", "Quinn", "Rachel", "Sam", "Tina"],
            n_rows
        ),
        "last_name": np.random.choice(
            ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia",
             "Miller", "Davis", "Rodriguez", "Martinez", "Henderson",
             "Lee", "Kim", "Chen", "Patel", "Nguyen", "Wilson", "Taylor"],
            n_rows
        ),
        "age": np.random.randint(22, 65, n_rows).astype(float),
        "department": np.random.choice(
            ["Engineering", "Sales", "Marketing", "HR", "Finance", "IT",
             "Operations", "Legal", "Product", "Support"],
            n_rows,
            p=[0.20, 0.15, 0.12, 0.08, 0.10, 0.12, 0.08, 0.05, 0.05, 0.05],
        ),
        "salary": np.random.normal(75000, 20000, n_rows).round(2),
        "years_experience": np.random.exponential(8, n_rows).round(1),
        "email": [f"{name.lower()}.{i}@company.com"
                  for i, name in enumerate(
                      np.random.choice(
                          ["alice", "bob", "charlie", "diana", "eve"],
                          n_rows
                      )
                  )],
        "phone": [f"+1-555-{np.random.randint(1000,9999)}"
                  for _ in range(n_rows)],
        "date_joined": pd.date_range("2015-01-01", periods=n_rows, freq="D")
                       .strftime("%Y-%m-%d"),
        "performance_score": np.random.randint(1, 6, n_rows),
        "satisfaction_score": np.random.randint(1, 11, n_rows).astype(float),
        "gender": np.random.choice(["Male", "Female", "Non-Binary"], n_rows,
                                   p=[0.48, 0.48, 0.04]),
        "ethnicity": np.random.choice(
            ["White", "Asian", "Hispanic", "Black", "Other"],
            n_rows, p=[0.55, 0.20, 0.12, 0.08, 0.05]
        ),
        "promoted": np.zeros(n_rows, dtype=int),
        "satisfaction_note": ["" for _ in range(n_rows)],
    }

    df = pd.DataFrame(data)

    # ── Introduce intentional quality issues ──

    # 1. Missing values (15% in age, 10% in salary, 5% in phone, 20% in satisfaction_note)
    missing_age_idx = np.random.choice(n_rows, int(n_rows * 0.15), replace=False)
    df.loc[missing_age_idx, "age"] = np.nan

    missing_salary_idx = np.random.choice(n_rows, int(n_rows * 0.10), replace=False)
    df.loc[missing_salary_idx, "salary"] = np.nan

    missing_phone_idx = np.random.choice(n_rows, int(n_rows * 0.05), replace=False)
    df.loc[missing_phone_idx, "phone"] = np.nan

    missing_note_idx = np.random.choice(n_rows, int(n_rows * 0.20), replace=False)
    df.loc[missing_note_idx, "satisfaction_note"] = np.nan

    # 2. Duplicate rows (3% duplicated)
    dup_count = int(n_rows * 0.03)
    dup_idx = np.random.choice(n_rows, dup_count, replace=False)
    dup_rows = df.iloc[dup_idx].copy()
    df = pd.concat([df, dup_rows], ignore_index=True)

    # 3. Outliers in salary (a few very high values)
    outlier_idx = np.random.choice(len(df), 10, replace=False)
    df.loc[outlier_idx, "salary"] = np.random.uniform(250000, 500000, 10)

    # 4. Outliers in years_experience (a few impossible values)
    outlier_exp_idx = np.random.choice(len(df), 5, replace=False)
    df.loc[outlier_exp_idx, "years_experience"] = np.random.uniform(40, 60, 5)

    # 5. Format violations in email
    bad_email_idx = np.random.choice(len(df), 8, replace=False)
    df.loc[bad_email_idx, "email"] = [
        "not-an-email", "missing@domain", "@nouser.com",
        "spaces in@email.com", "no.tld@invalid",
        "user@", "@.com", "plainaddress",
    ]

    # 6. Format violations in phone (mixed formats)
    bad_phone_idx = np.random.choice(len(df), 6, replace=False)
    df.loc[bad_phone_idx, "phone"] = [
        "12345", "phone-number", "555-123-4567 ext 2",
        "(555) 123-4567", "+1 555 123 4567", "123.456.7890",
    ]

    # 7. Format violations in dates (different date formats)
    bad_date_idx = np.random.choice(len(df), 5, replace=False)
    df.loc[bad_date_idx, "date_joined"] = [
        "01/15/2020", "March 3, 2021", "2020/12/01",
        "15-01-2022", "01.01.2023",
    ]

    # 8. Mixed data types (introduce strings into age)
    # Convert age to object first to allow mixed types
    df["age"] = df["age"].astype(object)
    mixed_type_idx = np.random.choice(len(df), 3, replace=False)
    df.loc[mixed_type_idx, "age"] = ["twenty-five", "thirty", "forty-two"]

    # 9. Missing gender/ethnicity (NA values)
    missing_gender_idx = np.random.choice(len(df), int(len(df) * 0.02), replace=False)
    df.loc[missing_gender_idx, "gender"] = None
    missing_ethnicity_idx = np.random.choice(len(df), int(len(df) * 0.03), replace=False)
    df.loc[missing_ethnicity_idx, "ethnicity"] = None

    # 10. Demographic bias in promotions
    # Women and minorities have lower promotion rates
    for i in df.index:
        gender = df.loc[i, "gender"]
        ethnicity = df.loc[i, "ethnicity"]
        score = df.loc[i, "performance_score"]

        base_prob = 0.15  # base promotion probability

        # Male advantage
        if gender == "Male":
            base_prob += 0.10
        elif gender == "Female":
            base_prob -= 0.05

        # Ethnicity advantage (White favored)
        if ethnicity == "White":
            base_prob += 0.05
        elif ethnicity in ["Black", "Hispanic"]:
            base_prob -= 0.05

        # Performance score boost
        base_prob += (score - 3) * 0.05

        # Clamp and assign
        base_prob = max(0.0, min(1.0, base_prob))
        df.loc[i, "promoted"] = 1 if np.random.random() < base_prob else 0

    # 11. Skewed satisfaction_score (right-skewed)
    df["satisfaction_score"] = np.random.beta(2, 5, len(df)) * 10
    df["satisfaction_score"] = df["satisfaction_score"].round(1)

    # 12. Negative values in years_experience (a few)
    neg_exp_idx = np.random.choice(len(df), 3, replace=False)
    df.loc[neg_exp_idx, "years_experience"] = [-5, -2, -1]

    # Save
    df.to_csv(output_path, index=False)

    return output_path


if __name__ == "__main__":
    path = generate_demo_data()
    print(f"Demo data generated at: {path}")
    df = pd.read_csv(path)
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    print(f"\nDuplicate rows: {df.duplicated().sum()}")
    print(f"\nPromotion rate by gender:\n{df.groupby('gender')['promoted'].mean()}")
    print(f"\nPromotion rate by ethnicity:\n{df.groupby('ethnicity')['promoted'].mean()}")