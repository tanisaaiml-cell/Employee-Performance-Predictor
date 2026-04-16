import numpy as np
import pandas as pd
from pathlib import Path


def generate_employee_dataset(n_samples: int = 1000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    departments = ["Sales", "HR", "Engineering", "Finance", "Marketing", "Operations"]
    education_levels = ["High School", "Bachelor", "Master", "PhD"]

    df = pd.DataFrame({
        "age": rng.integers(21, 60, size=n_samples),
        "experience_years": rng.integers(0, 35, size=n_samples),
        "department": rng.choice(departments, size=n_samples, p=[0.18, 0.12, 0.28, 0.14, 0.14, 0.14]),
        "education_level": rng.choice(education_levels, size=n_samples, p=[0.12, 0.50, 0.30, 0.08]),
        "salary": rng.integers(25000, 150000, size=n_samples),
        "training_hours": rng.integers(0, 120, size=n_samples),
        "projects_completed": rng.integers(0, 20, size=n_samples),
        "attendance_rate": rng.integers(55, 101, size=n_samples),
        "overtime_hours": rng.integers(0, 60, size=n_samples),
        "job_satisfaction": rng.integers(1, 11, size=n_samples),
        "work_life_balance": rng.integers(1, 11, size=n_samples),
        "last_promotion_years": rng.integers(0, 11, size=n_samples),
    })

    education_score_map = {
        "High School": 4,
        "Bachelor": 6,
        "Master": 8,
        "PhD": 9,
    }

    dept_bonus = {
        "Engineering": 3,
        "Finance": 2,
        "Sales": 1,
        "Marketing": 1,
        "Operations": 1,
        "HR": 0,
    }

    score = (
        0.10 * df["experience_years"]
        + 0.00006 * df["salary"]
        + 0.05 * df["training_hours"]
        + 0.45 * df["projects_completed"]
        + 0.08 * df["attendance_rate"]
        + 0.80 * df["job_satisfaction"]
        + 0.65 * df["work_life_balance"]
        - 0.08 * df["overtime_hours"]
        - 0.35 * df["last_promotion_years"]
        + df["education_level"].map(education_score_map)
        + df["department"].map(dept_bonus)
        + rng.normal(0, 2.0, size=n_samples)
    )

    df["performance_score"] = score.round(2)
    threshold = df["performance_score"].quantile(0.60)
    df["performance_label"] = (df["performance_score"] >= threshold).astype(int)

    return df


def save_dataset(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
