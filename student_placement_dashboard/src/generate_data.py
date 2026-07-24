"""
generate_data.py
----------------
Generates a synthetic student placement dataset when a real dataset
is not available. The synthetic logic encodes plausible real-world
correlations (higher CGPA, internships, and projects raise placement
odds; backlogs lower them) with added random noise so the classifier
has a genuine (not trivial) task to learn.

NOTE: This is synthetic data. It is useful for demonstrating the full
ML pipeline and dashboard end-to-end, but any accuracy numbers coming
out of a model trained on this data reflect the synthetic generator's
logic, not real hiring outcomes. Swap in a real dataset (same column
schema) for production use.
"""

import numpy as np
import pandas as pd
from pathlib import Path

RANDOM_SEED = 42
N_SAMPLES = 1200

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "placement_data.csv"


def generate_dataset(n_samples: int = N_SAMPLES, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    cgpa = np.round(rng.normal(7.2, 1.0, n_samples).clip(4.0, 10.0), 2)
    internships = rng.poisson(1.1, n_samples).clip(0, 5)
    projects = rng.poisson(2.2, n_samples).clip(0, 8)
    backlogs = rng.poisson(0.6, n_samples).clip(0, 6)
    communication_skill = np.round(rng.normal(6.5, 1.5, n_samples).clip(1, 10), 1)
    aptitude_score = np.round(rng.normal(65, 15, n_samples).clip(0, 100), 1)
    ssc_pct = np.round(rng.normal(75, 8, n_samples).clip(40, 100), 1)
    hsc_pct = np.round(rng.normal(72, 9, n_samples).clip(40, 100), 1)
    extra_curricular = rng.integers(0, 2, n_samples)  # 0/1
    branch = rng.choice(
        ["CSE", "IT", "ECE", "Mechanical", "Civil", "EEE"],
        size=n_samples,
        p=[0.30, 0.20, 0.20, 0.12, 0.08, 0.10],
    )

    # Latent "placement score" combining weighted factors + noise.
    branch_bonus = pd.Series(branch).map(
        {"CSE": 0.6, "IT": 0.5, "ECE": 0.2, "EEE": 0.15, "Mechanical": 0.0, "Civil": -0.1}
    ).to_numpy()

    latent_score = (
        0.55 * (cgpa - 7)
        + 0.40 * internships
        + 0.25 * projects
        - 0.70 * backlogs
        + 0.20 * (communication_skill - 6.5)
        + 0.02 * (aptitude_score - 65)
        + 0.01 * (ssc_pct - 75)
        + 0.01 * (hsc_pct - 72)
        + 0.30 * extra_curricular
        + branch_bonus
        + rng.normal(0, 1.1, n_samples)  # noise
    )

    # Convert latent score to probability via sigmoid, then sample outcome.
    prob = 1 / (1 + np.exp(-latent_score))
    placed = rng.binomial(1, prob)

    df = pd.DataFrame(
        {
            "CGPA": cgpa,
            "Internships": internships,
            "Projects": projects,
            "Backlogs": backlogs,
            "Communication_Skill": communication_skill,
            "Aptitude_Score": aptitude_score,
            "SSC_Percentage": ssc_pct,
            "HSC_Percentage": hsc_pct,
            "Extra_Curricular": extra_curricular,
            "Branch": branch,
            "Placed": placed,
        }
    )
    return df


def main():
    df = generate_dataset()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Generated {len(df)} rows -> {OUTPUT_PATH}")
    print(df["Placed"].value_counts(normalize=True).rename("proportion"))


if __name__ == "__main__":
    main()
