"""
Shared test fixtures for creditscorekit.
"""

import pytest
import polars as pl
import numpy as np


@pytest.fixture
def sample_credit_lazy() -> pl.LazyFrame:
    """
    Generate synthetic credit dataset as LazyFrame.
    """
    np.random.seed(42)
    n = 10_000

    age = np.random.normal(40, 12, n).astype(int).clip(18, 85)
    income = np.exp(np.random.normal(10.5, 0.8, n)).round(2)
    loan_amount = np.exp(np.random.normal(9.2, 0.9, n)).round(2)
    employment_years = np.random.randint(0, 40, n)
    num_defaults = np.random.poisson(0.3, n).clip(0, 5)

    education = np.random.choice(["primary", "secondary", "tertiary"], n, p=[0.3, 0.5, 0.2])
    purpose = np.random.choice(
        ["mortgage", "car", "personal", "business"], n, p=[0.4, 0.25, 0.25, 0.1]
    )

    logit = (
        -0.03 * age
        + 1.2e-6 * income
        - 0.9e-6 * loan_amount
        - 0.02 * employment_years
        + 0.4 * num_defaults
        - 2.5
    )
    prob = 1 / (1 + np.exp(-logit))
    target = np.random.binomial(1, prob, n)

    df = pl.DataFrame(
        {
            "age": age,
            "income": income,
            "loan_amount": loan_amount,
            "employment_years": employment_years,
            "num_defaults": num_defaults,
            "education": education,
            "purpose": purpose,
            "target": target,
        }
    )

    return df.lazy()


@pytest.fixture
def sample_bins(sample_credit_lazy) -> dict[str, pl.DataFrame]:
    """Pre-fitted bins dict using woebin() on sample_credit_lazy."""
    from creditscorekit.binning.woe_binning import woebin

    return woebin(sample_credit_lazy, y="target", bin_num_limit=6)
