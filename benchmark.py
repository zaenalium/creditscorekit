#!/usr/bin/env python3
"""
Benchmark script for creditscorekit performance across different dataset sizes.
"""

import time
import os
import tempfile
import polars as pl
import numpy as np
from sklearn.linear_model import LogisticRegression

from creditscorekit import (
    ensure_lazyframe,
    impute_missing,
    cap_outliers,
    woebin,
    woebin_ply,
    WOETransformer,
    iv_filter,
    scorecard,
    scorecard_ply,
    perf_eva,
)


def generate_dataset(rows: int) -> pl.LazyFrame:
    """Generate synthetic credit dataset with given number of rows."""
    np.random.seed(42)
    n = rows

    age = np.random.normal(40, 12, n).astype(int).clip(18, 85)
    income = np.exp(np.random.normal(10.5, 0.8, n)).round(2)
    loan_amount = np.exp(np.random.normal(9.2, 0.9, n)).round(2)
    employment_years = np.random.randint(0, 40, n)
    num_defaults = np.random.poisson(0.3, n).clip(0, 5)
    debt_ratio = np.random.beta(2, 5, n).round(4)
    revolving_util = np.random.beta(2, 3, n).round(4)
    past_due_30 = np.random.poisson(0.15, n).clip(0, 8)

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
        + 0.8 * debt_ratio
        + 0.6 * revolving_util
        + 0.3 * past_due_30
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
            "debt_ratio": debt_ratio,
            "revolving_util": revolving_util,
            "past_due_30": past_due_30,
            "education": education,
            "purpose": purpose,
            "target": target,
        }
    )

    return df.lazy()


def run_benchmark(name: str, rows: int) -> dict:
    """Run full benchmark pipeline for given dataset size."""
    print(f"\n{'=' * 60}")
    print(f"Running benchmark: {name} ({rows:,} rows)")
    print("=" * 60)

    # 1. Generate dataset
    start = time.perf_counter()
    df = generate_dataset(rows)
    df_size = df.select(pl.all()).collect().estimated_size(unit="mb")
    gen_time = time.perf_counter() - start
    print(f"✅ Dataset generated: {df_size:.2f} MB in {gen_time:.2f}s")

    results = {
        "name": name,
        "rows": rows,
        "size_mb": round(df_size, 2),
        "generate_s": round(gen_time, 2),
    }

    # 2. Impute missing
    start = time.perf_counter()
    df_imputed = impute_missing(df)
    df_imputed.collect()
    impute_time = time.perf_counter() - start
    results["impute_missing_s"] = round(impute_time, 2)
    print(f"✅ Missing imputation: {impute_time:.2f}s")

    # 3. Cap outliers
    start = time.perf_counter()
    df_clean = cap_outliers(df_imputed)
    df_clean.collect()
    outlier_time = time.perf_counter() - start
    results["cap_outliers_s"] = round(outlier_time, 2)
    print(f"✅ Outlier capping: {outlier_time:.2f}s")

    # 4. WOE Binning
    start = time.perf_counter()
    bins = woebin(df_clean, y="target")
    bin_time = time.perf_counter() - start
    results["woebin_s"] = round(bin_time, 2)
    print(f"✅ WOE Binning: {bin_time:.2f}s")

    # 5. WOE Transform
    start = time.perf_counter()
    df_woe = woebin_ply(df_clean, bins)
    df_woe.collect()
    woe_ply_time = time.perf_counter() - start
    results["woebin_ply_s"] = round(woe_ply_time, 2)
    print(f"✅ WOE Apply: {woe_ply_time:.2f}s")

    # 6. IV Filter
    start = time.perf_counter()
    selected = iv_filter(bins)
    iv_time = time.perf_counter() - start
    results["iv_filter_s"] = round(iv_time, 4)
    print(f"✅ IV Filter: {iv_time:.4f}s")

    # 7. Train Logistic Regression
    start = time.perf_counter()
    X = df_woe.select(selected).collect().to_numpy()
    y = df_woe.select("target").collect().to_numpy().ravel()
    lr = LogisticRegression(max_iter=200)
    lr.fit(X, y)
    lr.feature_names_in_ = selected
    lr_time = time.perf_counter() - start
    results["logistic_regression_s"] = round(lr_time, 2)
    print(f"✅ Logistic Regression: {lr_time:.2f}s")

    # 8. Build Scorecard
    start = time.perf_counter()
    card = scorecard(bins, lr)
    card_time = time.perf_counter() - start
    results["scorecard_build_s"] = round(card_time, 4)
    print(f"✅ Scorecard build: {card_time:.4f}s")

    # 9. Apply Scorecard
    start = time.perf_counter()
    scores = scorecard_ply(df_clean, card)
    scores.collect()
    apply_time = time.perf_counter() - start
    results["scorecard_apply_s"] = round(apply_time, 2)
    print(f"✅ Scorecard apply: {apply_time:.2f}s")

    # Total time
    total_time = sum(v for k, v in results.items() if k.endswith("_s") and k != "generate_s")
    results["total_pipeline_s"] = round(total_time, 2)
    print(f"\n📊 Total pipeline time: {total_time:.2f}s")

    return results


if __name__ == "__main__":
    benchmarks = [
        ("10MB", 100_000),
        ("50MB", 500_000),
        ("100MB", 1_000_000),
        ("500MB", 5_000_000),
    ]

    all_results = []
    for name, rows in benchmarks:
        res = run_benchmark(name, rows)
        all_results.append(res)

    print("\n" + "=" * 80)
    print("BENCHMARK RESULTS SUMMARY")
    print("=" * 80)
    cols = ["name", "rows", "size_mb", "total_pipeline_s", "woebin_s", "scorecard_apply_s"]
    header = " | ".join(f"{c:<20}" for c in cols)
    print(header)
    print("-" * 80)
    for res in all_results:
        line = " | ".join(f"{str(res[c]):<20}" for c in cols)
        print(line)

    pl.DataFrame(all_results).write_csv("benchmark_results.csv")
    print(f"\n✅ Full results saved to benchmark_results.csv")
