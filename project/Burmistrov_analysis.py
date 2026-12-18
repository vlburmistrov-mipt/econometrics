"""Reproduce the report from Burmistrov_data.csv (NumPy and pandas)."""
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).with_name("Burmistrov_data.csv")
Z_95 = 1.959963984540054


def design(regressors):
    return np.column_stack([np.ones(len(regressors)), regressors])


def fit(y, regressors, instruments=None):
    """OLS with HC3 or exactly identified IV with HC1."""
    y = np.asarray(y, dtype=float)
    x = design(regressors)
    z = x if instruments is None else design(instruments)
    bread = np.linalg.inv(z.T @ x)
    coefficients = bread @ z.T @ y
    residuals = y - x @ coefficients

    if instruments is None:
        leverage = np.sum((x @ bread) * x, axis=1)
        adjusted = residuals / (1 - leverage)
    else:
        adjusted = residuals * sqrt(len(y) / (len(y) - x.shape[1]))
    influence = (z @ bread.T) * adjusted[:, None]
    return coefficients, np.linalg.norm(influence, axis=0), residuals


def estimate(data, outcome, shock="policy_shock", controls=()):
    sample = data.dropna(subset=[outcome, "ois1_bp", shock, *controls])
    y = sample[outcome]
    ois = sample["ois1_bp"]
    regressors = sample[[*controls, "ois1_bp"]]
    instruments = sample[[*controls, shock]]

    first, first_se, first_residuals = fit(ois, instruments)
    ols, ols_se, _ = fit(y, regressors)
    iv, iv_se, _ = fit(y, regressors, instruments)
    augmented, augmented_se, _ = fit(
        y, np.column_stack([regressors, first_residuals])
    )
    margin = Z_95 * iv_se[-1]

    return {
        "n": len(sample),
        "first_t2": (first[-1] / first_se[-1]) ** 2,
        "ols": 10 * ols[-1],
        "ols_se": 10 * ols_se[-1],
        "iv": 10 * iv[-1],
        "iv_se": 10 * iv_se[-1],
        "ci_low": 10 * (iv[-1] - margin),
        "ci_high": 10 * (iv[-1] + margin),
        "endogeneity_p": erfc(abs(augmented[-1] / augmented_se[-1]) / sqrt(2)),
    }


def results(data):
    data = data.assign(spread_bp=data.yield10_bp - data.yield2_bp)
    maturities = pd.DataFrame({
        label: estimate(data, outcome)
        for label, outcome in (
            ("2 years", "yield2_bp"),
            ("10 years", "yield10_bp"),
            ("10y minus 2y", "spread_bp"),
        )
    }).T

    common = data.dropna(subset=["bs_shock"])
    robustness = pd.DataFrame({
        "Main": estimate(data, "spread_bp"),
        "Condition on prior-day spread": estimate(
            data, "spread_bp", controls=("prior_spread_bp",)
        ),
        "JK, common dates": estimate(common, "spread_bp"),
        "BS, common dates": estimate(common, "spread_bp", shock="bs_shock"),
    }).T
    return maturities, robustness


def premeeting_check(data):
    """Association between the prior-day spread and the announcement shock."""
    rows = {}
    for shock in ("policy_shock", "bs_shock"):
        sample = data.dropna(subset=[shock])
        # Standardize both variables so the slope is a correlation.
        observed = sample[[shock, "prior_spread_bp"]]
        standardized = (observed - observed.mean()) / observed.std()
        beta, se, _ = fit(standardized[shock], standardized[["prior_spread_bp"]])
        rows[shock] = {
            "n": len(sample), "corr": beta[1], "hc3_se": se[1],
            "p": erfc(abs(beta[1] / se[1]) / sqrt(2)),
        }
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    meetings = pd.read_csv(DATA, parse_dates=["event_time"])
    required = meetings.drop(columns=["bs_shock"])
    if meetings.event_time.duplicated().any() or required.isna().any().any():
        raise ValueError("Expected complete main data and unique meeting timestamps")
    maturities, robustness = results(meetings)
    print("Descriptive statistics (bp)")
    print(meetings[["ois1_bp", "yield2_bp", "yield10_bp"]]
          .agg(["mean", "std", "min", "max"]).T.round(2))
    print("\nBond yield response in bp per 10 bp OIS move")
    print(maturities.to_string(float_format=lambda value: f"{value:.5g}"))
    print("\nAssociation with the prior-day spread move")
    print(premeeting_check(meetings).to_string(float_format=lambda value: f"{value:.5g}"))
    print("\nSensitivity of the 10y minus 2y spread response")
    print(robustness[["n", "first_t2", "iv", "ci_low", "ci_high"]].round(2))
