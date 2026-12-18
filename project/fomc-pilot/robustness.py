"""Sensitivity of the intraday IV and paired out-of-sample NLP comparisons."""
from pathlib import Path

import numpy as np
import pandas as pd

from event_iv import estimate

ROOT = Path(__file__).resolve().parent


def iv_checks(data):
    main = estimate(data, "MP_pm")
    rows = [{"sample": "all", **main}]
    for year in sorted(data.date.dt.year.unique()):
        retained = data.loc[data.date.dt.year != year]
        rows.append({"sample": f"without {year}", **estimate(retained, "MP_pm")})
    for n in (1, 3, 5):
        largest = data.MP_pm.abs().nlargest(n).index
        rows.append({"sample": f"without {n} largest absolute policy shocks",
                     **estimate(data.drop(index=largest), "MP_pm")})
    return pd.DataFrame(rows)


def block_bootstrap(difference, *, length, draws=10000):
    """Descriptive percentile interval for the mean paired loss difference."""
    rng = np.random.default_rng(42)
    n = len(difference)
    starts = rng.integers(0, n, size=(draws, (n + length - 1) // length))
    samples = (starts[..., None] + np.arange(length)) % n
    means = difference[samples.reshape(draws, -1)[:, :n]].mean(axis=1)
    return np.quantile(means, [0.025, 0.975])


def nlp_checks(data, last_iv_date):
    rows = []
    samples = {
        "all": data,
        "overlap with IV dates by period": data.loc[data.date <= last_iv_date],
        "target rate unchanged": data.loc[data.rate_change_bp == 0],
    }
    for label, sample in samples.items():
        base = (sample.yield2_bp - sample.MP1_MP2).abs().to_numpy()
        for model in ("MP1_MP2_dictionary", "MP1_MP2_tfidf"):
            errors = (sample.yield2_bp - sample[model]).abs().to_numpy()
            delta = errors - base
            low, high = block_bootstrap(delta, length=4)
            rows.append({
                "sample": label, "model": model, "n": len(delta),
                "baseline_mae": base.mean(), "model_mae": errors.mean(),
                "mae_difference": delta.mean(), "ci_low": low, "ci_high": high,
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    iv_data = pd.read_csv(ROOT / "event_iv_data.csv", parse_dates=["date"])
    text_data = pd.read_csv(ROOT / "holdout_predictions.csv", parse_dates=["date"])
    iv = iv_checks(iv_data)
    text = nlp_checks(text_data, iv_data.date.max())
    iv.to_csv(ROOT / "iv_sensitivity.csv", index=False)
    text.to_csv(ROOT / "nlp_sensitivity.csv", index=False)
    print(iv[["sample", "n", "first_t_sq", "ols", "iv", "iv_se"]].round(3).to_string(index=False))
    print(text.round(3).to_string(index=False))
