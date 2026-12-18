"""Exploratory monthly local projections using external monetary shocks.

Requires numpy and pandas. Run python macro_iv.py using macro_monthly.csv.
Use --raw to rebuild with the authors' shocks_fed_jk_m.csv and FRED files
DGS1.csv, GS1.csv, INDPRO.csv, CPIAUCSL.csv and UNRATE.csv in that directory.
"""
import argparse
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "macro_monthly.csv"
HORIZONS = (0, 3, 6, 12)


def prepare(raw):
    def series(name):
        d = pd.read_csv(raw / f"{name}.csv", parse_dates=["observation_date"])
        return d.set_index("observation_date")[name].astype(float)

    dgs = series("DGS1").dropna()
    dgs.index = dgs.index.to_period("M")
    monthly = {"yield1_end": dgs.groupby(level=0).last()}
    for key, name in {
        "yield1_avg": "GS1", "industrial_production": "INDPRO",
        "cpi": "CPIAUCSL", "unemployment": "UNRATE",
    }.items():
        s = series(name)
        s.index = s.index.to_period("M")
        monthly[key] = s
    d = pd.DataFrame(monthly).loc["1989-06":"2025-01"]
    shocks = pd.read_csv(raw / "shocks_fed_jk_m.csv")
    shocks.index = pd.PeriodIndex.from_fields(year=shocks.year, month=shocks.month, freq="M")
    return d.join(shocks[["MP_pm", "CBI_pm", "MP_median", "CBI_median"]]).rename_axis("month")


def hac_fit(y, x, z, lag):
    """OLS or exactly identified IV with a Bartlett HAC covariance."""
    x, z, y = np.asarray(x), np.asarray(z), np.asarray(y)
    bread = np.linalg.inv(z.T @ x)
    b = bread @ z.T @ y
    g = z * (y - x @ b)[:, None]
    meat = g.T @ g
    for j in range(1, lag + 1):
        cross = g[j:].T @ g[:-j]
        meat += (1 - j / (lag + 1)) * (cross + cross.T)
    cov = bread @ meat @ bread.T * len(y) / (len(y) - x.shape[1])
    return b, np.sqrt(np.diag(cov))


def projections(d, rate, shock, *, end="2023-12", info=False, p=3):
    d = d.copy()
    d["dyield"] = d[rate].diff()
    d["output_level"] = 100 * np.log(d.industrial_production)
    d["output_growth"] = d.output_level.diff()
    d["inflation"] = 100 * np.log(d.cpi).diff()
    controls = []
    for col in ("dyield", "output_growth", "inflation", "unemployment"):
        for j in range(1, p + 1):
            name = f"{col}_lag{j}"
            d[name] = d[col].shift(j)
            controls.append(name)
    if info:
        controls.append("CBI_median" if shock == "MP_median" else "CBI_pm")
    out = []
    for h in HORIZONS:
        d["y"] = d.output_level.shift(-h) - d.output_level.shift(1)
        s = d.loc["1990-02":end, ["y", "dyield", shock, *controls]].dropna()
        x = np.column_stack([np.ones(len(s)), s[controls], s.dyield])
        z = np.column_stack([np.ones(len(s)), s[controls], s[shock]])
        a, sa = hac_fit(s.dyield, z, z, lag=6)
        bandwidth = max(6, h + 1)
        b, sb = hac_fit(s.y, x, x, lag=bandwidth)
        c, sc = hac_fit(s.y, x, z, lag=bandwidth)
        reduced, reduced_se = hac_fit(s.y, z, z, lag=bandwidth)
        ar_p_zero = erfc(abs(reduced[-1] / reduced_se[-1]) / sqrt(2))
        out.append({
            "h": h, "n": len(s), "first": a[-1], "first_t_sq": (a[-1] / sa[-1]) ** 2,
            "ols": b[-1], "ols_se": sb[-1], "iv": c[-1], "iv_se": sc[-1],
            "ar_p_zero": ar_p_zero,
        })
    return pd.DataFrame(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    args = p.parse_args()
    if args.raw:
        prepare(args.raw).to_csv(DATA)
    d = pd.read_csv(DATA, index_col="month")
    d.index = pd.PeriodIndex(d.index, freq="M")
    results = []
    for title, rate, shock, options in [
        ("End of month, PM shock", "yield1_end", "MP_pm", {}),
        ("Monthly average, PM shock", "yield1_avg", "MP_pm", {}),
        ("End of month, median shock", "yield1_end", "MP_median", {}),
        ("End of month, info shock control", "yield1_end", "MP_pm", {"info": True}),
        ("End of month, last outcomes 2019", "yield1_end", "MP_pm", {"end": "2018-12"}),
    ]:
        print(title)
        result = projections(d, rate, shock, **options)
        print(result.round(3).to_string(index=False))
        results.append(result.assign(model=title))
    pd.concat(results, ignore_index=True).to_csv(ROOT / "macro_results.csv", index=False)
