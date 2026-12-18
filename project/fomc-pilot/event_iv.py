"""Intraday IV estimates of yield-curve transmission around FOMC statements.

Run on event_iv_data.csv, or supply --raw with USMPD.xlsx and the authors'
shocks_fed_jk_t.csv to rebuild all matched events.
"""
import argparse
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from pilot import fit, read_market

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "event_iv_data.csv"


def prepare(raw):
    market = read_market(raw / "USMPD.xlsx")
    market = market.loc[
        (market.Unscheduled == 0) & market.date.between("2011-01-01", "2024-01-31")
    ].dropna(subset=["OIS1Y", "UST2Y"])
    shocks = pd.read_csv(raw / "shocks_fed_jk_t.csv", parse_dates=["start"])
    shocks = shocks[shocks.start.dt.year >= 2011]
    d = market.merge(shocks, left_on="event_time", right_on="start", validate="one_to_one")
    if len(d) != len(market):
        raise ValueError(f"{len(market) - len(d)} market timestamps lack shock observations")
    return d[["date", "event_time", "SEP", "OIS1Y", "UST2Y", "MP_pm", "CBI_pm",
              "MP_median", "CBI_median"]].rename(columns={"OIS1Y": "ois1_bp", "UST2Y": "yield2_bp"})


def estimate(d, shock, *, controls=()):
    d = d.dropna(subset=["ois1_bp", "yield2_bp", shock, *controls])
    y = d.yield2_bp.to_numpy()
    x = d[[*controls, "ois1_bp"]].to_numpy()
    z = d[[*controls, shock]].to_numpy()
    a, sa = fit(d.ois1_bp, z)
    b, sb = fit(y, x)
    c, sc = fit(y, x, z)
    first_resid = d.ois1_bp - (a[0] + z @ a[1:])
    u, su = fit(y, np.column_stack([x, first_resid]))
    # Control-function test of endogeneity, conditional on instrument validity.
    dwh = erfc(abs(u[-1] / su[-1]) / sqrt(2))
    reduced, rs = fit(y, z)
    ar = erfc(abs(reduced[-1] / rs[-1]) / sqrt(2))
    return {
        "n": len(d), "first_t_sq": (a[-1] / sa[-1]) ** 2,
        "ols": b[-1], "ols_se": sb[-1], "iv": c[-1], "iv_se": sc[-1],
        "dwh_p": dwh, "ar_p_zero": ar,
    }


def run(d):
    rows = []
    for label, sample, shock, controls in [
        ("Main", d, "MP_pm", ()),
        ("With information shock", d, "MP_pm", ("CBI_pm",)),
        ("Median sign-restricted shock", d, "MP_median", ()),
        ("Planned meetings from 2016", d[d.date.dt.year >= 2016], "MP_pm", ()),
        ("Before 2020", d[d.date.dt.year < 2020], "MP_pm", ()),
    ]:
        rows.append({"model": label, **estimate(sample, shock, controls=controls)})
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "event_iv_results.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    args = p.parse_args()
    if args.raw:
        prepare(args.raw).to_csv(DATA, index=False)
    run(pd.read_csv(DATA, parse_dates=["date"]))
