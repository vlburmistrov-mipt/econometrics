"""FOMC pilot. Requires numpy and pandas.

Run on the included CSV: python pilot.py
To reconstruct the CSV: python pilot.py --raw /path/to/inputs
Inputs: USMPD.xlsx, DFEDTARU.csv, DFEDTARL.csv and statements/YYYYMMDD.html.
"""
import argparse
from html import unescape
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
HAWKISH = (
    r"\binflation (?:remains?|is|has been|has moved up and remains) (?:somewhat )?elevated\b",
    r"\bupside risks to inflation\b",
    r"\bupward pressure on inflation\b",
    r"\b(?:further|additional|appropriate) (?:policy )?firming\b",
    r"\bongoing increases\b",
    r"\bgreater confidence that inflation is moving sustainably\b",
)
DOVISH = (
    r"\binflation has (?:eased|declined|moderated)\b",
    r"\b(?:further|modest further) progress toward .*?inflation objective\b",
    r"\bdownside risks to employment\b",
    r"\brisks to employment have (?:risen|increased)\b",
    r"\bjob gains have slowed\b",
)
END_OF_STATEMENT = re.compile(
    r"^(?:voting for |for media inquiries|implementation note issued)", re.I
)
BODY = '<div class="col-xs-12 col-sm-8 col-md-8">'
DATE_FMT = '%Y%m%d'


def read_market(path):
    with ZipFile(path) as book:
        sheet = ElementTree.fromstring(book.read("xl/worksheets/sheet2.xml"))
    rows = []
    for row in sheet.findall(".//{*}row"):
        rows.append({
            re.sub(r"\d+", "", cell.attrib["r"]): "".join(cell.itertext())
            for cell in row
        })
    df = pd.DataFrame(rows[1:]).rename(columns=rows[0])
    df["date"] = pd.to_datetime(pd.to_numeric(df["Date"]), unit="D", origin="1899-12-30")
    df["event_time"] = pd.to_datetime(
        pd.to_numeric(df["date_time"]), unit="D", origin="1899-12-30"
    ).dt.round("min")
    df = df[["date", "event_time", "Unscheduled", "SEP", "MP1", "MP2", "OIS1Y", "UST2Y", "UST10Y"]].copy()
    for col in df.columns[2:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["MP1", "MP2", "OIS1Y", "UST2Y", "UST10Y"]:
        df[col] *= 100  # Percent points to basis points.
    return df


def read_target(raw):
    rates = [
        pd.read_csv(raw / f"{col}.csv", parse_dates=["observation_date"])
        .set_index("observation_date")[col]
        for col in ("DFEDTARL", "DFEDTARU")
    ]
    return pd.concat(rates, axis=1).mean(axis=1, skipna=False).sort_index()


def score_statement(path):
    html = path.read_text()
    _, marker, end = html.partition(BODY)
    if not marker:
        raise ValueError(f"Statement body missing in {path.name}")
    paragraphs = []
    for p in re.findall(r"<p(?:\s[^>]*)?>(.*?)</p>", end, flags=re.S | re.I):
        p = " ".join(unescape(re.sub(r"<[^>]+>", "", p)).split())
        if END_OF_STATEMENT.search(p):
            break
        if not p.startswith('The Federal Open Market Committee approved the following statement for release'):
            paragraphs.append(p)
    else:
        raise ValueError(f"Statement end missing in {path.name}")
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", " ".join(paragraphs))
    retained = [
        s for s in sentences
        if not re.search(r"\b(?:decided to|agreed to)\b.*?\btarget range\b", s, re.I)
    ]
    counts = [
        sum(any(re.search(pattern, s, re.I) for pattern in patterns) for s in retained)
        for patterns in (HAWKISH, DOVISH)
    ]
    if len(retained) < 3 or len(retained) > 30:
        raise ValueError(f"Unexpected sentence count {len(retained)} in {path.name}")
    return counts[0], counts[1], len(retained)


def target_change(date, rates):
    before = rates.asof(date - pd.Timedelta(days=1))
    after = rates.asof(date + pd.Timedelta(days=1))
    if pd.isna(before) or pd.isna(after) or rates.index.max() < date + pd.Timedelta(days=1):
        raise ValueError(f"Missing target data around {date.date()}")
    return round(100 * (after - before), 8)


def prepare(raw):
    markets = read_market(raw / "USMPD.xlsx")
    rates = read_target(raw)
    rows = []
    for event in markets.loc[(markets.Unscheduled == 0) & (markets.date.dt.year >= 2021)].itertuples():
        date = event.date
        path = raw / "statements" / f"{date:{DATE_FMT}}.html"
        if not path.exists():
            raise FileNotFoundError(path)
        hawkish, dovish, sentences = score_statement(path)
        rows.append({
            "date": date, "mp1_bp": event.MP1, "mp2_bp": event.MP2,
            "yield2_bp": event.UST2Y, "yield10_bp": event.UST10Y, "sep": int(event.SEP),
            "rate_change_bp": target_change(date, rates),
            "hawkish": hawkish, "dovish": dovish, "sentences": sentences,
            "tone": (hawkish - dovish) / sentences,
            "statement_url": f"https://www.federalreserve.gov/newsevents/pressreleases/monetary{date:{DATE_FMT}}a.htm",
        })
    df = pd.DataFrame(rows).sort_values("date")
    if df.date.duplicated().any():
        raise ValueError("Duplicate meetings")
    df["tone_change"] = df.tone.diff()
    return df


def fit(y, regressors, instruments=None):
    """OLS with HC3 or exactly identified 2SLS with HC1."""
    y = np.asarray(y, dtype=float)
    x = np.column_stack([np.ones(len(y)), np.asarray(regressors, dtype=float)])
    z = x if instruments is None else np.column_stack([np.ones(len(y)), instruments])
    bread = np.linalg.inv(z.T @ x)
    beta = bread @ z.T @ y
    errors = y - x @ beta
    if instruments is None:
        leverage = np.einsum("ij,jk,ik->i", x, bread, x)
        errors = errors / (1 - leverage)
    else:
        errors = errors * np.sqrt(len(y) / (len(y) - x.shape[1]))
    scores = z * errors[:, None]
    se = np.sqrt(np.diag(bread @ scores.T @ scores @ bread.T))
    return beta, se


def text_results(d, label):
    y = d.yield2_bp
    b, se = fit(y, d[["mp1_bp", "tone_change"]])
    print(f"{label}: n={len(d)}; MP1={b[1]:.3f} (SE {se[1]:.3f}); Δtone×0.1={b[2]/10:.3f} bp (SE {se[2]/10:.3f})")


def rate_results(df):
    d = df.dropna(subset=["mp1_bp", "yield2_bp", "rate_change_bp"])
    y, x, z = d.yield2_bp, d.rate_change_bp, d.mp1_bp
    print(f"Rate analysis: {d.date.min().date()} – {d.date.max().date()}, n={len(d)}")
    a, sa = fit(x, z)
    b, sb = fit(y, x)
    c, sc = fit(y, x, z)
    classic_r2 = np.corrcoef(x, z)[0, 1] ** 2
    print(f"First stage: slope={a[1]:.3f}, HC3 SE={sa[1]:.3f}, robust t²={(a[1]/sa[1])**2:.2f}, classical F={(len(d)-2)*classic_r2/(1-classic_r2):.2f}")
    print(f"OLS: {b[1]:.3f} (HC3 SE {sb[1]:.3f}); IV: {c[1]:.3f} (HC1 SE {sc[1]:.3f})")


def run(df):
    rate_results(df)
    d = df.dropna(subset=["mp1_bp", "yield2_bp", "rate_change_bp", "tone_change"])
    print(f"Text analysis: ≠0 tone change in {d.tone_change.ne(0).sum()} of {len(d)} meetings")
    text_results(d, "All meetings")
    text_results(d[d.rate_change_bp == 0], "Rate unchanged")
    for cols in (["mp1_bp"], ["mp1_bp", "tone_change"]):
        fold_errors = []
        print("+".join(cols))
        for year in (2024, 2025, 2026):
            train = d[d.date.dt.year < year]
            test = d[d.date.dt.year == year]
            params, _ = fit(train.yield2_bp, train[cols])
            errors = test.yield2_bp - (params[0] + test[cols].to_numpy() @ params[1:])
            fold_errors.append(errors.to_numpy())
            print(f"  {year}: train {len(train)}, test {len(test)}; MAE {abs(errors).mean():.3f} bp; RMSE {np.sqrt(np.mean(errors**2)):.3f} bp")
        errors = np.concatenate(fold_errors)
        print(f"  Combined: MAE {abs(errors).mean():.3f} bp; RMSE {np.sqrt(np.mean(errors**2)):.3f} bp")

    d = d.dropna(subset=["mp2_bp"])
    b, se = fit(d.yield2_bp, d[["mp1_bp", "mp2_bp", "tone_change"]])
    print(f"Adding MP2 descriptively: n={len(d)}; Δtone×0.1={b[3]/10:.3f} bp (SE {se[3]/10:.3f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    args = parser.parse_args()
    path = ROOT / "meetings.csv"
    if args.raw:
        prepare(args.raw).to_csv(path, index=False)
    run(pd.read_csv(path, parse_dates=["date"]))
    if args.raw:
        print("\nRate analysis with longer history")
        markets = read_market(args.raw / "USMPD.xlsx")
        rates = read_target(args.raw)
        long = markets.loc[(markets.Unscheduled == 0) & (markets.date.dt.year >= 2009)].copy()
        long["rate_change_bp"] = long.date.map(lambda date: target_change(date, rates))
        rate_results(long.rename(columns={"MP1": "mp1_bp", "UST2Y": "yield2_bp"}))
