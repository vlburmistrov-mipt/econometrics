"""Chronological evaluation of incremental FOMC text signal.
Run without arguments on expanded_meetings.csv; --raw rebuilds that file.
"""
import argparse
from collections import Counter
from html import unescape
from pathlib import Path
import re

import numpy as np
import pandas as pd

from pilot import BODY, DOVISH, END_OF_STATEMENT, HAWKISH, read_market, read_target, target_change

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "expanded_meetings.csv"
MARKET = ["mp1_bp", "mp2_bp"]
HOLDOUT = range(2018, 2027)


def statement(path):
    _, marker, body = path.read_text().partition(BODY)
    if not marker:
        raise ValueError(f"No article body in {path}")
    docs = []
    for p in re.findall(r"<p(?:\s[^>]*)?>(.*?)</p>", body, flags=re.S | re.I):
        p = " ".join(unescape(re.sub(r"<[^>]+>", "", p)).split())
        if END_OF_STATEMENT.search(p):
            break
        if p and not p.startswith("The Federal Open Market Committee approved the following statement for release"):
            docs.append(p)
    else:
        raise ValueError(f"No article terminator in {path}")
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", " ".join(docs))
    cleaned = []
    for s in sentences:
        # Keep guidance following an explicit target decision, when present.
        if re.search(r"\b(?:decided to|agreed to|will maintain|will keep)\b.*?\btarget range\b", s, re.I):
            parts = re.split(r"\band\s+(?:the Committee\s+)?(?=(?:anticipat|expect|judg|continu))", s, maxsplit=1, flags=re.I)
            if len(parts) == 1:
                continue
            s = "The Committee " + parts[-1]
        cleaned.append(s.lower())
    if not 3 <= len(cleaned) <= 35:
        raise ValueError(f"{path}: unexpected {len(cleaned)} sentences")
    hawk = sum(any(re.search(p, s) for p in HAWKISH) for s in cleaned)
    dove = sum(any(re.search(p, s) for p in DOVISH) for s in cleaned)
    return " ".join(cleaned), (hawk - dove) / len(cleaned)


def prepare(raw):
    d = read_market(raw / "USMPD.xlsx")
    rates = read_target(raw)
    d = d[(d.Unscheduled == 0) & (d.date.dt.year >= 2011)].sort_values("date").copy()
    d[["text", "tone"]] = pd.DataFrame(
        [statement(raw / "statements" / f"{date:%Y%m%d}.html") for date in d.date],
        index=d.index,
    )
    d["rate_change_bp"] = d.date.map(lambda date: target_change(date, rates))
    d["previous_text"] = d.text.shift()
    d["tone_change"] = d.tone.diff()
    return d.rename(columns={"MP1": "mp1_bp", "MP2": "mp2_bp", "UST2Y": "yield2_bp"})


def ngrams(doc):
    words = re.findall(r"[a-z]+", doc)
    return Counter(words + [f"{a} {b}" for a, b in zip(words, words[1:])])


def features(train, test):
    """Difference in L2-normalized TF-IDF vectors vs prior statement."""
    counts = [ngrams(s) for s in train.text]
    frequencies = Counter(term for doc in counts for term in doc)
    vocab = {term: j for j, term in enumerate(sorted(k for k, v in frequencies.items() if v >= 3))}
    idf = np.array([1 + np.log((1 + len(train)) / (1 + frequencies[term])) for term in vocab])

    def matrix(docs):
        vectors = np.zeros((len(docs), len(vocab)))
        for i, doc in enumerate(docs):
            for term, count in ngrams(doc).items():
                if term in vocab:
                    vectors[i, vocab[term]] = 1 + np.log(count)
        vectors *= idf
        norm = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norm > 0, norm, 1)

    return tuple(matrix(d.text) - matrix(d.previous_text) for d in (train, test))


def market_design(d, cols):
    return np.column_stack([np.ones(len(d)), d[cols]])


def linear_predict(train, test, cols):
    x = market_design(train, cols)
    return market_design(test, cols) @ np.linalg.lstsq(x, train.yield2_bp, rcond=None)[0]


def ridge_predict(train, test, market=MARKET, alpha=1.0):
    """Penalize text weights only, removing the market regressors first."""
    a, b = features(train, test)
    x, xt = market_design(train, market), market_design(test, market)
    text_on_market = np.linalg.lstsq(x, a, rcond=None)[0]
    a -= x @ text_on_market
    b -= xt @ text_on_market
    baseline = np.linalg.lstsq(x, train.yield2_bp, rcond=None)[0]
    residual = train.yield2_bp.to_numpy() - x @ baseline
    weights = np.linalg.solve(a @ a.T + alpha * np.eye(len(a)), residual)
    return xt @ baseline + (b @ a.T) @ weights


def run(df):
    d = df.dropna(subset=[*MARKET, "yield2_bp", "tone_change", "text", "previous_text"])
    predictions = []
    for year in HOLDOUT:
        train = d[d.date.dt.year < year]
        test = d[d.date.dt.year == year]
        out = test[["date", "yield2_bp", "rate_change_bp"]].copy()
        out["MP1"] = linear_predict(train, test, ["mp1_bp"])
        out["MP1_dictionary"] = linear_predict(train, test, ["mp1_bp", "tone_change"])
        out["MP1_tfidf"] = ridge_predict(train, test, ["mp1_bp"])
        out["MP1_MP2"] = linear_predict(train, test, MARKET)
        out["MP1_MP2_dictionary"] = linear_predict(train, test, [*MARKET, "tone_change"])
        out["MP1_MP2_tfidf"] = ridge_predict(train, test)
        predictions.append(out)
    results = pd.concat(predictions, ignore_index=True)
    results.to_csv(ROOT / "holdout_predictions.csv", index=False)
    cols = list(results.columns[3:])
    for name, subset in [
        ("All", results), ("Rate unchanged", results[results.rate_change_bp == 0]),
        ("Before 2022", results[results.date.dt.year < 2022]),
        ("Since 2022", results[results.date.dt.year >= 2022]),
    ]:
        errors = subset[cols].sub(subset.yield2_bp, axis=0)
        print(name, f"n={len(subset)}")
        print(pd.DataFrame({"MAE": errors.abs().mean(), "RMSE": np.sqrt(errors.pow(2).mean())}).round(3))
    print("Merged meeting rows", len(df), "analysis rows", len(d))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    args = p.parse_args()
    if args.raw:
        prepare(args.raw).to_csv(DATA, index=False)
    run(pd.read_csv(DATA, parse_dates=["date"]))
