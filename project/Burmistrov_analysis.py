"""Reproduce the report from Burmistrov_data.csv (NumPy and pandas)."""
from argparse import ArgumentParser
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
    # Anderson–Rubin test of beta = 0. For this null, y - beta * ois = y.
    reduced, reduced_se, _ = fit(y, instruments)
    margin = Z_95 * iv_se[-1]

    return {
        "n": len(sample),
        "first_slope": first[-1],
        "first_se": first_se[-1],
        "first_t2": (first[-1] / first_se[-1]) ** 2,
        "ols": 10 * ols[-1],
        "ols_se": 10 * ols_se[-1],
        "iv": 10 * iv[-1],
        "iv_se": 10 * iv_se[-1],
        "ci_low": 10 * (iv[-1] - margin),
        "ci_high": 10 * (iv[-1] + margin),
        "endogeneity_p": erfc(abs(augmented[-1] / augmented_se[-1]) / sqrt(2)),
        "anderson_rubin_p": erfc(abs(reduced[-1] / reduced_se[-1]) / sqrt(2)),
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
    without_largest = data.drop(data.policy_shock.abs().nlargest(5).index)
    without_2022 = data.loc[data.event_time.dt.year != 2022]
    robustness = pd.DataFrame({
        "Main": estimate(data, "spread_bp"),
        "Condition on prior-day spread": estimate(
            data, "spread_bp", controls=("prior_spread_bp",)
        ),
        "JK, common dates": estimate(common, "spread_bp"),
        "BS, common dates": estimate(common, "spread_bp", shock="bs_shock"),
        "BS with prior-day spread": estimate(
            common, "spread_bp", shock="bs_shock", controls=("prior_spread_bp",)
        ),
        "Without five largest shocks": estimate(without_largest, "spread_bp"),
        "Without 2022": estimate(without_2022, "spread_bp"),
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


def shape_checks(data):
    """Exploratory HC3 tests of a quadratic term in three observable relationships."""
    rows = []
    for x_name, y_name in (
        ("policy_shock", "ois1_bp"),
        ("policy_shock", "spread_bp"),
        ("ois1_bp", "spread_bp"),
    ):
        x = data[x_name] / data[x_name].std()
        y = data[y_name]
        beta, se, _ = fit(y, np.column_stack([x, x ** 2]))
        rows.append({
            "predictor": x_name,
            "outcome": y_name,
            "quadratic": beta[-1],
            "hc3_se": se[-1],
            "p": erfc(abs(beta[-1] / se[-1]) / sqrt(2)),
        })
    return pd.DataFrame(rows)


def write_figures(data, output_dir):
    """Draw the data distributions and the two regressions on the instrument."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    accent, muted = "#12676d", "#4a606e"
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.45), layout="constrained")
    for ax, column, title in zip(
        axes, ("ois1_bp", "spread_bp"), ("Изменение OIS", "Изменение спреда")
    ):
        ax.hist(data[column], bins=np.arange(-10.5, 11.5, 1), color=accent,
                edgecolor="white")
        ax.set(title=title, xlabel="Базисные пункты", xlim=(-10.5, 10.5))
        ax.axvline(0, color=muted, lw=0.8)
    axes[0].set_ylabel("Число заседаний")
    fig.savefig(output_dir / "market-distributions.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), layout="constrained")
    x = data.policy_shock / data.policy_shock.std()
    grid = np.linspace(x.min(), x.max(), 150)
    largest = x.abs().nlargest(5).index
    for ax, column, title in zip(
        axes, ("ois1_bp", "spread_bp"), ("Первая стадия", "Приведённая форма")
    ):
        y = data[column]
        linear, _, _ = fit(y, x.to_numpy()[:, None])
        square, _, _ = fit(y, np.column_stack([x, x ** 2]))
        ax.axvline(0, color="#c5cdd2", lw=0.8)
        ax.axhline(0, color="#c5cdd2", lw=0.8)
        ax.scatter(x, y, color=muted, s=13, alpha=0.45)
        ax.scatter(x.loc[largest], y.loc[largest], facecolors="none", edgecolors=accent,
                   s=44, linewidths=1)
        ax.plot(grid, linear[0] + linear[1] * grid, color=muted, lw=1.35,
                ls="--", label="Линейная")
        ax.plot(grid, square[0] + square[1] * grid + square[2] * grid ** 2,
                color=accent, lw=1.6, label="Квадратичная")
        ax.set(title=title, xlabel="Сюрприз, в ст. отклонениях")
    axes[0].set_ylabel("Изменение OIS, б.п.")
    axes[1].set_ylabel("Изменение спреда, б.п.")
    axes[1].legend(loc="upper right", frameon=False, fontsize=8)
    fig.savefig(output_dir / "shock-response.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--figures-dir", type=Path, help="write the report figures to this directory")
    args = parser.parse_args()
    meetings = pd.read_csv(DATA, parse_dates=["event_time"])
    required = meetings.drop(columns=["bs_shock"])
    if meetings.event_time.duplicated().any() or required.isna().any().any():
        raise ValueError("Expected complete main data and unique meeting timestamps")
    maturities, robustness = results(meetings)
    print("Descriptive statistics (bp)")
    meetings = meetings.assign(spread_bp=meetings.yield10_bp - meetings.yield2_bp)
    print(meetings[["ois1_bp", "yield2_bp", "yield10_bp", "spread_bp"]]
          .agg(["mean", "std", "min", "max"]).T.round(2))
    print(f"Nonzero main shocks: {meetings.policy_shock.ne(0).sum()} of {len(meetings)}")
    print("\nBond yield response in bp per 10 bp OIS move")
    print(maturities.to_string(float_format=lambda value: f"{value:.5g}"))
    print("\nAssociation with the prior-day spread move")
    print(premeeting_check(meetings).to_string(float_format=lambda value: f"{value:.5g}"))
    print("\nSensitivity of the 10y minus 2y spread response")
    print(robustness[["n", "first_t2", "ols", "iv", "ci_low", "ci_high"]].round(2))
    print("\nQuadratic specification checks (exploratory)")
    print(shape_checks(meetings).to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    if args.figures_dir:
        write_figures(meetings, args.figures_dir)
