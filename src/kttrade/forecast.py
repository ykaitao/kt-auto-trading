"""Monthly two-return adapters and paired predictive scenarios."""

import numpy as np
from scipy.stats import rankdata

LEVELS = np.array([0.1, 0.5, 0.9])
GRID = np.array([0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975])
FOREST = {"n_estimators": 12, "max_depth": 4, "min_samples_leaf": 20, "n_jobs": 1}
BOOST = {
    "objective": "quantile",
    "n_estimators": 12,
    "num_leaves": 7,
    "verbosity": -1,
    "n_jobs": 1,
    "deterministic": True,
    "force_col_wise": True,
}
ARIMA = {"d": 0, "seasonal": False, "start_p": 1, "start_q": 1, "max_p": 1, "max_q": 1}


def fit(model, y, x, test, steps, seed):
    """Return central predictions [rows,2] and optional quantiles [rows,2,levels]."""
    if model == "arima":
        from statsforecast.models import AutoARIMA

        # Forecast across any embargoed dates before the first target.
        preds = [
            AutoARIMA(**ARIMA).forecast(y=series.copy(), h=int(steps.max()))["mean"] for series in y.T
        ]
        return np.column_stack(preds)[steps - 1], None

    if model == "lightgbm":
        from lightgbm import LGBMRegressor

        def predict(series, alpha):
            reg = LGBMRegressor(**BOOST, alpha=alpha, random_state=seed)
            reg.fit(x, series)
            return reg.booster_.predict(test, num_threads=1)

        grid = np.array([[predict(series, q) for q in GRID] for series in y.T])
        grid = np.sort(grid.transpose(2, 0, 1), axis=2)
        return grid[:, :, len(GRID) // 2], grid

    from sklearn.ensemble import RandomForestRegressor

    def forest(target):
        reg = RandomForestRegressor(**FOREST, random_state=seed)
        return reg.fit(x, target).predict(test)

    if model == "joint":
        return forest(y), None
    if model == "separate":
        return np.column_stack([forest(series) for series in y.T]), None
    raise ValueError(f"Unknown model {model}")


def scenarios(centers, grid, errors):
    """Keep each historical pair intact. Use all pairs without Monte Carlo noise."""
    if grid is None:
        return centers[:, None, :] + errors[None, :, :]
    ranks = (rankdata(errors, axis=0, method="ordinal") - 0.5) / len(errors)
    return np.array(
        [
            np.column_stack([np.interp(q, GRID, curve) for q, curve in zip(ranks.T, curves)])
            for curves in grid
        ]
    )


def summarize(paths, prior, cost_bps):
    """Convert [forecast row, scenario, return] to marginal price and risk fields."""
    opened = np.asarray(prior)[:, None] * np.exp(paths[:, :, 0])
    closed = opened * np.exp(paths[:, :, 1])
    simple = np.expm1(paths[:, :, 1])
    q = np.quantile(np.dstack((paths, opened, closed)), LEVELS, axis=1)
    if not np.isfinite(q).all() or not np.isfinite(simple).all():
        raise ValueError("Non-finite forecasts")
    fields = {
        f"{name}_p{level}": q[i, :, j]
        for i, level in enumerate((10, 50, 90))
        for j, name in enumerate(("gap", "intraday", "open", "close"))
    }
    fields.update(
        expected_return=simple.mean(axis=1),
        p10_return=np.quantile(simple, 0.1, axis=1),
        p_profit=(simple > cost_bps / 10000).mean(axis=1),
    )
    return fields
