"""Walk-forward validation of point and probabilistic forecasts."""

import argparse
import json
import warnings
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from . import forecast
from .score import check_keys, compare, scorecard

MODELS = ("unchanged", "rolling", "arima", "lightgbm", "separate", "joint")
GROUPS = ("price", "nav", "events", "no_geo", "all")
OUTPUT = ["ticker", "session", "cutoff", "target_session", "horizon", "prior_close"]
TARGETS = ["gap", "intraday"]


def bounds(as_of):
    """Return inclusive start and exclusive end of the final twelve full months."""
    end = (pd.Timestamp(as_of).normalize() + pd.Timedelta(days=1)).replace(day=1)
    return (end - pd.DateOffset(years=1)).date().isoformat(), end.date().isoformat()


def _columns(frame, group):
    cols = [c for c in frame if c.startswith("px_")]
    if group in ("nav", "all", "no_geo"):
        cols.extend(c for c in frame if c.startswith("nav_"))
    if group in ("events", "all", "no_geo"):
        cols.extend(
            c
            for c in frame
            if c.startswith("event_") and (group != "no_geo" or not c.startswith("event_geo_"))
        )
    return sorted(cols)


def _scope(frame, until, horizons):
    # Select on target session before accessing labels, including across holidays.
    selected = frame.target_session.lt(until) & frame.horizon.isin(horizons)
    data = frame.loc[selected].copy()
    # The dataset's adjusted prior uses future splits to construct return labels.
    # Quote and score both prices in units of one share held at the cutoff.
    if "raw_prior_close" in data:
        data["prior_close"] = data["raw_prior_close"]
    for column in ("cutoff", "label_available_at"):
        data[column] = pd.to_datetime(data[column], utc=True, format="ISO8601")
    for column in TARGETS + ["prior_close"] + _columns(data, "all"):
        data[column] = pd.to_numeric(data[column])
    # Preserve the distinction between missing coverage and a monitored zero.
    for name in data.filter(regex="^event_").columns:
        data[name + "_missing"] = data[name].isna().astype(float)
    if data.duplicated(["ticker", "session", "horizon"]).any():
        raise ValueError("Duplicate forecast origin")
    if (
        data.cutoff.isna().any()
        or not data.target_session.gt(data.session).all()
        or not data.horizon.gt(0).all()
        or not data.prior_close.gt(0).all()
    ):
        raise ValueError("Invalid forecast origin")
    end = pd.Timestamp(until, tz="America/New_York")
    known = data.label_available_at.lt(end) & data[TARGETS].notna().all(axis=1)
    if data.loc[known, "label_available_at"].le(data.loc[known, "cutoff"]).any():
        raise ValueError("Outcome availability must follow the cutoff")
    data.loc[~known, TARGETS] = np.nan
    return data.sort_values(["ticker", "horizon", "session"])


def _run(
    frame,
    *,
    test,
    data_version,
    as_of,
    models=MODELS,
    groups=GROUPS,
    horizons=(1, 2, 5),
    seed=42,
    cost_bps=10.0,
):
    if (
        not data_version
        or not np.isfinite(cost_bps)
        or cost_bps < 0
        or not set(models) <= set(MODELS)
        or not set(groups) <= set(GROUPS)
    ):
        raise ValueError("Invalid experiment configuration")
    start, end = bounds(as_of)
    split = "holdout" if test else "validation"
    data = _scope(frame, end if test else start, horizons)
    variants = [(m, g) for m in models for g in (("price",) if m in MODELS[:3] else groups)]
    if not variants or len(set(variants)) != len(variants):
        raise ValueError("Missing or duplicate variants")
    manifest = {
        "as_of": as_of,
        "holdout": [start, end],
        "split": split,
        "data_version": data_version,
        "models": list(models),
        "groups": list(groups),
        "requested_horizons": list(horizons),
        "seed": seed,
        "cost_bps": cost_bps,
        "parameters": {
            "forest": forecast.FOREST,
            "boost": forecast.BOOST,
            "arima": forecast.ARIMA,
            "grid": forecast.GRID.tolist(),
        },
        "packages": {
            p: version(p) for p in ("pandas", "numpy", "scikit-learn", "lightgbm", "statsforecast")
        },
        "folds": [],
        "fits": [],
    }
    outputs, expected = [], []
    for (ticker, h), series in data.groupby(["ticker", "horizon"]):
        series = series.reset_index(drop=True)
        initial = pd.Timestamp(series.session.iloc[0]) + pd.DateOffset(years=5)
        warmup = pd.Timestamp(start) - pd.DateOffset(months=14)
        first = max(initial, warmup) if test else initial
        use = series.session.ge(first.date().isoformat())
        errors = {key: [] for key in variants}
        for month, rows in series[use].groupby(series.target_session.str[:7]):
            origin = rows.cutoff.min()
            train = series[
                (series.cutoff < origin)
                & (series.label_available_at <= origin)
                & series[TARGETS].notna().all(axis=1)
            ]
            if len(train) < 252:
                raise ValueError("Need 252 training labels after the initial five years")
            y = train[TARGETS].to_numpy(float)
            steps = (rows.index - train.index[-1]).to_numpy()
            fold = {
                "ticker": ticker,
                "horizon": int(h),
                "month": month,
                "origin": str(origin),
                "train_n": len(train),
                "train_end": train.target_session.iloc[-1],
                "available_through": str(train.label_available_at.max()),
                "n": len(rows),
            }
            manifest["folds"].append(fold)
            valid = rows[TARGETS].notna().all(axis=1)
            emit = not test or month >= start[:7]
            if emit:
                expected.append(rows.loc[valid, OUTPUT].assign(data_version=data_version))
            volatility = series["px_volatility"]
            regimes = np.where(
                volatility.loc[rows.index].isna(),
                "missing",
                np.where(
                    volatility.loc[rows.index] > volatility.loc[train.index].median(), "high", "low"
                ),
            )
            for model, group in variants:
                cols = _columns(series, group) if model not in MODELS[:3] else []
                raw_cols = [c for c in cols if not c.endswith("_missing")]
                previous = errors[model, group]
                report = {
                    "ticker": ticker,
                    "horizon": int(h),
                    "month": month,
                    "model": model,
                    "group": group,
                    "features": cols,
                    "dropped": int((~valid).sum()),
                }
                manifest["fits"].append(report)
                with warnings.catch_warnings(record=True) as caught:
                    before = perf_counter()
                    if model in ("rolling", "unchanged"):
                        centers = np.zeros((len(rows), 2))
                        grid = None
                    else:
                        if cols:
                            fill = train[cols].median().fillna(0.0)
                            x = train[cols].fillna(fill).to_numpy(float)
                            xt = rows[cols].fillna(fill).to_numpy(float)
                        else:
                            x = xt = None
                        centers, grid = forecast.fit(model, y, x, xt, steps, seed)
                    report["seconds"] = perf_counter() - before
                    report["warnings"] = sorted({str(w.message) for w in caught})
                if model == "rolling":
                    # Exact last 252 observable pairs at each evening, even within a fold.
                    complete = series.loc[series[TARGETS].notna().all(axis=1)]
                    available = complete.label_available_at.to_numpy()
                    labels = complete[TARGETS].to_numpy(float)
                    paths = np.stack([labels[available <= cutoff][-252:] for cutoff in rows.cutoff])
                    centers = np.median(paths, axis=1)
                    calibrated = True
                elif model == "unchanged":
                    paths = centers[:, None, :]
                    calibrated = True
                else:
                    history = [e for when, e in previous if when <= origin][-252:]
                    calibrated = len(history) >= 40
                    pairs = np.array(history) if calibrated else y[-252:] - np.median(y[-252:], axis=0)
                    paths = forecast.scenarios(centers, grid, pairs)
                    residuals = rows[TARGETS].to_numpy(float) - centers
                    previous.extend(zip(rows.label_available_at[valid], residuals[valid]))
                    report["prior_errors"] = len(history)
                if emit and valid.any():
                    fields = forecast.summarize(paths, rows.prior_close, cost_bps)
                    out = rows[OUTPUT].copy()
                    out = out.assign(
                        **fields,
                        model=model,
                        group=group,
                        data_version=data_version,
                        seed=seed,
                        cost_bps=cost_bps,
                        split=split,
                        regime=regimes,
                        feature_missing=rows[raw_cols].isna().mean(axis=1) if raw_cols else 0.0,
                        point_gap=centers[:, 0],
                        point_intraday=centers[:, 1],
                        actual_gap=rows.gap,
                        actual_intraday=rows.intraday,
                        calibrated=calibrated,
                    )
                    outputs.append(out.loc[valid])
    if not outputs:
        raise ValueError("No eligible forecasts after initial training and date exclusions")
    results = pd.concat(outputs, ignore_index=True)
    truth = pd.concat(expected, ignore_index=True)
    check_keys(results, truth)
    if len(results) != len(truth) * len(variants):
        raise ValueError("Incomplete forecast coverage")
    manifest["horizons"] = sorted(map(int, truth.horizon.unique()))
    counts = truth.groupby(["ticker", "horizon"]).size()
    manifest["coverage"] = [
        {"ticker": ticker, "horizon": int(h), "scored_origins": int(counts.get((ticker, h), 0))}
        for ticker in sorted({"TQQQ", "UPRO"} | set(data.ticker))
        for h in horizons
    ]
    results.attrs["manifest"] = manifest
    return results


def validate(frame, **kwargs):
    """Run validation only. The split never derives from observed label values."""
    return _run(frame, test=False, **kwargs)


def holdout(frame, *, frozen=False, **kwargs):
    """Only the separately logged frozen protocol should invoke this function."""
    if frozen is not True:
        raise PermissionError("Freeze and log the evaluation protocol before holdout access")
    return _run(frame, test=True, **kwargs)


def daily_report(predictions):
    """Last scored cutoff per ticker and horizon, with all realized outcomes removed."""
    dates = predictions.groupby(["ticker", "horizon"]).session.transform("max")
    return predictions.loc[predictions.session.eq(dates)].drop(
        columns=["actual_gap", "actual_intraday"]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("output", type=Path)
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--data-version", required=True)
    parser.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    parser.add_argument("--groups", choices=GROUPS, nargs="+", default=GROUPS)
    parser.add_argument("--horizons", type=int, nargs="+", default=(1, 2, 5))
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    args = vars(parser.parse_args())
    dataset, folder = args.pop("dataset"), args.pop("output")
    rows = validate(pd.read_csv(dataset), **args)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_text(json.dumps(rows.attrs.pop("manifest"), indent=2))
    rows.to_csv(folder / "predictions.csv", index=False)
    daily_report(rows).to_csv(folder / "report.csv", index=False)
    scorecard(rows).to_csv(folder / "scorecard.csv", index=False)
    compare(rows, seed=args["seed"]).to_csv(folder / "compare.csv", index=False)


if __name__ == "__main__":
    main()
