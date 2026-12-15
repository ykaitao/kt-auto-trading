"""Scores and paired, date-block resampling on identical test origins."""

import numpy as np
import pandas as pd

from .forecast import LEVELS

KEY = ["ticker", "session", "horizon", "data_version"]
VARIANT = ["model", "group"]


def check_keys(predictions, expected):
    keys = KEY + VARIANT
    if predictions.duplicated(keys).any():
        raise ValueError("Duplicate prediction")
    lookup = KEY + ["cutoff", "target_session"]
    matched = predictions.merge(
        expected[lookup], how="left", on=lookup, indicator=True, validate="many_to_one"
    )
    if not matched["_merge"].eq("both").all():
        raise ValueError("Forecast target does not match experiment")


def losses(rows):
    """Score paired log returns, prices and the cost-adjusted binary outcome."""
    out = rows[KEY + VARIANT + ["regime"]].copy()
    out["pinball"] = 0.0
    out["mae_bps"] = 0.0
    for label in ("gap", "intraday"):
        truth = rows["actual_" + label].to_numpy()
        q = rows[[f"{label}_p{p}" for p in (10, 50, 90)]].to_numpy()
        err = truth[:, None] - q
        out["pinball"] += np.maximum(err * LEVELS, err * (LEVELS - 1)).mean(axis=1) / 2
        out["mae_bps"] += np.abs(truth - rows["point_" + label]) * 5000
    for label, exponent in (
        ("open", rows.actual_gap),
        ("close", rows.actual_gap + rows.actual_intraday),
    ):
        actual = rows.prior_close * np.exp(exponent)
        lo, mid, hi = (rows[f"{label}_p{p}"] for p in (10, 50, 90))
        out[label + "_mae"] = (actual - mid).abs()
        point = rows.point_gap if label == "open" else rows.point_gap + rows.point_intraday
        out[label + "_point_mae"] = (actual - rows.prior_close * np.exp(point)).abs()
        out[label + "_width"] = hi - lo
        out[label + "_coverage"] = actual.between(lo, hi).astype(float)
    hit = np.expm1(rows.actual_intraday) > rows.cost_bps / 10000
    out["brier"] = (rows.p_profit - hit.astype(float)) ** 2
    out["probability"] = rows.p_profit
    out["frequency"] = hit.astype(float)
    out["uncalibrated"] = (~rows.calibrated).astype(float)
    out["feature_missing"] = rows.feature_missing
    return out


def scorecard(predictions):
    scores = losses(predictions)
    by = ["ticker", "horizon", "data_version"] + VARIANT
    overall = scores.assign(regime="all")
    table = pd.concat([scores, overall], ignore_index=True)
    summary = table.groupby(by + ["regime"])
    out = summary.mean(numeric_only=True)
    out["n"] = summary.size()
    # Five probability bins. Keep Brier and absolute reliability error distinct.
    bins = pd.cut(table.probability, np.linspace(0, 1, 6), include_lowest=True)
    sums = table.groupby(by + ["regime", bins], observed=True)[["probability", "frequency"]].sum()
    absolute = (sums.probability - sums.frequency).abs()
    out["calibration_error"] = absolute.groupby(level=list(range(len(by) + 1))).sum() / out.n
    return out.reset_index().sort_values(["ticker", "horizon", "regime", "pinball"])


def _interval(series, block, seed, samples):
    rng = np.random.default_rng(seed)
    n = len(series)
    if n < 2 * block:
        return np.nan, np.nan
    # Circular blocks preserve the ordering of overlapping horizons.
    starts = rng.integers(0, n, (samples, (n + block - 1) // block))
    ix = (starts[:, :, None] + np.arange(block)).reshape(samples, -1)[:, :n] % n
    return np.quantile(series[ix].mean(axis=1), (0.025, 0.975))


def compare(predictions, *, seed=42, samples=500):
    """Pair each challenger with the reference on the same fund and date."""
    scores = losses(predictions)
    records = []
    for (version, horizon), sub in scores.groupby(["data_version", "horizon"]):
        wide = sub.pivot(index=["session", "ticker"], columns=VARIANT, values="pinball")
        for model, group in wide:
            refs = {("rolling", "price")}
            if model == "joint":
                refs.add(("separate", group))
            if group != "price":
                refs.add((model, "price"))
            if group == "all":
                refs.add((model, "no_geo"))
            for ref in sorted(refs):
                if ref not in wide or ref == (model, group):
                    continue
                delta = (wide[model, group] - wide[ref]).dropna()
                if delta.empty:
                    continue
                dates = delta.groupby(level="session").mean().to_numpy()
                for block in (max(5, horizon), max(5, horizon) * 2):
                    low, high = _interval(dates, block, seed, samples)
                    records.append(
                        {
                            "data_version": version,
                            "horizon": horizon,
                            "model": model,
                            "group": group,
                            "reference_model": ref[0],
                            "reference_group": ref[1],
                            "dates": len(dates),
                            "pairs": len(delta),
                            "dropped": len(wide) - len(delta),
                            "block": block,
                            "delta": dates.mean(),
                            "low": low,
                            "high": high,
                        }
                    )
    return pd.DataFrame.from_records(records)
