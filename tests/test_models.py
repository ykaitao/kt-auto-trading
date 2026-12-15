import json
import sys

import numpy as np
import pandas as pd
import pytest

from kttrade import forecast, models
from kttrade.score import check_keys, compare, losses, scorecard


def frame(end="2023-02-28", h=1):
    days = pd.bdate_range("2018-01-01", end)
    rng = np.random.default_rng(4)
    values = rng.normal(0, 0.01, (len(days), 2))
    labels = days + pd.offsets.BDay(h)
    return pd.DataFrame(
        {
            "ticker": "TQQQ",
            "session": days.strftime("%Y-%m-%d"),
            "cutoff": days.tz_localize("UTC") + pd.Timedelta(hours=22),
            "target_session": labels.strftime("%Y-%m-%d"),
            "label_available_at": labels.tz_localize("UTC") + pd.Timedelta(hours=21),
            "prior_close": 100.0,
            "gap": values[:, 0],
            "intraday": values[:, 1],
            "horizon": h,
            "px_return": pd.Series(values[:, 0]).shift(h),
            "px_volatility": pd.Series(values[:, 1]).shift(h).abs(),
            "nav_return": np.nan,
            "event_count": 1.0,
            "event_geo_count": 0.0,
        }
    )


ARGS = {"as_of": "2024-03-04", "data_version": "demo", "groups": ("price",)}


def test_split_and_missing_labels():
    rows = frame("2024-03-05", 5)
    assert models.bounds("2024-02-29") == ("2023-03-01", "2024-03-01")
    assert models.bounds("2024-03-04") == ("2023-03-01", "2024-03-01")
    cfg = dict(**ARGS, models=("rolling", "joint"))
    validation = models.validate(rows, **cfg)
    assert validation.target_session.max() < "2023-03-01"
    assert validation.session.min() >= "2023-01-01"
    for fold in validation.attrs["manifest"]["folds"]:
        assert pd.Timestamp(fold["available_through"]) <= pd.Timestamp(fold["origin"])
    with pytest.raises(PermissionError):
        models.holdout(rows, **cfg)
    test = models.holdout(rows, **cfg, frozen=True)
    assert test.target_session.min() == "2023-03-01"
    assert test.target_session.max() == "2024-02-29"
    rows.loc[rows.target_session >= "2023-03-01", "gap"] = -1234
    pd.testing.assert_frame_equal(validation, models.validate(rows, **cfg))


def test_calibration_and_feature_leakage():
    rows = frame("2023-04-30")
    cfg = {"as_of": "2024-05-15", "data_version": "d", "models": ("joint",), "groups": ("price",)}
    original = models.validate(rows, **cfg)
    assert not original.calibrated.iloc[0] and original.calibrated.iloc[-1]
    rows.loc[rows.session >= "2023-04-04", ["px_return", "gap"]] = 2
    revised = models.validate(rows, **cfg)
    a = original.session < "2023-04-04"
    pd.testing.assert_frame_equal(original[a], revised[a])


def test_all_adapters_and_comparison():
    sample = frame()
    out = models.validate(sample, **ARGS)
    assert set(out.model) == set(models.MODELS)
    assert (out.p_profit.between(0, 1)).all()
    assert (out.close_p10 <= out.close_p50).all()
    assert (out.close_p50 <= out.close_p90).all()
    assert (out.loc[out.model == "unchanged", "open_p50"] == 100).all()
    assert out.groupby("model").size().nunique() == 1
    table = scorecard(out)
    assert set(table.regime) >= {"all", "low", "high"}
    paired = compare(out)
    assert set(paired.reference_model) == {"rolling", "separate"}
    assert not paired.dropped.any()
    assert (paired.low <= paired.high).all()
    assert (paired.pairs == paired.dates).all()
    assert set(paired.block) == {5, 10}


def test_paired_quantiles_and_hand_scoring():
    paths = np.log([[[1.10, 1 / 1.10], [0.90, 1 / 0.90]]])
    fields = forecast.summarize(paths, [100.0], 10)
    assert fields["open_p50"][0] == pytest.approx(100)
    for level in (10, 50, 90):
        assert fields[f"close_p{level}"][0] == pytest.approx(100)
    assert fields["p_profit"][0] == 0.5
    draws = forecast.scenarios(np.zeros((1, 2)), np.tile(forecast.GRID, (1, 2, 1)), paths[0])
    assert draws[0, 0, 0] > draws[0, 1, 0]
    assert draws[0, 0, 1] < draws[0, 1, 1]
    out = models.validate(frame(), **ARGS, models=("unchanged",)).iloc[:1].copy()
    out["actual_gap"], out["actual_intraday"], out["p_profit"] = 0.02, 0.0, 0.25
    row = losses(out).iloc[0]
    assert row.pinball == pytest.approx(0.005)
    assert row.mae_bps == pytest.approx(100.0)
    assert row.open_mae == pytest.approx(100 * np.expm1(0.02))
    assert row.open_coverage == row.open_width == 0
    assert row.brier == 0.0625
    assert scorecard(out).calibration_error.iloc[0] == 0.25


def test_prevent_bad_targets_and_duplicate_forecasts():
    reference = frame().assign(data_version="d")
    pred = reference.assign(model="joint", group="all")
    with pytest.raises(ValueError, match="Duplicate"):
        check_keys(pd.concat([pred, pred]), reference)
    with pytest.raises(ValueError, match="target"):
        check_keys(pred.assign(target_session=pred.session), reference)


def test_cli(tmp_path, monkeypatch):
    path = tmp_path / "dataset.csv"
    frame().to_csv(path, index=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "models",
            str(path),
            str(tmp_path),
            "--as-of",
            ARGS["as_of"],
            "--data-version",
            "smoke",
            "--models",
            "joint",
            "rolling",
        ],
    )
    models.main()
    meta = json.loads((tmp_path / "manifest.json").read_text())
    assert meta["folds"] and meta["seed"] == 42
    no_geo = next(r for r in meta["fits"] if r["group"] == "no_geo")
    assert "event_count" in no_geo["features"] and "event_geo_count" not in no_geo["features"]
    assert "no_geo" in set(pd.read_csv(tmp_path / "compare.csv").reference_group)
    assert (tmp_path / "scorecard.csv").exists() and (tmp_path / "predictions.csv").exists()


def test_daily_report_and_matched_dates():
    source = frame()
    rows = pd.concat([source, source.assign(ticker="UPRO")])
    predictions = models.validate(rows, **ARGS, models=("rolling", "joint"))
    last = models.daily_report(predictions)
    assert len(last) == 4 and set(last.ticker) == {"TQQQ", "UPRO"}
    assert "actual_gap" not in last and "actual_intraday" not in last
    diffs = compare(predictions)
    assert (diffs.pairs == 2 * diffs.dates).all()
    missed = compare(predictions.iloc[1:])
    assert (missed.dropped == 1).all()


def test_delayed_label_is_not_used_in_rolling_pairs_or_training():
    rows = frame()
    rows.loc[rows.session == "2022-12-30", "label_available_at"] = pd.Timestamp("2023-02-15", tz="UTC")
    cfg = dict(**ARGS, models=("rolling", "joint"))
    control = models.validate(rows, **cfg)
    rows.loc[rows.session == "2022-12-30", "intraday"] = 0.99
    changed = models.validate(rows, **cfg)
    past = control.session < "2023-02-15"
    pd.testing.assert_frame_equal(control[past], changed[past])
    assert not control.expected_return.equals(changed.expected_return)


def test_future_non_numeric_values_do_not_change_validation():
    rows = frame("2023-04-30")
    cfg = dict(**ARGS, models=("rolling",))
    control = models.validate(rows, **cfg)
    rows["intraday"] = rows.intraday.astype(object)
    rows.loc[rows.target_session >= "2023-03-01", "intraday"] = "sealed"
    pd.testing.assert_frame_equal(control, models.validate(rows, **cfg))


def test_price_forecast_and_errors_stay_in_origin_shares_across_future_split():
    from kttrade import dataset, market, store

    days = market.sessions("2018-01-02", "2023-01-12")

    def run(factor):
        db = store.connect()
        observations = []
        for day in days:
            final = day == days[-1]
            opened = 102 / factor if final else 100.0
            closed = 104 / factor if final else 100.0
            payload = {
                "open": opened,
                "close": closed,
                "low": opened,
                "high": closed,
                "split": factor if final else 1,
                "distribution": 0,
                "volume": 10000,
            }
            observations.append(("TQQQ", day, day + "T21:30Z", payload))
        store.merge(db, "bar", observations, "split-fixture")
        inputs = dataset.build(db, tickers=("TQQQ",), as_of="2023-01-12T23:10Z")
        db.close()
        target = inputs.loc[inputs.target_session == days[-1]].iloc[0]
        assert target.prior_close == 100 / factor and target.raw_prior_close == 100
        return models.validate(inputs, **ARGS, models=("rolling", "unchanged"))

    no_split, split = run(1), run(2)
    pd.testing.assert_frame_equal(no_split, split)
    final = split.loc[split.target_session == days[-1]]
    assert (final.prior_close == 100).all()
    assert (final.open_p50 == 100).all()
    assert np.allclose(losses(final).open_mae, 2.0)
    assert np.allclose(losses(final).close_mae, 4.0)


def test_mixed_availability_precision_csv(tmp_path):
    from kttrade import dataset

    rows = frame()
    rows.loc[1, "label_available_at"] += pd.Timedelta(microseconds=917)
    dataset.export(rows, tmp_path / "features.csv")
    result = models.validate(pd.read_csv(tmp_path / "features.csv"), **ARGS, models=("rolling",))
    pd.testing.assert_frame_equal(result, models.validate(rows, **ARGS, models=("rolling",)))


def test_unknown_event_count_differs_from_monitored_zero(monkeypatch):
    rows = frame()
    rows["event_count"] = 0.0
    rows.loc[rows.session == "2023-01-02", "event_count"] = np.nan
    encoded = []

    def capture(model, y, x, test, steps, seed):
        encoded.extend(test)
        return np.zeros((len(test), 2)), None

    monkeypatch.setattr(forecast, "fit", capture)
    predictions = models.validate(rows, **(ARGS | {"groups": ("no_geo",)}), models=("joint",))
    names = predictions.attrs["manifest"]["fits"][0]["features"]
    assert encoded[0][names.index("event_count_missing")] == 1
    assert encoded[1][names.index("event_count_missing")] == 0
    assert "event_geo_count_missing" not in names


def test_requested_and_observed_coverage_are_distinct():
    summary = models.validate(frame(), **ARGS, models=("rolling",)).attrs["manifest"]
    assert summary["requested_horizons"] == [1, 2, 5]
    assert summary["horizons"] == [1]
    counts = {(r["ticker"], r["horizon"]): r["scored_origins"] for r in summary["coverage"]}
    assert counts["TQQQ", 1] > 0
    assert counts["TQQQ", 2] == counts["UPRO", 1] == 0
