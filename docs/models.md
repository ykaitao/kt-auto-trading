# Reproduce the forecast comparison

Run from the repository root after `uv sync --locked --python 3.12`. Export the point-in-time dataset with horizons 1, 2 and 5 to a private CSV. Give the runner only validation inputs. Set `--as-of` to the fixed, inclusive date of the research snapshot even when its holdout is stored separately. Use a stable digest of the inputs as the data version.

```bash
uv run --offline python -m kttrade.models data/validation.csv runs/matrix \
    --data-version "$DATA_HASH" --as-of 2026-12-04 --cost-bps 10 --seed 42
```

For a fast single-model test append `--horizons 1 --groups price --models rolling joint`. Replace `joint` with `unchanged`, `arima`, `lightgbm` or `separate` to compare each adapter with rolling. The full matrix includes all six. Reference models and ARIMA run only once per ticker and horizon.

## Information available at each forecast

- Input fields include ticker, session, target_session, cutoff, label_available_at, horizon, prior_close, gap, intraday and numeric features. Use ISO dates and timezone-aware timestamps. The dataset supplies `raw_prior_close` observed at the cutoff alongside `prior_close` adjusted for future splits to build return labels. Forecasts, their exported `prior_close` and price errors use **one share at the forecast cutoff** throughout. A 2-for-1 split with a $51 target open is scored as $102 per original share. For custom inputs without `raw_prior_close`, supply the unadjusted cutoff price in `prior_close`. Never use the forecast report as raw execution quotes. All price features must start with `px_`, including `px_volatility`. Keep explanations based on realized moves outside the input features.
- Target sessions from 2025-12-01 through 2026-11-30 are reserved in this example. The validation runner filters by target date before accessing labels. Late outcomes still unknown at the end of validation are excluded. The CLI has no holdout switch. Only a separate frozen evaluation with logged access should call `holdout(frame, frozen=True, ...)`. The flag is a guard against mistakes. Storage access and audit logging belong to the evaluation workflow.
- After five calendar years, fit an expanding training set at the first forecast cutoff of each target month. Include only earlier origins whose paired labels have arrived. With multiple horizons each horizon has its own model and availability filter. Lagged inputs may refresh each evening. Refit, imputation and error calibration occur monthly. Keep gaps in the session sequence visible in source quality reports. ARIMA treats successive input rows as equally spaced.
- `price` uses only price features. `nav` adds NAV. `events` adds all event features to price. `all` uses all three families. Compare it against `no_geo`, which drops all `event_geo_` columns while retaining NAV and other events. Check the actual column lists and missing rates before interpreting effects. Missing values use training medians and zero for entirely absent columns. Every event feature has a missingness indicator so a confirmed zero count stays distinguishable from missing coverage. The no_geo run excludes geopolitical indicators too. Unsupported features cannot establish incremental value.

## Forecast interpretation

`unchanged` fixes both prices at the prior close, giving a degenerate distribution. `rolling` uses the last 252 observable paired returns at each cutoff. AutoARIMA fits each return separately and forecasts the month in one pass. The forests share fixed tree settings, using two independent fits or one joint fit. LightGBM fits seven quantiles per target. No hyperparameter search uses the test year.

For point forecasts, add each of the last 252 available pairs of out-of-fold errors to the predicted returns. For LightGBM, pair draws using historical error ranks and interpolate the sorted quantile curves with tails capped at p2.5 and p97.5. Until 40 prior errors are available, use centered historical training pairs and flag those forecasts as uncalibrated. The flag records data sufficiency, not guaranteed coverage.

Each scenario implies `open = prior_close × exp(gap)` and `close = open × exp(intraday)`. The daily report gives marginal p10, p50 and p90 prices. `expected_return` and `p10_return` are simple intraday returns before costs. `p_profit` is the share of scenarios beating the configured round-trip cost. These are research estimates.

## Read the run directory

| Output | Interpretation |
| --- | --- |
| `manifest.json` | Requested horizons, observed horizons, scored origins per fund and requested horizon (zero means missing coverage), split bounds, actual fold dates, training sizes, latest label availability, model settings, versions, seed, elapsed fit times, warnings and excluded label counts. A fit exception fails the run. |
| `predictions.csv` | Matched historical forecasts and realized outcomes. Never feed the two `actual_` columns to a strategy. |
| `report.csv` | Latest scored example per ticker, horizon and variant, without outcomes. These historical examples are unsuitable as current trade signals. |
| `scorecard.csv` | Rank by mean pinball loss over both log returns and p10, p50 and p90. Inspect each ticker and horizon separately. The high regime exceeds median training volatility. Compare raw point and scenario-median price MAE in dollars, mean point-return MAE in basis points, 80% coverage and width, Brier score and five-bin absolute calibration error. |
| `compare.csv` | Challenger minus reference pinball loss on matching ticker-dates. Negative favors the challenger. Compare joint against separate, feature additions against price, and all against no_geo. |

The paired bootstrap averages matched funds within each date and resamples 500 circular sequences of consecutive date blocks. Use at least the forecast horizon or five dates per block, then double that length for sensitivity. The 95% intervals are unavailable with fewer than two blocks. This exploratory matrix does not correct for multiple comparisons.

For a one-session candidate, retain rolling unless the upper bound of the loss difference against rolling is below zero at both block lengths. Check stability across funds and regimes, calibration, event coverage and net costs before nominating a challenger. Record the selected configuration and limitations before any separate holdout run.
