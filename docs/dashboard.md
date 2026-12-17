# Offline forecast review

Generate a private, standalone HTML page from one [validation run](models.md). All computations in the browser are local. The page needs JavaScript, no server. Keep it under an ignored directory because it contains the underlying forecasts, outcomes, optional event metadata and any supplied forward records.

```sh
mkdir -p outputs
uv run --offline python -m kttrade.dashboard runs/matrix outputs/review.html
```

Open the generated file directly in a browser. Rebuild it after the source CSVs change. The command requires `predictions.csv`, `scorecard.csv` and `compare.csv` for one validation vintage. A single baseline may have an empty comparison file. Include `manifest.json` to show the input snapshot date. The loader rejects holdout predictions.

- Select a fund, horizon, model and feature set. Scores cover all target dates for that selection. The chart defaults to the most recent 63 and the closing price. Change the range or switch to opens. Click the chart or use the date control to inspect a target. **Worst miss** selects the largest absolute median error across the full series for the chosen price.
- The band spans p10–p90. Compare empirical coverage to 80%. Prices and errors are in dollars per share at forecast cutoff. With a two-for-one split, a $51 target becomes $102 per original share. Adjacent forecasts can have different bases. Profit probability uses the predicted intraday return after the recorded cost.
- Select a model in the table to inspect it. Pinball loss averages return quantiles. The paired differences below pool funds on matched dates. They do not estimate the selected fund alone. A 95% interval crossing zero leaves the direction uncertain.
- Optional `announcements.csv` follows the [events contract](../DATA.md). Evidence lists up to ten recent releases for the fund available at the selected cutoff. This list may include older events outside the model’s input window. Text-only evidence links prevent automatic requests.
- Optional `ledger.csv` supplies a fixed portfolio simulation. Change the strategy to compare ending equity and paths under normal and doubled costs. Forecast filters never rerun a backtest. Use a ledger from the same experiment. The page cannot verify provenance for a ledger without version information.

## Forward journal

Add `--journal-dir outputs/month` to read the independent forward experiment’s `journal.csv`, `summary.csv` and `gaps.csv` from that directory. Otherwise the generator looks alongside the validation files. Journal rows show forecast and target dates, locked forecasts, status, observed prices and signed forecast-minus-outcome errors. A dash means unavailable. Compare coverage and paired error differences against rolling on the same dates in **Tracking window and gaps**. The journal is a snapshot. Generating the page never locks, settles or backfills forecasts.
