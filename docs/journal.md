# Keep a prospective forecast journal

Use a private local folder and a single persistent SQLite file. Run from the repository root after `uv sync --locked --python 3.12`. The workflow is offline and sends no orders.

Prepare two inputs.

- `data/validation.csv` is the fixed dataset export for TQQQ and UPRO. Every target must precede 2025-12-01. The journal selects horizon 1 and requires at least 252 completed pairs per fund. The first successful lock pins its SHA-256 digest. A different file requires a separate journal.
- `data/fresh.csv` is a snapshot of raw regular-session bars starting on or after 2026-12-01. Include both tickers, one row per session and ticker, and the fields `ticker,session,open,high,low,close,volume,split,distribution,basis,available_at`. Set basis to `raw`, split to new shares per old share (normally 1), and available_at to the actual timezone-aware publication time. Verify that the feed uses raw prices and recorded actions. The sealed year is excluded from both files. Price features use only contiguous fresh history. A missing 20-session volatility is flagged by `short_history` and filled from training medians.

## Daily routine

After 18:00 New York time, update the fresh file through today's close. Save the next trading session's predictions before it opens.

```bash
uv run --offline python -m kttrade.journal --db data/journal.sqlite --out data/journal lock --training data/validation.csv --bars data/fresh.csv
```

A morning catch-up before the next open uses the previous trading evening's cutoff and records the actual lock time. The snapshot must contain only bars available by the cutoff. Holidays and early closes follow the exchange calendar. A second lock for the same target leaves all six records unchanged. Missed dates cannot be filled retroactively through the CLI.

After the target close, refresh the bars and score the recorded forecasts.

```bash
uv run --offline python -m kttrade.journal --db data/journal.sqlite --out data/journal settle --bars data/fresh.csv
uv run --offline python -m kttrade.journal --db data/journal.sqlite --out data/journal export
```

Both lock and settle refresh the exports. The last command rebuilds them independently. Settlement records the first observation and appends subsequent price or split corrections with a newer publication timestamp. Even a newer publication with identical prices advances the latest timestamp. A delayed older correction cannot override it. Conflicting values at the same timestamp are rejected. SQLite is the record of truth. Keep backups. Append-only behavior applies to the application, not arbitrary edits by the file owner.

## Upgrade an existing journal

For journals created before the separate training digest was recorded, take a backup. Verify the original training file against the independently recorded SHA-256 from that run. The combined input hash alone cannot establish which training file was used. If the original digest is unavailable, start a separate journal. Otherwise run this once from Python in the project environment, supplying that digest.

```python
import sqlite3
from contextlib import closing
from kttrade.journal import migrate_training

with closing(sqlite3.connect("data/journal.sqlite")) as db:
    migrate_training(db, "data/validation.csv", "replace-with-original-sha256")
```

The migration checks file bytes and preserves all forecasts and settlements. For already settled targets, replay the newest available bar snapshot to register any unchanged publications that the previous version did not retain.

## Read the results

- `journal.csv` shows each locked forecast, cutoff, actual lock time, model version, combined input hash, p10/p50/p90 prices and the latest settlement. Errors are median forecast minus realized price. Multiply raw actuals by the target split to compare one share held at the cutoff. Coverage counts prices inside the inclusive p10–p90 interval.
- `summary.csv` uses a trailing calendar month ending at the later of the last session opened and the latest locked target, starting no earlier than the first locked target. Check expected, locked, settled and paired counts before interpreting results. Negative MAE deltas favor the model over rolling on identical settled dates. A month is a small sample.
- `gaps.csv` lists all missed locks since the first target and closed sessions awaiting actuals. Pending sessions are excluded from error metrics.

Unchanged repeats the last close. Rolling uses the last 252 eligible pre-seal return pairs. LightGBM uses the same price-feature quantile adapter as validation with seed 42 and dependence estimated on a separate historical calibration block of up to 252 observations. When that block is too short the model uses centered historical pairs and reports `calibration_n=0`. The price-only models stay on fixed historical training data throughout the trial. Profit probabilities assume 10 basis points in round-trip costs. These are estimates for observation only.
