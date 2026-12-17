# KT Auto Trading

Research next-session open and close returns for TQQQ and UPRO. The local data commands require no account and place no orders.

See the [forecasting guide](docs/models.md), [research and paper runbook](docs/operations.md) and [validation report](docs/validation.md).

## Reproduce the offline checks

Install uv and Python 3.12. The initial dependency installation needs package access. On macOS install the OpenMP runtime for LightGBM if needed.

```sh
uv sync --locked --python 3.12
uv run --offline python -m kttrade --help
uv run --offline pytest -q
```

CI runs the same commands with generated fixtures. Keep raw files under `data/`, use a separate SQLite file per feed and basis, and save local reports under `outputs/`. See [Data contract and operating guide](DATA.md) for formats, timing and limitations.

## Example local job

Adapt the input filenames, sessions and database to a complete provider export. The dates below are examples. Schedule the refresh after the 18:00 New York cutoff with the latest completed session as the end date. Stop downstream jobs on any nonzero exit code.

```sh
mkdir -p outputs
uv run --offline python -m kttrade --db research.sqlite events data/events.csv
uv run --offline python -m kttrade --db research.sqlite factors data/factors.csv
uv run --offline python -m kttrade --db research.sqlite refresh data/bars.csv 2020-01-02 2024-12-06 \
  --nav data/TQQQ-historical_nav.csv data/UPRO-historical_nav.csv \
  --overlap 5 --horizons 1 2 5 --export outputs/features.csv
uv run --offline python -m kttrade --db research.sqlite explain UPRO 2024-12-06 gap --x 80 --output outputs/explanation.json
```

Events and factors are optional for the price-only dataset. Explanations require aligned factors. Run a full comparison with `refresh --full` after corporate actions or suspected corrections. The scheduler must supply the intended date range. A successful historical export is no evidence of current data freshness.
