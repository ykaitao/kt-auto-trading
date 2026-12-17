# Research, verification and paper rehearsal

The public-price run is a development experiment. Keep December 2025 through November 2026 sealed. The broker adapter is disabled by default. The offline commands below do not contact a broker.

## Obtain a better sample before paying

1. Ask an existing authorized provider for a research export of TQQQ and UPRO, plus QQQ and SPY benchmarks. Prefer 2010 onward. [Alpaca historical coverage](https://docs.alpaca.markets/us/docs/about-market-data-api) starts in 2016. Check terms for local retention, derived results and redistribution.
2. Request unadjusted regular-session OHLCV, split ratios, distributions on ex-dates, historical corrections and publication times. Request separate primary listing exchange auction prints, including fallbacks when no auction occurs. A consolidated daily open may come from a different venue. See [NYSE historical data](https://www.nyse.com/market-data/historical).
3. Get sample records for November 27 and 29, 2024 (full and shortened sessions), plus a split date verified by the issuer. Keep the feed ID, time zone, currency, price basis and field definitions. Compare each open and close with the primary auction by symbol and date, record discrepancies in cents and exclude unexplained mismatches from execution tests.
4. Save originals in `~/Documents/kt-trading-private/inbox/`, outside Git. Keep any final-year files separate. Do not share credentials. Use [the import contract](../DATA.md) for conversions and retain checksums for the originals.
5. Require both funds, complete exchange calendar coverage, reconciled actions and a documented release-time policy before accepting a panel. Keep the public-price and verified SQLite databases separate.

## Reproduce a development experiment

Use locally permitted Yahoo daily chart JSON exports covering March 1, 2010 through November 28, 2025 inclusive. Place TQQQ.json, UPRO.json, QQQ.json, SPY.json, %5ETNX.json and %5EVIX.json in a private folder. `kttrade.proxy` expects one chart result per file, with split-adjusted prices, dividends in consistent units, and daily timestamps. It refuses the reserved year. The assumed 18:00 ET availability and current revisions limit historical realism. The TNX yield change is in basis points and VIX moves use log changes. Proxy sessions need not align exactly with stock auctions.

```sh
uv run --offline python -m kttrade.proxy "$RUN" examples/announcements.csv
uv run --offline python -c 'import pandas as pd,sys,hashlib,pathlib; p=pathlib.Path(sys.argv[1]); df=pd.read_csv(p/"development.csv"); df[df.session>="2016-12-01"].to_csv(p/"panel.csv",index=False); print(hashlib.sha256((p/"panel.csv").read_bytes()).hexdigest())' "$RUN"
uv run --offline python -m kttrade.models "$RUN/panel.csv" "$RUN/results" --as-of 2026-12-04 --data-version "$PANEL_HASH"
```

Set RUN to the folder and PANEL_HASH to the printed digest. The first five years train the models. Compare forecasts over the following four years. Keep the fixed price-only LightGBM strategy separate from exploratory comparisons. Generate the ledger with the following Python in the same environment.

```python
import os
from pathlib import Path
import pandas as pd
from kttrade.evaluation import simulate

base = Path(os.environ["RUN"])
ledger, summary = simulate(pd.read_csv(base / "panel.csv"),
                           pd.read_csv(base / "results/predictions.csv"),
                           "lightgbm", "price")
ledger.to_csv(base / "results/ledger.csv", index=False)
print(summary)
```

The six [announcements](../examples/announcements.csv) are a hand-selected smoke sample. Event IDs identify the action. Region identifies its scope, and ticker lists specify assumed exposure. These are hypotheses. The Fed statements use publication times, the European Council statement uses Brussels local time plus a one-hour delivery allowance, and date-only US releases use the end of their local date and become eligible the next midnight. Those are approximate timestamps. Never infer complete news coverage or causal effects from this sample.

## Interpret and freeze

The strategy reserves at most 20% per fund and 35% combined at entry. It uses a buy limit 10% above prior close, prioritizes tickers alphabetically and sells at the closing auction. Enter if mean intraday return exceeds round-trip costs plus 5 bp and the tenth percentile is at least −5%. Model fees of 1 bp, spread of 2 bp and slippage of 2 bp per side. The stress run doubles execution charges while retaining the same signal. Assume 252 sessions per year and zero cash interest for Sharpe. Turnover counts both sides. The passive benchmark can drift after entry. The simulation credits distributions on the ex-date, carries missed exits and tries again next close. A 3% daily loss stops new forecast entries. These are illustrative research defaults.

Only after source verification, use `kttrade.evaluation.freeze` in a clean checkout with an unused private directory, as-of date, independently supplied panel SHA-256, evidence reference, candidate and feature group. Save the returned protocol digest separately. A supervised `evaluate(directory, panel, digest, verified=True)` checks the code, locked protocol and input, logs access before reading outcomes and rejects a second run in that directory. Restrict access to the directory externally. This is an audit log, not tamper-proof storage. Review calibration, risk and failure cases along with the automated screen. Two negative upper confidence bounds for loss differences, positive net return at both cost levels, drawdown within 10% and no residual position only qualify a candidate for further paper review.

## Paper operations

Run `uv run --offline python -m kttrade.rehearsal` for a deterministic fake exchange and a JSON trace. A no-go candidate remains disabled. No real account is needed.

- Use one writer and a dedicated, initially flat paper account. Confirm cash and market calendar. A separate supervised test may supply KT_PAPER_KEY and KT_PAPER_SECRET through a local credential manager. [Alpaca paper](https://docs.alpaca.markets/us/docs/paper-trading) is the only supported remote origin. No command here enables orders.
- Review the day's validated forecast and cash limits first. Submit opening intentions after 07:00 ET and before 09:28. Submit closing intentions after the open and more than ten minutes before the scheduled close, including shortened days. Confirm [broker deadlines](https://docs.alpaca.markets/us/docs/orders-at-alpaca) for the session. Avoid corporate-action days until current share units and venue treatment are verified.
- Monitor the SQLite audit table for alerts. Reconcile after each fill and at close. A halt blocks further submissions. It does not cancel orders. On uncertainty, call `Desk.stop(reason)`, inspect the venue by client ID, resolve outstanding paper orders and exposure manually and reconcile before a supervised restart. A rejected or partial exit can leave exposure. Keep the ledger and never blindly resubmit.
- Restart with the same database and account. Confirm cash, positions and open orders match. Duplicates reuse the persisted client ID. Investigate fee or cash discrepancies before resuming. Archive the sanitized trace, compare against simulated fills and keep live execution out of scope.
