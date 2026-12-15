# Data contract and operating guide

## Inputs and rights

[ProShares downloads](https://www.proshares.com/resources/data-downloads) supply daily fund valuations. The local snapshots inspected on 2026-12-15 contained 4,232 unique [TQQQ](https://www.proshares.com/our-etfs/leveraged-and-inverse/tqqq) dates from 2010-02-09 and 4,391 unique [UPRO](https://www.proshares.com/our-etfs/leveraged-and-inverse/upro) dates from 2009-06-23. Both end on 2026-12-04. A read-only import into an empty in-memory database inserted all 8,623 rows and replay inserted none.

| Field | Meaning |
| --- | --- |
| Date | Valuation date, MM/DD/YYYY |
| ProShares Name, Ticker | Fund name and exchange symbol |
| NAV, Prior NAV | Current and previous net asset values in USD per share |
| NAV Change (%), NAV Change ($) | Percentage points and USD per share |
| Shares Outstanding (000) | Shares in thousands |
| Assets Under Management | Total USD |

Prior NAV is not an opening trade. The NAV CSV lacks historical publication times. Unknown releases become available at retrieval only. Historical NAV features may therefore be entirely missing.

Use a locally authorized market export. Public daily bars, including Yahoo chart data, serve only as research proxies. No right to redistribute is assumed for prices, valuations or news. Review the applicable provider terms before obtaining, using or sharing data. Keep raw snapshots and event text outside Git. Record the original feed, rights, coverage and assumptions in a local manifest. No paid or verified auction feed is bundled.

Opening and closing targets ideally use primary-listing regular-session auction prints. To qualify a provider compare both prices on an ordinary session and a shortened session per ticker against official prints on the same share basis. Record source, feed entitlement, timestamps, discrepancies, splits and distributions. Official figures and historical release vintages are unverified. Keep the final holdout sealed until verified data is available.

## Market CSV and time

```csv
ticker,session,open,high,low,close,volume,split,distribution,available_at,basis
UPRO,2024-11-29,50,52,49,51,100000,2,0.15,2024-11-29T18:05:00Z,raw
```

Fields are USD per share, volume in shares, new shares per old share (1 for no split) and cash distribution per share on the ex-date (0 for none). Use raw prices for simulated executions. For split-adjusted research bars specify `split_adjusted` and set split to 1, preserving an independent action record outside this series. Never apply the same split twice. Do not blend dividend-adjusted prices with cash distributions.

Session dates use the [US regular equity schedule](https://www.nyse.com/trade/hours-calendars) via XNYS for 2005–2035, including holidays and early closes. Require a completed session and an offset-aware first availability at or after close. Use a documented proxy time only for explicitly exploratory studies. On 2024-11-29 the close was 18:00 UTC. The fixed forecast cutoff at 18:00 America/New_York maps to 23:00 UTC on 2024-03-08 and 22:00 UTC on 2024-03-11.

The adapter pages over a snapshot, compares new sessions plus five overlapping sessions by default and requests older gaps. Supply one snapshot per import and feed revisions in chronological order. A provider implements `page(ticker,start,end,token)` returning records and the next token or None. Interrupted downloads cannot commit partial pages. Inspect reported source, coverage, stale endpoint, missing sessions, rejects and counts. A refresh blocks export for missing required prices, stale endpoints or rejects. NAV is optional. SQLite schema v1 preserves the payload, source filename, SHA-256, retrieval and effective availability timestamps per series, ticker and key. Each import is one transaction. Back up the database before replacing an input feed.

## Event evidence and model features

```csv
event_id,category,region,tickers,occurred_at,available_at,source_url,actual,expected,surprise,standardized_surprise
example-1,geopolitics,US,TQQQ|UPRO,2024-11-29T15:00Z,2024-11-29T15:12Z,https://example.org/event,,,,
```

Use one stable ID per event and list affected tickers separated by pipes. Record separate occurrence and first public times, and a link to the original announcement. Import corrections as later snapshots with the same ID and ticker set. A changed ticker set rejects the entire event import. To repair incorrect scope rebuild a separate database from corrected snapshots. Categories include geopolitics, macro, earnings, fund, other and coverage. For geopolitical events use local, US, global or a country code as the region. Preserve more specific metadata such as affected markets or policy type in extra columns. Use coverage records only when a complete window between successive cutoffs has actually been monitored. Without coverage, no observations means unknown. A positive count in a partial window is a lower bound.

Only the following features are eligible for model input.

- `px_return` and `px_volatility` use split-comparable log price changes and a 20-session population standard deviation. `px_volume` is reported volume.
- `nav_return` is the last available NAV change as a decimal.
- `event_count` and `event_recency_hours` describe non-geopolitical releases since the previous cutoff. Surprise defaults to actual minus expected. Only externally standardized, point-in-time surprises are summed into `event_surprise` to avoid mixing units.
- `event_geo_count`, `event_geo_local`, `event_geo_us`, `event_geo_global` and `event_geo_recency_hours` capture geopolitical news separately. Compare the same rows with the whole geopolitical group included and excluded.

Outcomes use the first published price and action snapshot for each session. Later corrections remain queryable and affect predictors only at cutoffs that know the correction. Each observation has an origin, cutoff and target session. For horizon h, divide the known close by intervening split ratios to obtain the target-basis reference. Gap equals log(target open / reference) and intraday equals log(target close / target open). Target-basis prices, future actions, outcomes and label timestamps are **evaluation only**. Do not train on rows whose labels are unavailable at fit time. Missing intervening prices yield pending labels. Export writes a companion JSON manifest with a dataset hash, feature list, row count and missing outcomes.

## Retrospective attribution

```csv
ticker,session,window,benchmark_bp,rate_bp,volatility_bp,available_at,source_url
UPRO,2024-11-29,intraday,10,1,3,2024-11-29T18:15Z,https://example.org/factors
```

Provide a benchmark return for the same gap or intraday window in log basis points, a rate change in basis points and a volatility change in the same documented units across observations. Use an explicitly identified proxy for benchmark windows lacking native observations. Do not silently substitute a daily move for a missing overnight value. The example is synthetic. At least five earlier eligible sessions and a target row are needed.

Fit a no-intercept linear regression on earlier known sessions, retaining the first varying representative of factors with absolute correlation at least 0.95. Rank signed contributions by magnitude and stop at the first prefix satisfying `100 × (1 − |residual| / |actual|) ≥ x`. Offsetting contributions can yield negative coverage or a missed threshold. Below 0.01 bp leave coverage undefined. The JSON report distinguishes selected and full residuals, includes candidate events matched by occurrence and links the factor evidence. These associations are neither causal proof nor out-of-sample R². Never feed retrospective attribution into forecasts.
