"""Convert local daily chart exports into development-only input. No network access."""

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from . import dataset, events, market, store


def chart(path, symbol, stop):
    result = json.loads(path.read_bytes())["chart"]["result"][0]
    if result["meta"]["symbol"] != symbol or result["meta"]["dataGranularity"] != "1d":
        raise ValueError(f"wrong chart for {symbol}")
    dates = pd.to_datetime(result["timestamp"], unit="s", utc=True).strftime("%Y-%m-%d")
    if not dates.is_unique or not dates.is_monotonic_increasing or max(dates) >= stop:
        raise ValueError(
            "require sorted, unique development dates strictly before holdout"
        )
    quotes = pd.DataFrame(result["indicators"]["quote"][0], index=dates)
    quotes.index.name = "session"
    quotes["ticker"] = symbol
    quotes["basis"] = "split_adjusted"
    quotes["split"] = 1
    quotes["distribution"] = 0.0
    for div in result.get("events", {}).get("dividends", {}).values():
        key = pd.Timestamp(div["date"], unit="s", tz="UTC").date().isoformat()
        if key not in quotes.index:
            raise ValueError("unmatched dividend")
        quotes.loc[key, "distribution"] += div["amount"]
    quotes["available_at"] = [market.cutoff(d).isoformat() for d in dates]
    return quotes


def prepare(directory, announcements, stop="2025-12-01"):
    """Use local split-adjusted daily bars with *assumed* delivery by 18:00 ET."""
    directory = Path(directory)
    bars = {
        s: chart(directory / (s.replace("^", "%5E") + ".json"), s, stop)
        for s in ("TQQQ", "UPRO", "QQQ", "SPY", "^VIX", "^TNX")
    }
    db = store.connect()
    events.import_events(db, announcements)
    records = []
    for ticker, benchmark in (("TQQQ", "QQQ"), ("UPRO", "SPY")):
        fund = bars[ticker]
        path = directory / f"{ticker}-proxy.csv"
        fund.to_csv(path)
        result = market.refresh(
            db, market.CSVProvider(path), ticker, fund.index[0], fund.index[-1]
        )
        print(result)
        if not result["ready"]:
            raise ValueError("incomplete proxy history")
        for prev, day in zip(fund.index, fund.index[1:]):
            for window in ("gap", "intraday"):

                def change(name, prev=prev, day=day, window=window):
                    series = bars[name]
                    start = (
                        series.at[prev, "close"]
                        if window == "gap"
                        else series.at[day, "open"]
                    )
                    end = series.at[day, "open" if window == "gap" else "close"]
                    return (
                        (end - start) * 100
                        if name == "^TNX"
                        else 10000 * math.log(end / start)
                    )

                try:
                    moves = [change(s) for s in (benchmark, "^TNX", "^VIX")]
                except KeyError:
                    continue
                if all(map(math.isfinite, moves)):
                    records.append(
                        [
                            ticker,
                            day,
                            window,
                            *moves,
                            fund.at[day, "available_at"],
                            f"https://finance.yahoo.com/quote/{benchmark}/history/",
                        ]
                    )
    path = directory / "factors.csv"
    pd.DataFrame(
        records,
        columns=[
            "ticker",
            "session",
            "window",
            "benchmark_bp",
            "rate_bp",
            "volatility_bp",
            "available_at",
            "source_url",
        ],
    ).to_csv(path, index=False)
    events.import_factors(db, path)
    frame = dataset.build(db, horizons=(1, 2, 5))
    panel = frame[frame.target_session < stop].dropna(subset=["gap", "intraday"])
    print(dataset.export(panel, directory / "development.csv"))
    return db


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("announcements", type=Path)
    args = parser.parse_args()
    prepare(args.directory, args.announcements)
