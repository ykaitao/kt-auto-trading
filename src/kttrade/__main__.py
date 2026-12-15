"""Local CLI. Never places orders or contacts providers."""

import argparse
import json
from pathlib import Path

from . import attribution, dataset, events, market, store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="research.sqlite")
    sub = parser.add_subparsers(dest="action", required=True)
    for key in ("nav", "events", "factors"):
        sub.add_parser(key).add_argument("path")
    daily = sub.add_parser("refresh")
    daily.add_argument("prices")
    daily.add_argument("start")
    daily.add_argument("end")
    daily.add_argument("--nav", nargs="+")
    daily.add_argument("--tickers", nargs="+", default=["TQQQ", "UPRO"])
    daily.add_argument("--overlap", type=int, default=5)
    daily.add_argument("--full", action="store_true")
    daily.add_argument("--export")
    daily.add_argument("--horizons", type=int, nargs="+", default=[1])
    report = sub.add_parser("explain")
    report.add_argument("ticker")
    report.add_argument("session")
    report.add_argument("window", choices=["gap", "intraday"])
    report.add_argument("--x", type=float, default=80)
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    db = store.connect(args.db)
    importers = {
        "nav": store.import_nav,
        "events": events.import_events,
        "factors": events.import_factors,
    }
    if args.action in importers:
        print(json.dumps(importers[args.action](db, args.path)))
    elif args.action == "refresh":
        for path in args.nav or []:
            print(json.dumps(store.import_nav(db, path)))
        provider = market.CSVProvider(args.prices)
        results = [
            market.refresh(
                db,
                provider,
                t,
                args.start,
                args.end,
                overlap=args.overlap,
                full=args.full,
            )
            for t in args.tickers
        ]
        print(json.dumps(results))
        if not all(r["ready"] for r in results):
            raise SystemExit("market data incomplete")
        if args.export:
            frame = dataset.build(
                db, args.tickers, args.horizons, start=args.start, end=args.end
            )
            if frame.empty or not all(
                (frame.ticker.eq(t) & frame.session.eq(args.end)).any()
                for t in args.tickers
            ):
                raise SystemExit("end must be a session with data available by cutoff")
            print(json.dumps(dataset.export(frame, args.export)))
    elif args.action == "explain":
        result = attribution.run(db, args.ticker, args.session, args.window, args.x)
        args.output.write_text(json.dumps(result, indent=2))
        print(
            f"{args.ticker} {args.session} {args.window}: {result['actual_bp']:.2f} bp. "
            f"Coverage {result['coverage']}%, residual {result['residual']:.2f} bp. "
            f"Candidate drivers {result['selected']}. Associations only."
        )
    db.close()


if __name__ == "__main__":
    main()
