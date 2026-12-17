"""Package a validation run as one private, offline, interactive HTML document."""

import argparse
import csv
import json
import math
from datetime import date, datetime
from importlib.resources import files
from pathlib import Path


def _rows(path, optional=False):
    if optional and not path.exists():
        return
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def _num(value):
    x = float(value)
    if not math.isfinite(x):
        raise ValueError("nonfinite metric")
    return x


def _time(value):
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("timezone missing")
    return int(dt.timestamp() * 1000)


def _identity(row):
    return row["ticker"], int(row["horizon"]), row["model"], row["group"]


def _prices(row, log_return, name):
    prices = [_num(row[f"{name}_p{p}"]) for p in (10, 50, 90)]
    if prices != sorted(prices):
        raise ValueError("unordered price band")
    prices.append(_num(row["prior_close"]) * math.exp(log_return))
    return prices


def _journal(folder):
    def select(filename, fields):
        return [
            {k: r[k] for k in fields.split()}
            for r in _rows(folder / filename, optional=True)
        ]

    return {
        "journal": select(
            "journal.csv",
            "ticker session target_session model status locked_at open_p50 close_p50 actual_open actual_close open_error close_error open_covered close_covered",
        ),
        "summary": select(
            "summary.csv",
            "ticker model start end paired missed missing_actual open_mae close_mae open_coverage close_coverage open_mae_delta close_mae_delta",
        ),
        "gaps": select("gaps.csv", "ticker target_session model status"),
    }


def read_run(folder, journal_dir=None):
    """Read only scored validation records, never unscored inputs or trade secrets."""
    folder = Path(folder)
    variants = {}
    versions = set()
    metrics = (
        "pinball",
        "mae_bps",
        "open_mae",
        "close_mae",
        "open_coverage",
        "close_coverage",
        "feature_missing",
    )
    for row in _rows(folder / "scorecard.csv"):
        if row["regime"] != "all":
            continue
        versions.add(row["data_version"])
        key = _identity(row)
        if key in variants:
            raise ValueError("duplicate scorecard")
        variants[key] = {
            **dict(zip(("ticker", "horizon", "model", "group"), key)),
            **{field: _num(row[field]) for field in metrics},
            "n": int(row["n"]),
            "points": [],
        }
    if not variants:
        raise ValueError("no overall validation scores")
    for row in _rows(folder / "predictions.csv"):
        if row["split"] != "validation":
            raise ValueError("dashboard requires validation predictions")
        versions.add(row["data_version"])
        gap = _num(row["actual_gap"])
        intraday = _num(row["actual_intraday"])
        variants[_identity(row)]["points"].append(
            {
                "day": date.fromisoformat(row["target_session"]).isoformat(),
                "at": _time(row["cutoff"]),
                "open": _prices(row, gap, "open"),
                "close": _prices(row, gap + intraday, "close"),
                "prob": _num(row["p_profit"]),
                "cost": _num(row["cost_bps"]),
                "calibrated": row["calibrated"].lower() == "true",
            }
        )
    for series in variants.values():
        points = series["points"]
        points.sort(key=lambda p: p["day"])
        if (
            not points
            or len(points) != series["n"]
            or len({p["day"] for p in points}) != len(points)
        ):
            raise ValueError("missing or duplicate target sessions")
    comparisons = []
    for row in _rows(folder / "compare.csv"):
        versions.add(row["data_version"])
        comparisons.append(
            {
                **{
                    field: row[field]
                    for field in (
                        "model",
                        "group",
                        "reference_model",
                        "reference_group",
                    )
                },
                **{
                    field: _num(row[field]) if row[field] else None
                    for field in ("horizon", "block", "dates", "delta", "low", "high")
                },
            }
        )
    if len(versions) != 1:
        raise ValueError("mixed data versions")
    manifest_path = folder / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    if manifest and (
        manifest["data_version"] not in versions or manifest["split"] != "validation"
    ):
        raise ValueError("manifest does not match validation run")
    events = [
        {
            "id": r["event_id"],
            "type": r["category"],
            "region": r["region"],
            "assets": [t.strip() for t in r["tickers"].split("|")],
            "at": _time(r["available_at"]),
            "occurred": _time(r["occurred_at"]),
            "source": r["source_url"],
        }
        for r in _rows(folder / "announcements.csv", optional=True)
        if r["category"] != "coverage"
    ]
    ledger = []
    for row in _rows(folder / "ledger.csv", optional=True):
        if row["rule"] not in {"forecast", "cash", "hold", "intraday"} or _num(
            row["stress"]
        ) not in {1, 2}:
            raise ValueError("unexpected strategy or stress level")
        ledger.append(
            {
                "rule": row["rule"],
                "stress": _num(row["stress"]),
                "day": date.fromisoformat(row["session"]).isoformat(),
                "equity": _num(row["equity"]),
            }
        )
    return {
        **_journal(Path(journal_dir) if journal_dir else folder),
        "version": versions.pop(),
        "asOf": manifest.get("as_of"),
        "variants": list(variants.values()),
        "comparisons": comparisons,
        "events": sorted(events, key=lambda e: -e["at"]),
        "ledger": sorted(ledger, key=lambda entry: entry["day"]),
    }


def render(folder, journal_dir=None):
    data = json.dumps(
        read_run(folder, journal_dir), allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    assets = files("kttrade").joinpath("web")
    html = assets.joinpath("dashboard.html").read_text(encoding="utf-8")
    for name in ("css", "js"):
        html = html.replace(
            f"@@{name}@@",
            assets.joinpath("dashboard." + name).read_text(encoding="utf-8"),
        )
    return html.replace("@@data@@", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--journal-dir", type=Path)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".html":
        parser.error("output must end in .html")
    try:
        page = render(args.run_dir, args.journal_dir)
    except (KeyError, ValueError, OSError) as exc:
        parser.error(f"invalid validation run: {exc}")
    args.output.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
