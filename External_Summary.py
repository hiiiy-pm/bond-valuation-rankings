"""Reproduce the external mark comparisons from two anonymized date-level tables.

Run from the supplement folder with Python 3.9+ and its standard library.
The standalone defaults are Data/ and ../../ReplicationResults/ relative to
this file. Explicit --data and --out paths are relative to the working directory.

CVM_Daily.csv summarizes distances to monthly fund accounting marks.
ANBIMA_Daily.csv summarizes distances to five daily indicative marks. The
pre17 sample includes forecasts timestamped strictly before 17:00 local time.
The two windows overlap. Do not pool them or combine sources. Both sources
were previously examined and provide descriptive cross-checks.

Loss is absolute distance in BRL per 1,000 bills. A positive gain means the
new complex model has smaller loss. Each date has equal weight. The fields
wins, losses, ties and differ count bill-date comparisons. The last field
counts distinct predictions within a pair at the declared tolerance.
common4 requires all four forecasts. common3 omits prior from the requirement.
all_market and available_prior select all matched pairs for each comparator.
Distinct maturities and the original price matches cannot be recovered from
the anonymized tables. Some date cells contain just one bill. No identifiers
or quoted price levels are included.
"""
import argparse
import csv
import math
from collections import defaultdict
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
EPS = 1e-6
COHORTS = {
    "common4": ("market", "simple", "prior"),
    "common3": ("market", "simple"),
    "all_market": ("market",),
    "available_prior": ("prior",),
}
CVM_PERIODS = {
    "CVM_2024": ("2024-01-01", "2024-12-31"),
    "CVM_2025": ("2025-01-01", "2025-12-31"),
    "CVM_2026_H1": ("2026-01-01", "2026-06-30"),
    "CVM_2026_JulNov": ("2026-07-01", "2026-11-30"),
    "CVM_2026": ("2026-01-01", "2026-11-30"),
    "CVM_development": ("2025-01-01", "2026-11-30"),
    "CVM_combined": ("2024-01-01", "2026-11-30"),
}
ANBIMA_PERIODS = ("ANBIMA_pre17", "ANBIMA_all")
COUNTS = ("n", "wins", "losses", "ties", "differ")
VALUES = ("mean_complex", "mean_benchmark", "gain")


def require(ok, description):
    if not ok:
        raise ValueError(description)


def load_files(folder):
    cells = defaultdict(dict)
    for name, endpoints in (
        ("CVM_Daily.csv", ("CVM_combined",)),
        ("ANBIMA_Daily.csv", ANBIMA_PERIODS),
    ):
        with (folder / name).open(encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                e, s, b, u = (row[k] for k in ("endpoint", "support", "benchmark", "u"))
                key = (e, s, b)
                require(e in endpoints and b in COHORTS.get(s, ()), key)
                require(date.fromisoformat(u).isoformat() == u and u not in cells[key], (key, u))
                for k in COUNTS:
                    row[k] = int(row[k])
                for k in VALUES:
                    row[k] = float(row[k])
                require(row["n"] > 0 and all(0 <= row[k] <= row["n"] for k in COUNTS), key)
                require(row["wins"] + row["losses"] + row["ties"] == row["n"], key)
                require(all(math.isfinite(row[k]) for k in VALUES), key)
                require(min(row["mean_benchmark"], row["mean_complex"]) >= 0, key)
                require(abs(row["mean_benchmark"] - row["mean_complex"] - row["gain"]) < 1e-7, key)
                cells[key][u] = row
        for e in endpoints:
            for s, benchmarks in COHORTS.items():
                base = cells[(e, s, benchmarks[0])]
                require(len(base) == (19 if e == "CVM_combined" else 5), (e, s))
                for b in benchmarks[1:]:
                    other = cells[(e, s, b)]
                    require(other.keys() == base.keys(), (e, s, b))
                    for u, row in base.items():
                        require(other[u]["n"] == row["n"], (e, s, b, u))
                        require(abs(other[u]["mean_complex"] - row["mean_complex"]) < 1e-7, (e, s, b, u))
    return cells


def summarize(tag, support, benchmark, rows):
    k = len(rows)
    require(k > 1, (tag, support, benchmark))
    gains = [r["gain"] for r in rows]
    total = math.fsum(gains)
    mean_gain = total / k
    omit = [(total - value) / (k - 1) for value in gains]
    mean_b = math.fsum(r["mean_benchmark"] for r in rows) / k
    counts = {c: sum(r[c] for r in rows) for c in COUNTS}
    return dict(
        endpoint=tag, support=support, benchmark=benchmark, n=counts.pop("n"), dates=k,
        mae_complex=math.fsum(r["mean_complex"] for r in rows) / k,
        mae_benchmark=mean_b, gain=mean_gain,
        pct=100 * mean_gain / mean_b if mean_b else "",
        **counts,
        days_positive=sum(g > EPS for g in gains),
        days_negative=sum(g < -EPS for g in gains),
        min_omit=min(omit), max_omit=max(omit),
    )


def run(folder, out):
    cells = load_files(folder)
    results = []
    for tag in (*CVM_PERIODS, *ANBIMA_PERIODS):
        start, end = CVM_PERIODS.get(tag, ("2026-12-10", "2026-12-16"))
        src = "CVM_combined" if tag in CVM_PERIODS else tag
        for support, benchmarks in COHORTS.items():
            for b in benchmarks:
                group = cells[(src, support, b)]
                rows = [row for u, row in sorted(group.items()) if start <= u <= end]
                results.append(summarize(tag, support, b, rows))
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "External_Summary.csv"
    with dest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(f"Reproduced {len(results)} comparisons in {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "Data")
    parser.add_argument("--out", type=Path, default=HERE.parent.parent / "ReplicationResults")
    args = parser.parse_args()
    run(args.data, args.out)
