"""Complete article replication from the supplied origin matrices and cash records."""

import argparse
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True, type=Path)
    a.add_argument("--skip-figures", action="store_true")
    args = a.parse_args()
    root = Path(__file__).resolve().parent
    out = args.out.resolve()
    if out.is_relative_to(root):
        raise ValueError("Select a separate output directory")
    subprocess.run([sys.executable, "-B", str(root / "Run.py"), *sys.argv[1:]], check=True)
    from Run import train, features, book, load
    from Boundary import run
    from Recovery import diagnose

    run(load, book, features, out)
    diagnose(load, book, features, train()[0], out)
    from Influence import run as influence

    influence(out)
    from Ranking import run as rankings

    rankings(out, root / "Data")
    from Margins import run as margins

    margins(out, root / "Data")
    from Tenor import run as tenor

    tenor(out)
    from ExclusionChecks import run as exclusions

    exclusions(out, root / "Data")
    from ExclusionPolicies import run as policy
    from MeanRanges import run as ranges
    from CouponOutliers import run as outliers

    policy(out, root / "Data")
    ranges(out, root / "Data")
    print("Computed disclosure, grouping, matched-sample and mean-gain comparisons", flush=True)
    outliers(out)
    if not args.skip_figures:
        from Figures import produce
        from FigureChannel import plot as channel

        produce(out, out / "Figures")
        channel(out, out / "Figures")
        from Concentration import plot

        plot(out, out / "Figures")
        from MaterialityFigure import plot as chart

        chart(out, out / "Figures")
