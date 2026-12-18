"""One entry point for the FRL paper. Run from any directory after extraction."""
import argparse
from pathlib import Path
import os
import sys
import subprocess
import pandas as pd

ROOT = Path(__file__).resolve().parent


def compare(result, reference):
    a = pd.read_csv(result, float_precision="round_trip")
    b = pd.read_csv(reference, float_precision="round_trip")
    if result.name == "path.csv":
        # Equal-gain dates may exchange ranks without changing the curve.
        a = a.drop(columns="day_at_rank")
        b = b.drop(columns="day_at_rank")
    if result.name in ["joint.csv", "outlier_joint.csv"]:
        a = a.drop(columns="deleted")
        b = b.drop(columns="deleted")
    pd.testing.assert_frame_equal(a, b, check_dtype=False, check_exact=False, rtol=1e-8, atol=1e-5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--quick", action="store_true", help="Use saved quotes for legacy exercise. The historical panels and outlier check still refit.")
    args = parser.parse_args()
    from DataFiles import check_all
    check_all()
    base = args.out.resolve()
    if base.is_relative_to(ROOT):
        raise ValueError("Select an output directory outside the replication folder.")
    dest = base / "FRL"
    basefit = base / "Base"
    dest.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        env[k] = "1"

    def call(script, out, *opts):
        print("Running", script, flush=True)
        subprocess.run([sys.executable, "-B", str(ROOT/script), "--out", str(out), *opts], env=env, check=True)

    if args.quick:
        call("FRL.py", dest)
    else:
        call("Replicate.py", basefit, "--skip-figures")
        call("FRL.py", dest, "--prices", str(basefit))
    call("Retention.py", dest, *([] if args.quick else ["--prices", str(basefit)]))
    for file in ("DateControls.py", "ExtremeControls.py"):
        call(file, dest)
    for file in ("summary.csv", "tickets.csv", "joint.csv", "date_controls.csv", "path.csv", "outlier_joint.csv"):
        compare(dest/file, ROOT/"Reported"/file)
    for label in ("summary", "crossings", "checks", "floors", "intervals", "path", "cases"):
        name = "retention_"+label+".csv"
        compare(dest/name, ROOT/"Reported"/name)
    if not args.quick:
        for k in ["Ranking_Counts", "Margin_Counts", "Price_Coverage", "Grouping_Counts", "Block_Contrasts", "Coupon_Example", "Coupon_Evaluation", "Matched_Gains", "Size_Sensitivity"]:
            compare(basefit/(k+".csv"), ROOT/"Reported"/"Base"/(k+".csv"))
    hist = base/"History"
    call("HistoryTest.py",hist)
    call("Rotation.py",hist)
    for f in sorted((ROOT/"Reported"/"History").glob("*.csv")):
        compare(hist/f.name,f)
    inst=base/"Institution"
    call("Institutional.py",inst,"--history",str(hist))
    call("InstitutionAudit.py",inst)
    tables=sorted((ROOT/"Reported"/"Institution").glob("*.csv"))
    assert len(tables)==24
    for f in tables:
        compare(inst/f.name,f)
    daily=base/"Daily"
    call("DailyPanel.py",daily)
    call("DailyStats.py",daily,"--cases",str(inst/"Cases.csv"),"--extra",str(daily/"Supplement.csv"))
    call("FailureGroups.py",daily)
    call("WindowSelection.py",daily)
    tables=sorted((ROOT/"Reported"/"Daily").glob("*.csv"))
    assert len(tables)==20
    for f in tables:
        compare(daily/f.name,f)
    timing=base/"Timing"
    call("TimingTapes.py",timing,"--cases",str(inst/"Cases.csv"),"--extra",str(daily/"Supplement.csv"))
    call("TimingStats.py",timing)
    tables=sorted((ROOT/"Reported"/"Timing").glob("*.csv"))
    assert len(tables)==8
    for f in tables:
        compare(timing/f.name,f)
    paired=base/"Paired"
    call("PairInputs.py",paired)
    call("PairFit.py",paired)
    for script in ["PairReplay.py","PairCash.py"]:
        call(script,paired,"--cases",str(timing/"ClockCases.csv"))
    call("PairStats.py",paired)
    tables=sorted((ROOT/"Reported"/"Paired").glob("*.csv"))
    assert len(tables)==5
    for f in tables:
        compare(paired/f.name,f)
    call("TrainingRun.py",base/"Training","--paired",str(paired),"--cases",str(timing/"ClockCases.csv"))
    call("PublicationFigures.py",base/"Figures","--results",str(base))
    for item in ["Fig1","Fig2","Fig3","Omission","Floors","Bounds"]:
        assert (base/"Figures"/(item+".pdf")).stat().st_size>0
    print("Verified numerical results, timing, paired valuations, refits and six figures.",flush=True)


if __name__ == "__main__":
    main()
