"""Sensitivity to large source prices. Freeze origin covariates and rerun target construction,
initial fitting and chronological calibration, changing only post-origin records."""

from Run import features, load
from episodes import panel, books
from Condition import estimate
from stats import bs, difference
from price_model import pd, read, save


def run(R):
    cases = []

    def records(tag):
        d = load(tag)
        z = load(tag + "_Cash").merge(
            d[["u", "m", "tm", "c"]], on=["u", "m"], how="left", validate="many_to_one"
        )
        z["price"] = z.ticks / 1e8
        z["ratio"] = z.price / z.c
        z["post"] = z.second // 60 > z.tm
        z["panel"] = tag
        if tag == "Edge":
            z = z.merge(
                load("Edge_Keys")[["u", "m"]].assign(heldout=1),
                on=["u", "m"],
                how="left",
                validate="many_to_one",
            )
        cases.append(z.loc[z.ratio > 10])
        return d, z

    train, source = records("CouponTraining")
    test, tape = records("Coupon")
    records("Edge")
    sel = pd.concat(cases)
    save(sel, R / "Extreme_Prices.csv")
    a = []
    counts = []
    for label, traincut, evalcut in [
        ("outcome_only", False, True),
        ("train_and_outcome", True, True),
        ("training_only", True, False),
    ]:
        tr = source.loc[~((source.ratio > 10) & source.post & traincut)]
        te = tape.loc[~((tape.ratio > 10) & tape.post & evalcut)]
        trbank = books(tr)
        data = (
            pd.concat([features(train, trbank)[0], panel(train, trbank, "labels")], axis=1)
            .dropna(subset=["y"])
            .reset_index(drop=True)
        )
        assert len(data) == 1086
        z = estimate(test, books(te), data, features)
        ref = read(R / "Coupon_Prices.csv")
        assert len(z) == 674 and z.y.notna().sum() == 655
        assert (ref[["u", "h", "m"]] == z[["u", "h", "m"]]).all().all()
        p = z[z.y.notna()].copy()
        for comp in ["market", "marketFull", "prior", "common", "noR", "simple"]:
            r = bs(p, difference(p, comp, "complex"))
            a.append(dict(run=label, metric=comp, **r))
        a.append(
            dict(run=label, metric="shareMSE", **bs(p, (p.naiveR - p.R) ** 2 - (p.piR - p.R) ** 2))
        )
        m = p[(p.R > 0) & (p.R < 1) & ((p.prior - p.market).abs() > 1.0e-8)]
        f = (m.y - (m.market + m.prior) / 2) * (m.clean - (m.market + m.prior) / 2) < 0
        counts.append(
            dict(
                run=label,
                mixed=len(m),
                reversals=int(f.sum()),
                changed_quotes=int(((z.complex - ref.complex).abs() > 1e-8).sum()),
            )
        )
    save(pd.DataFrame(a).merge(pd.DataFrame(counts), on="run"), R / "Extreme_Reestimates.csv")
