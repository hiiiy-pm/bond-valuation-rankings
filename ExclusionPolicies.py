"""Retrospective pricing comparisons with fixed forecasts and alternative removal rules.
All registration and price data come from the distributed research inputs.
"""

from price_model import pd, np, read, save
from Margins import TOLERANCES
from stats import bs
from itertools import product

KEY = ["panel", "u", "m", "h"]
PANELS = ["Development", "Transfer", "Coupon", "Edge"]


def circle_removal(z, w, r, mid, sg, tau):
    # Control: delete a continuous circular window with uniform starts among all large units.
    # Strict opposing absolute-error lead > tau. Integrate affine segments exactly.
    keep = w.sum() - w[r].sum()
    large = w > 1000
    x = w[large].astype(float)
    B = w[r].sum()
    V = x.sum()
    if B == V:
        return float(sg * (np.average(z[~r], weights=w[~r]) - mid) < -tau / 2)
    x2 = np.r_[0.0, np.cumsum(np.tile(x, 2))]
    a2 = np.r_[0.0, np.cumsum(np.tile((z[large] - mid) * x, 2))]
    pts = np.unique(np.r_[0.0, V, x2[(x2 > 0) & (x2 < V)], x2[(x2 > B) & (x2 < V + B)] - B])
    val = (
        sg * ((z - mid) @ w - np.interp(pts + B, x2, a2) + np.interp(pts, x2, a2)) + keep * tau * 0.5
    )
    lo = np.minimum(val[1:], val[:-1])
    hi = np.maximum(val[1:], val[:-1])
    prob = np.where(
        hi < 0, 1.0, np.divide(-lo, hi - lo, out=np.zeros_like(hi), where=hi != lo).clip(0, 1)
    )
    return np.diff(pts) @ prob / V


def min_share(z, w, r, mid, sg, tau, eps):
    # Maximum signed distance removed at each attainable quantity, pruning dominated states.
    score = sg * (z - mid) + tau / 2 + eps
    goal = score @ w
    cost = np.array([0])
    benefit = np.zeros(1)
    for b, q in zip(score[r], w[r]):
        if b <= 0:
            continue
        c = np.r_[cost, cost + q]
        v = np.r_[benefit, benefit + b * q]
        j = np.lexsort((-v, c))
        c, v = c[j], v[j]
        take = np.r_[True, v[1:] > np.maximum.accumulate(v[:-1])]
        cost, benefit = c[take], v[take]
    idx = np.flatnonzero((benefit > goal) & (cost < w.sum()))
    return cost[idx[0]] / w[r].sum() if len(idx) else np.nan


def policies(REP, DATA):
    rows = []
    margins = []
    screens = []
    cross = []
    for panel in PANELS:
        frame = read(REP / (panel + "_Prices.csv"))
        cash = (
            read(DATA / (panel + "_Cash.csv"))
            .query('part=="N" and ticks>0 and qty>0')
            .sort_values(["second", "ticks", "qty"])
        )
        book = {
            (i, j): g[["second", "qty", "ticks"]].to_numpy(np.int64).T
            for (i, j), g in cash.groupby(["u", "m"])
        }
        gap = (frame.market - frame.prior).abs() * frame.dv
        for tau in TOLERANCES:
            a = gap > tau
            screens.append(
                dict(
                    panel=panel,
                    tau=tau,
                    origins=len(frame),
                    same_quote=int(((frame.market - frame.prior).abs() <= 1e-8).sum()),
                    no_prior=int((frame.eligible == 0).sum()),
                    gap_pass=int(a.sum()),
                    priced_pass=int((a & frame.y.notna()).sum()),
                )
            )
        for p in frame.itertuples(index=False):
            if not np.isfinite(p.y):
                continue
            t, w, k = book[p.u, p.m]
            before = t < 60 * (p.tm + 1)
            seen = before & (w > 1000)
            q = w[~before]
            ticks = k[~before]
            z = (ticks * 1e-8 - p.c) * 1000.0
            r = (q > 1000) & np.isin(ticks, k[seen])
            y = np.average(z, weights=q)
            assert abs(y - p.dv * p.y) < 1e-5 and abs(q[r].sum() / q.sum() - p.R) < 1e-10
            if not r.any():
                continue
            a, b = p.market * p.dv, p.prior * p.dv
            mid = (a + b) / 2
            sg = np.sign(y - mid)
            eps = 1.0e-8 * p.dv
            key = dict(panel=panel, u=p.u, m=p.m, h=p.h)
            if r.all():
                continue
            if abs(a - b) <= eps or abs(y - mid) <= eps:
                continue

            def gain(x):
                return abs(x - a) - abs(x - b)

            clean = np.average(z[~r], weights=q[~r])
            assert abs(clean - p.dv * p.clean) < 1e-5
            fl = int((y - mid) * (clean - mid) < 0)
            adv = min(abs(gain(y)), abs(gain(clean))) if fl else 0.0
            # For one affordable registration, separate (i) a decrease in signed D,
            # (ii) a VWAP move in the losing direction and (iii) a smaller error lead.
            elig = r & (2 * q <= q[r].sum())
            new = y + q[elig] * (y - z[elig]) / (q.sum() - q[elig])
            press = np.any((z[elig] - mid) * sg > 0)
            toward = np.any((new - y) * sg < -1e-7)
            lead = np.any((gain(y) - gain(new)) * np.sign(gain(y)) > 1e-7)
            note = dict(
                **key,
                K=p.K,
                R=p.R,
                q_remain=q[~r].sum(),
                rest_large=int((q[~r] > 1000).any()),
                price_count=len(np.unique(ticks[~r])),
                full=fl,
                T=adv,
                gap=abs(a - b),
                afford=int(elig.any()),
                pressure=int(press),
                towards_loser=int(toward),
                reduces_error_advantage=int(lead),
                signed_before=gain(y),
                signed_after=gain(clean),
            )
            rows.append(note)
            # C and last pre-decision large-second mean L are both available by the decision minute.
            last = (k[seen & (t == t[seen].max())] * 1e-8 - p.c).mean() * 1000
            for arm, A, B in [("v_f", a, b), ("C_L", 0.0, last), ("v_C", a, 0.0), ("v_L", a, last)]:
                m = (A + B) / 2
                if abs(A - B) <= eps or abs(y - m) <= eps:
                    continue
                switched = (y - m) * (clean - m) < 0
                val = min(abs(A - B), 2 * abs(y - m), 2 * abs(clean - m)) if switched else 0.0
                minimum = min_share(z, q, r, m, np.sign(y - m), 0, eps)
                cross.append(
                    dict(
                        **key,
                        arm=arm,
                        gap=abs(A - B),
                        full=int(switched),
                        T=val,
                        half=int(minimum <= 0.5),
                    )
                )
            for tau in TOLERANCES:
                eligible = abs(gain(y)) > tau
                ctrl = circle_removal(z, q, r, mid, sg, tau) if eligible else 0.0
                minimum = min_share(z, q, r, mid, sg, tau, eps) if eligible else np.nan
                margins.append(
                    dict(
                        **key,
                        tolerance=tau,
                        full=int(adv > tau),
                        half=int(minimum <= 0.5),
                        whole=minimum,
                        equal=ctrl,
                        room=int(abs(a - b) > tau),
                        initial=int(eligible),
                        support=int(note["rest_large"]),
                    )
                )
    d = pd.DataFrame(rows)
    save(d, REP / "Registration_Effects.csv")
    counts = (
        d.groupby("panel")
        .agg(
            n=("u", "size"),
            affordable=("afford", "sum"),
            signed_numerator=("pressure", "sum"),
            towards_loser=("towards_loser", "sum"),
            error_advantage=("reduces_error_advantage", "sum"),
        )
        .reset_index()
    )
    save(counts, REP / "Registration_Counts.csv")
    v = pd.DataFrame(margins)
    reference = read(REP / "Margin_Cases.csv")
    both = v.merge(reference, on=KEY + ["tolerance"], suffixes=("_new", ""), validate="1:1")
    assert len(both) == len(v) == len(reference)
    assert (both.full_new == both.full).all() and np.allclose(
        both.whole_new, both.whole, equal_nan=True
    )
    save(v, REP / "Block_Cases.csv")
    summary = (
        v.groupby(["panel", "tolerance"])
        .agg(
            mixed=("u", "size"),
            mixed_gap_pass=("room", "sum"),
            initial_pass=("initial", "sum"),
            full=("full", "sum"),
            whole_half=("half", "sum"),
        )
        .reset_index()
    )
    screen = pd.DataFrame(screens).merge(
        summary.rename(columns={"tolerance": "tau"}), on=["panel", "tau"]
    )
    screen = screen.merge(
        reference.groupby(["panel", "tolerance"])
        .half_fraction.sum()
        .reset_index()
        .rename(columns={"tolerance": "tau"}),
        on=["panel", "tau"],
    )
    screen["additional_screened"] = screen.origins - screen.same_quote - screen.gap_pass
    # Use the documented numerical convention when classifying effectively equal forecasts.
    screen.loc[screen.tau == 0, "additional_screened"] = 0
    save(screen, REP / "Decision_Screen.csv")
    c = pd.DataFrame(cross)
    save(c, REP / "Anchor_Cases.csv")
    summary = (
        c.groupby(["panel", "arm"])
        .agg(
            n=("u", "size"),
            gap50=("gap", lambda a: (a > 50).sum()),
            full=("full", "sum"),
            above50=("T", lambda a: (a > 50).sum()),
            whole_half=("half", "sum"),
        )
        .reset_index()
    )
    overlap = c.merge(c[c.arm == "v_f"][KEY + ["full"]].rename(columns={"full": "main"}), on=KEY)
    summary = summary.merge(
        overlap.assign(shared=overlap.full * overlap.main)
        .groupby(["panel", "arm"])
        .shared.sum()
        .reset_index(),
        on=["panel", "arm"],
    )
    save(summary, REP / "Anchor_Comparisons.csv")
    s = []
    for (k, tau), g in v.groupby(["panel", "tolerance"]):
        for tag, h in [("mixed", g), ("other_large", g[g.support == 1])]:
            if not len(h):
                continue
            delta = 100 * (h.full - h.equal)
            for b in [5, 10, 20]:
                ci = bs(h, delta, b)
                pt, lo, hi = ci["mean"], ci["low"], ci["high"]
                s.append(
                    dict(
                        panel=k,
                        tau=tau,
                        subset=tag,
                        n=len(h),
                        dates=h.u.nunique(),
                        block=b,
                        full=100 * h.groupby("u").full.mean().mean(),
                        control=100 * h.groupby("u").equal.mean().mean(),
                        diff=pt,
                        low=lo,
                        high=hi,
                    )
                )
    save(pd.DataFrame(s), REP / "Block_Contrasts.csv")
    su = []
    for k, g in d.groupby("panel"):
        for desc, h in [
            ("all", g),
            ("other_large", g[g.rest_large == 1]),
            ("at_least_10pct", g[g.R <= 0.9]),
            ("at_least_2_prices", g[g.price_count >= 2]),
            ("over_1000", g[g.q_remain > 1000]),
        ]:
            su.append(
                dict(
                    panel=k,
                    retained=desc,
                    n=len(h),
                    full=h.full.sum(),
                    above50=(h["T"] > 50).sum(),
                    room50=(h.gap > 50).sum(),
                    median_R=h.loc[h.full == 1, "R"].median(),
                    removed99=((h.full == 1) & (h.R > 0.99)).sum(),
                    small_only=((h.full == 1) & (h.rest_large == 0)).sum(),
                    removed99_over50=((h["T"] > 50) & (h.R > 0.99)).sum(),
                    small_only_over50=((h["T"] > 50) & (h.rest_large == 0)).sum(),
                )
            )
    save(pd.DataFrame(su), REP / "Residual_Support.csv")


def coverage(REP, DATA):
    allx = pd.concat(
        [
            read(DATA / f).assign(panel=tag)
            for tag, f in [("Transfer", "Disclosure.csv"), ("Coupon", "Coupon_Disclosure.csv")]
        ]
    )
    g = (
        read(REP / "Ranking_Cases.csv")
        .query('arm=="prior"')
        .merge(allx, on=["panel", "u", "m", "h"], validate="1:1")
    )
    g["over50"] = g[["cost_after", "cost_before"]].min(axis=1) > 50
    assert len(g) == 278
    g["additional"] = g.whole_possible - g.switch
    g["both"] = (g.missing_post_rows + g.missing_pre_rows) == 0
    v = read(REP / "Margin_Cases.csv").query("tolerance==50")[
        ["panel", "u", "m", "half_whole", "half_fraction"]
    ]
    g = g.merge(v, on=["panel", "u", "m"], validate="1:1")
    res = []
    for k, t in g.groupby("panel"):
        for flag, mask in [
            ("all", t.u.notna()),
            ("post", t.missing_post_rows == 0),
            ("both", t.both),
            ("both_other_large", t.both & (t.mixed_large == 1)),
            ("both_min10pc", t.both & (t.r <= 0.9)),
        ]:
            h = t[mask]
            res.append(
                dict(
                    panel=k,
                    subset=flag,
                    n=len(h),
                    full=h.switch.sum(),
                    extra=h.additional.sum(),
                    half_div=h.divisible50.sum(),
                    half_record=h.whole50.sum(),
                    full_above50=h.over50.sum(),
                    div_above50=h.half_fraction.sum(),
                    whole_above50=h.half_whole.sum(),
                )
            )
    save(pd.DataFrame(res), REP / "Price_Coverage.csv")
    save(
        g[
            KEY
            + [
                "missing_pre_rows",
                "missing_post_rows",
                "both",
                "switch",
                "additional",
                "divisible50",
                "whole50",
                "over50",
                "half_whole",
            ]
        ],
        REP / "Coverage_Cases.csv",
    )
    d = []
    f = read(REP / "Margin_Cases.csv")
    for k, sel in f[(f.tolerance == 0) & (f.half_whole == 1)].groupby("panel"):
        frame = read(REP / (k + "_Prices.csv")).merge(
            sel[["u", "h", "m"]], on=["u", "h", "m"], validate="1:1"
        )
        tape = read(DATA / (k + "_Cash.csv"))
        for p in frame.itertuples(index=False):
            w = tape[(tape.u == p.u) & (tape.m == p.m) & (tape.part == "N") & (tape.ticks > 0)].copy()
            prior = w.second // 60 <= p.tm
            r = w.ticks.isin(w.ticks[prior & (w.qty > 1000)]) & (~prior) & (w.qty > 1000)
            eligible = w[r].copy()
            eligible["minute"] = eligible.second // 60
            eligible["id"] = eligible.index
            z = w[~prior]
            a = p.market * p.dv
            c = p.prior * p.dv
            mid = (a + c) / 2
            sg = np.sign(p.y * p.dv - mid)
            full = z.qty.sum()
            budget = eligible.qty.sum() / 2
            total = (z.qty * ((z.ticks * 1.0e-8 - p.c) * 1000 - mid)).sum() * sg
            for group, cols in [
                ("record", ["id"]),
                ("price_second", ["second", "ticks"]),
                ("price", ["ticks"]),
                ("second", ["second"]),
                ("minute", ["minute"]),
            ]:
                # Track maximum unnormalised D removed at each reachable mass below the cap.
                t = eligible.copy()
                t["val"] = sg * (1000 * (t.ticks * 1.0e-8 - p.c) - mid) * t.qty
                g = t.groupby(cols)[["qty", "val"]].sum()
                reachable = {0: 0.0}
                for i in g.itertuples():
                    for qty, v in list(reachable.items()):
                        vol = qty + i.qty
                        if vol <= budget:
                            reachable[vol] = max(reachable.get(vol, -np.inf), v + i.val)
                best = max((v - total) / (full - qty) for qty, v in reachable.items())
                max_margin = min(abs(a - c), 2 * total / full, max(0.0, 2 * best))
                d.append(
                    dict(
                        panel=k,
                        u=p.u,
                        m=p.m,
                        h=p.h,
                        group=group,
                        max_margin=max_margin,
                        flip=int(max_margin > 1e-6),
                        over50=int(max_margin > 50),
                    )
                )
    bundles = pd.DataFrame(d).merge(allx, on=KEY, how="left")
    save(bundles, REP / "Grouping_Cases.csv")
    # Grouping only removes options. Cases failing at record level cannot qualify.
    groups = bundles.groupby(["panel", "group"])[["flip", "over50"]].sum().reset_index()
    groups = (
        pd.MultiIndex.from_product([PANELS, groups.group.unique()], names=["panel", "group"])
        .to_frame(index=False)
        .merge(groups, on=["panel", "group"], how="left")
        .fillna(0)
    )
    save(groups, REP / "Grouping_Counts.csv")


def coupon_example(REP, DATA):
    p = read(REP / "Coupon_Prices.csv").query('u=="2026-03-05" and m=="2031-01-01"').iloc[0]
    w = read(DATA / "Coupon_Cash.csv")
    w = (
        w[(w.u == p.u) & (w.m == p.m) & (w.part == "N") & (w.ticks > 0)]
        .sort_values(["second", "ticks", "qty"])
        .copy()
    )
    before = w.second // 60 <= p.tm
    seen = w.ticks[before & (w.qty > 1000)]
    w = w[~before].reset_index(drop=True)
    w["price"] = w.ticks * 1.0e-8
    w["active"] = (w.qty > 1000) & w.ticks.isin(seen)

    w["when"] = w.second.map(lambda n: "%02d:%02d:%02d" % (n // 3600, n // 60 % 60, n % 60))
    r = w[w.active]
    a = p.c + p.market * p.dv / 1000
    b = p.c + p.prior * p.dv / 1000

    def price(q):
        return np.average(q.price, weights=q.qty)

    def gain(y):
        return 1000 * (abs(y - a) - abs(y - b))

    allq = price(w)
    noq = price(w[~w.active])
    base = gain(allq)
    rows = []
    for mask in product((False, True), repeat=len(r)):
        removed = r.index[list(mask)]
        remain = w.drop(removed)
        v = price(remain)
        amount = r.loc[removed].qty.sum()
        rows.append(
            dict(
                n=len(removed),
                quantity=amount,
                fraction=amount / r.qty.sum(),
                remaining=remain.qty.sum(),
                VWAP=v,
                gain=gain(v),
                material=min(abs(gain(v)), abs(base)) if base * gain(v) < 0 else 0,
                tickets=" | ".join(
                    f"{t.when} {t.qty}@{t.price:.8f}" for t in r.loc[removed].itertuples()
                ),
            )
        )
    s = pd.DataFrame(rows).sort_values(["quantity", "n"])
    save(s, REP / "Coupon_Subsets.csv")
    summary = []
    for tol in [0, 50, 100]:
        z = s[s.material > tol]
        first = z.iloc[0]
        summary.append(
            dict(
                tolerance=tol,
                tm=p.tm,
                qty=w.qty.sum(),
                recurring=r.qty.sum(),
                records=len(r),
                v=a,
                f=b,
                mid=(a + b) / 2,
                initial=allq,
                initial_G=base,
                clean=noq,
                clean_G=gain(noq),
                n_options=len(z),
                within_half=(z.fraction <= 0.5).sum(),
                quantity=first.quantity,
                fraction=first.fraction,
                remaining=first.remaining,
                VWAP=first.VWAP,
                gain=first.gain,
                tickets=first.tickets,
            )
        )
    save(pd.DataFrame(summary), REP / "Coupon_Example.csv")


def matched(REP, DATA):
    res = []
    for k in ["Transfer", "Development", "Coupon", "Edge"]:
        d = read(REP / (k + "_Prices.csv")).dropna(subset="y")
        for tag, q in [
            ("priced", d),
            ("both_prices", d[d.clean.notna()]),
            (
                "distinct_mixed",
                d[
                    (d.R > 0)
                    & (d.R < 1)
                    & ((d.market - d.prior).abs() > 1e-8)
                    & ((d.y - (d.market + d.prior) / 2).abs() > 1e-8)
                ],
            ),
        ]:
            g = q.copy()
            for y in ["y", "clean"]:
                g["g_" + y] = (abs(g[y] - g.market) - abs(g[y] - g.prior)) * g.dv
            g["delta"] = g.g_clean - g.g_y
            for col in ["g_y"] if tag == "priced" else ["g_y", "g_clean", "delta"]:
                ci = bs(g, g[col])
                res.append(
                    dict(
                        panel=k,
                        group=tag,
                        ncase=ci["rows"],
                        nday=ci["days"],
                        metric=col,
                        mean=ci["mean"],
                        low=ci["low"],
                        high=ci["high"],
                    )
                )
    save(pd.DataFrame(res), REP / "Matched_Gains.csv")


def run(out, data):
    policies(out, data)
    coverage(out, data)
    coupon_example(out, data)
    matched(out, data)
