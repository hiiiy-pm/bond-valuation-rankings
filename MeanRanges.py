"""Mean absolute-error gain of (5) over v, with independent caps by issue-day.
Keep original dates, quotes and weights, including cases with only recurring trades.
The first 101 slots give 0 to 100% caps. A final integer slot requires at least
one recurring record to survive whenever recurrence is present.
"""

from math import gcd
from price_model import read, save, pd, np

caps = np.arange(101)


def whole(z, q, eligible):
    # Centre ticks on the least eligible price. Limit integer arithmetic to the subset.
    y = np.average(z, weights=q)
    n = int(q.sum())
    w = q[eligible]
    p = z[eligible]
    v = int(w.sum())
    m = p.min()
    if p.max() == m and v == n:
        return np.repeat(y, 102), np.repeat(y, 102)
    assert int(p.max() - m) * v < 2**61
    # Scale the quantity axis by the gcd and store attainable tick extremes.
    cost = gcd(*map(int, w))
    A = v // cost
    L = np.full(A + 1, 2**62, dtype=np.int64)
    H = np.full(A + 1, -(2**62), dtype=np.int64)
    L[0] = 0
    H[0] = 0
    end = 0
    for j in np.argsort(w):
        a = int(w[j] // cost)
        yj = w[j] * (p[j] - m)
        dest = slice(a, a + end + 1)
        L[dest] = np.minimum(L[dest], L[: end + 1] + yj)
        H[dest] = np.maximum(H[dest], H[: end + 1] + yj)
        end += a
    full = sum(int(u - m) * int(i) for u, i in zip(z, q))
    ok = np.flatnonzero(L < 2**62)
    ok = ok[ok * cost < n]
    # Discard unreachable states and removals leaving no evaluation price.
    den = n - ok * cost
    lo = np.minimum.accumulate((full - H[ok]) / den) + m
    hi = np.maximum.accumulate((full - L[ok]) / den) + m
    slot = np.searchsorted(ok * cost, np.r_[(v * caps) // 100, v - 1], side="right") - 1
    return lo[slot], hi[slot]


def div(z, q, eligible):
    v = int(q[eligible].sum())
    n = int(q.sum())
    low = []
    for sign in (1, -1):
        c = sign * z[eligible].astype(float)
        w = q[eligible]
        order = np.argsort(c)
        w = w[order]
        c = c[order]
        val = sign * np.average(z, weights=q)
        qty = np.r_[0, w.cumsum()]
        money = np.r_[0, (w * (c - val)).cumsum()]
        slot = qty < n
        x = qty[slot]
        ret = -money[slot] / (n - x)
        budgets = caps * v / 100.0
        edge = np.divide(
            -np.interp(budgets, qty, money), n - budgets, out=np.full(101, -np.inf), where=n > budgets
        )
        best = np.maximum.accumulate(ret)[np.searchsorted(x, budgets, side="right") - 1]
        low.append(sign * (np.maximum(edge, best) + val))
    return np.append(low[1], low[1][-1]), np.append(low[0], low[0][-1])


def run(rep, data):
    results = []
    last = []
    strict = []
    for panel in ["Transfer", "Development", "Coupon", "Edge"]:
        f = read(rep / (panel + "_Prices.csv")).dropna(subset=["y"])
        book = {
            (u, m): g[["second", "qty", "ticks"]].values.T
            for (u, m), g in read(data / (panel + "_Cash.csv"))
            .query("part=='N' and ticks>0 and qty>0")
            .groupby(["u", "m"])
        }
        weights = 1 / (f.groupby("u").u.transform("size") * f.u.nunique())
        low = np.zeros((2, 102))
        hi = np.zeros((2, 102))
        for p, weight in zip(f.itertuples(), weights):
            t, q, z = book[p.u, p.m]
            before = t // 60 <= p.tm
            levels = z[before & (q > 1000)]
            q, z = q[~before], z[~before]
            eligible = (q > 1000) & np.isin(z, levels)

            def gain(tick):
                value = (tick * 1e-8 - p.c) * 1000.0
                return abs(value - p.market * p.dv) - abs(value - p.prior * p.dv)

            if not eligible.any() or abs(p.prior - p.market) < 1e-13:
                gain0 = (abs(p.y - p.market) - abs(p.y - p.prior)) * p.dv
                low += gain0 * weight
                hi += gain0 * weight
            else:
                for j, fun in enumerate([div, whole]):
                    a, b = fun(z, q, eligible)
                    lo, up = gain(a), gain(b)
                    if j == 1:
                        m = np.minimum(lo, up)
                        last.append(
                            dict(
                                panel=panel,
                                u=p.u,
                                maturity=p.m,
                                weight=weight,
                                n_return=eligible.sum(),
                                lower_less_than_full=m[-1] * weight,
                                lower_all_allowed=m[100] * weight,
                                loss_jump=(m[100] - m[-1]) * weight,
                            )
                        )
                    low[j] += weight * np.minimum(lo, up)
                    hi[j] += weight * np.maximum(lo, up)
        assert (low[0] <= low[1] + 1e-6).all() and (hi[0] >= hi[1] - 1e-6).all()
        assert np.allclose(low[:, [0, 100]][0], low[:, [0, 100]][1], atol=1e-6)
        assert np.allclose(hi[:, [0, 100]][0], hi[:, [0, 100]][1], atol=1e-6)
        strict.append(
            dict(panel=panel, whole_lower_keep_one=low[1][-1], whole_upper_keep_one=hi[1][-1])
        )
        low = low[:, :101]
        hi = hi[:, :101]
        if panel in ["Transfer", "Development"]:
            ref = read(rep / (panel + "_Bounds.csv")).query("comparison=='market'")
            assert np.max(abs(ref.lower - low[0])) < 1e-6 and np.max(abs(ref.upper - hi[0])) < 1e-6
        g = pd.DataFrame(
            dict(
                panel=panel,
                n=len(f),
                cap_pct=caps,
                div_lb=low[0],
                div_ub=hi[0],
                whole_lb=low[1],
                whole_ub=hi[1],
            )
        )
        results.append(g)
    save(pd.concat(results), rep / "Mean_Ranges.csv")
    save(pd.DataFrame(strict), rep / "Mean_KeepOne.csv")
    save(pd.DataFrame(last), rep / "Mean_Contributions.csv")
