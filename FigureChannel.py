"""Point estimates, date-block intervals and exact numbers on panel-specific scales."""

from Figures import (
    INK,
    SLATE,
    TEAL,
    RUST,
    BLUE,
    GRIDLINE,
    export,
    read,
    canvas,
    label,
    section,
    rule,
    num,
)


def plot(root, out, proof=None):
    groups = [
        ("Development", "Bills, 2025–26"),
        ("Transfer", "Bills, 2024"),
        ("Coupon", "Coupons, 2026 H1"),
    ]
    fig = canvas(6.15)
    panels = [
        (
            "Predicting the recurring share",
            "Reduction in MSE × 1,000",
            "Evaluation",
            "share_MSE_gain",
            1000,
            (-0.65, 11.1),
            [0, 2, 4, 6, 8, 10],
        ),
        (
            "Pricing against the baseline",
            "BRL per 1,000 securities",
            "Evaluation",
            "market",
            1,
            (-100, 155),
            [-80, -40, 0, 40, 80, 120],
        ),
        (
            "Changing only the large-volume split",
            "BRL per 1,000 securities",
            "Mechanism",
            "folded",
            1,
            (-10, 10),
            [-10, -5, 0, 5, 10],
        ),
    ]
    for i, (title, units, source, measure, factor, limits, ticks) in enumerate(panels):
        top = 0.956 - i * 0.329
        section(fig, top, "ABC"[i], title, units)
        label(fig, 0.012, top - 0.052, "Sample", 8.2, SLATE)
        label(fig, 0.459, top - 0.052, "Error reduction", 8.2, SLATE, False, "center")
        label(fig, 0.753, top - 0.052, "Mean", 8.2, SLATE, False, "right")
        label(fig, 0.988, top - 0.052, "95% interval", 8.2, SLATE, False, "right")
        rule(fig, top - 0.076)
        a = fig.add_axes([0.22, top - 0.241, 0.446, 0.165])
        a.set(xlim=limits, ylim=(-0.5, 2.5), xticks=ticks, yticks=[])
        a.grid(axis="x", color=GRIDLINE, lw=0.54)
        a.axvline(0, c=INK, lw=1.0)
        a.spines["bottom"].set_visible(True)
        for j, (k, tag) in enumerate(groups):
            g = read(root / (k + "_" + source + ".csv"))
            q = g[(g["sample"] == "all") & (g.metric == measure) & (g.block == 10)]
            assert len(q) == 1
            mean, lo, hi = q.iloc[0][["mean", "low", "high"]].to_numpy(float) * factor
            yy = top - 0.1035 - 0.055 * j
            c = TEAL if lo > 0 else RUST if hi < 0 else BLUE
            label(fig, 0.012, yy, tag, 8.22)
            label(fig, 0.753, yy, num(mean), 8.65, c, True, "right")
            label(fig, 0.988, yy, f"[{num(lo)}, {num(hi)}]", 8.15, INK, False, "right")
            a.plot([lo, hi], [2 - j] * 2, lw=1.7, color=c, solid_capstyle="butt")
            a.vlines([lo, hi], 2 - j - 0.118, 2 - j + 0.118, lw=0.92, color=c)
            a.scatter(
                mean,
                2 - j,
                s=33,
                marker="o" if j < 2 else "D",
                zorder=4,
                fc=c if lo * hi > 0 else "white",
                ec=c,
                lw=1.18,
            )
    export(fig, out, "A1", proof)
