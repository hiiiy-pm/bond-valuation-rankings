"""Article figures. Calculations use the replication output and reported cash trades."""

from io import BytesIO
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
import numpy as np
from bounds import GRID
from episodes import books, split
from price_model import read

INK = "#142F43"
SLATE = "#435D70"
BLUE = "#135779"
TEAL = "#00776F"
RUST = "#AD4020"
SOFT = "#DDEBF1"
MINT = "#DEEEE9"
PEACH = "#FBE5D7"
RULE = "#B7C8CF"
GRIDLINE = "#DCE5E9"
WIDTH = 5.86  # inches at manuscript width
plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 8.7,
        "axes.labelsize": 8.8,
        "axes.linewidth": 0.65,
        "axes.edgecolor": RULE,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.unicode_minus": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
        "xtick.major.pad": 4,
        "ytick.major.pad": 4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "hatch.linewidth": 0.45,
    }
)

ALT = {
    1: "On June 24, 2024 a bill ranking first switches at 61.13% of recurring volume. On March 5, 2026 removing three coupon registrations totaling 45.02% gives the baseline a lead of BRL 67.01 per 1,000.",
    2: "With half of recurring volume available, 23 development, 4 transfer and 13 coupon comparisons admit a divisible reversal. Whole records reduce these counts to 8, 0 and 5.",
    3: "The 2024 half-cap mean gain is bounded by 0.66 and 3.42 with divisible volume and 2.40 and 3.40 with whole records. No admissible removal makes the adjusted model better on average for coupons.",
    4: "Among 99 mixed bill comparisons, no short pair has a gap above BRL 50 per 1,000. Thirteen long-bill rankings reverse by more than that amount.",
    "A1": "The recurring share forecast improves in all three samples. Calibration lowers pricing error for bills, while the intervals for the incremental volume split span zero throughout.",
    "A2": "Revealing nonreturn prices helps more often in all three panels. Large negative dates put the bill means below zero. For coupons both mean and median are positive.",
}


def export(fig, out, n, proof=None):
    """A single drawing supplies the TIFF, Word copy and preview."""
    out.mkdir(exist_ok=True, parents=True)
    if proof:
        proof.mkdir(exist_ok=True, parents=True)
        fig.savefig(proof / f"Figure_{n}.png", dpi=340)
        fig.savefig(proof / f"view_{n}.png", dpi=152)
    raw = BytesIO()
    fig.savefig(raw, format="png", dpi=1200)
    with Image.open(raw) as im:
        im.convert("RGB").save(
            out / f"Figure_{n}.tif", dpi=(1200, 1200), compression="tiff_lzw", tiffinfo={270: ALT[n]}
        )
    plt.close(fig)


def canvas(height):
    return plt.figure(figsize=(WIDTH, height))


def label(fig, x, y, s, size=8.5, color=INK, bold=False, align="left", **kw):
    return fig.text(
        x,
        y,
        s,
        ha=align,
        va="center",
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
        **kw,
    )


def rule(fig, y, l=0.01, r=0.99, c=RULE, lw=0.6):
    fig.add_artist(Line2D([l, r], [y, y], lw=lw, color=c, transform=fig.transFigure))


def section(fig, y, letter, title, note=""):
    rule(fig, y + 0.034, c=INK, lw=0.75)
    label(fig, 0.012, y, letter, 10.7, TEAL, True)
    label(fig, 0.06, y, title, 10.35, INK, True)
    if note:
        label(fig, 0.988, y, note, 8.05, SLATE, False, "right")


def num(x, digits=2):
    return f"{x:,.{digits}f}".replace("-", "−")


def marker(fig, x, y, shape, c, ms=5.2, hollow=False):
    fig.add_artist(
        Line2D(
            [x],
            [y],
            marker=shape,
            ms=ms,
            mec=c,
            mew=1.0,
            mfc="white" if hollow else c,
            transform=fig.transFigure,
        )
    )


def grid(a, axis="y"):
    a.grid(axis=axis, color=GRIDLINE, lw=0.55)
    a.spines["bottom"].set_visible(True)


def guide(a, xy, tx, s, c=INK, ha="left", size=8.25):
    return a.annotate(
        s,
        xy=xy,
        xytext=tx,
        fontsize=size,
        ha=ha,
        va="center",
        color=c,
        weight="bold",
        arrowprops=dict(arrowstyle="-", color=c, lw=0.72, shrinkB=3.2, shrinkA=1.5),
        zorder=8,
    )


def whole_set(vol):
    """Distinct attainable quantities at one price, counting each record once."""
    reachable = {0}
    for amount in vol:
        reachable |= {x + int(amount) for x in reachable}
    return np.array(sorted(reachable), dtype=float)


def case(inpath):
    data = read(inpath / "Transfer_Results.csv")
    p = data[(data.u == "2024-06-24") & (data.m == "2024-07-01")].iloc[0]
    bk = books(read(Path(__file__).resolve().parent / "Data" / "Transfer_Cash.csv"))
    _, Q, K, _ = split(p, bk, True)
    _, q, k, z = split(p, bk, False)
    r = (q > 1000) & np.isin(k, K[Q > 1000])
    levels = np.unique(z[r])
    lots = [np.sort(q[r & (z == v)])[::-1] for v in levels]
    mass = q[r].sum()
    center = (p.market + p.complex) * 0.5
    # Price distances are in BRL per 1,000 bills at the quote midpoint.
    delta = lambda price: p.dv * (price - center)
    fraction = np.unique(
        np.r_[
            np.linspace(0.0, 1.0, 1001),
            GRID,
            p.quote_fraction,
            *[np.cumsum(q[r][np.argsort(s * z[r])]) / mass for s in [-1.0, 1.0]],
        ]
    )

    def path(s):
        ix = np.argsort(s * z[r])
        amount = q[r][ix]
        cost = amount * z[r][ix]
        removed = np.interp(fraction * mass, np.r_[0.0, amount.cumsum()], np.r_[0.0, cost.cumsum()])
        return delta((q @ z - removed) / (q.sum() - fraction * mass))

    high, low = path(1), path(-1)
    x = 100 * fraction
    tie = 100 * p.quote_fraction
    assert np.all(high >= low - 1e-8) and abs(np.interp(tie, x, high)) < 1e-6
    # Enumerate the attainable set without counting the same configuration twice.
    chosen = np.stack(np.meshgrid(*[whole_set(v) for v in lots], indexing="ij"), axis=-1).reshape(
        -1, len(levels)
    )
    removed = chosen.sum(axis=1)
    wx = 100 * removed / mass
    wy = delta((q @ z - chosen @ levels) / (q.sum() - removed))
    i = np.argmin(np.where(wy > 0, wx, np.inf))
    scores = read(inpath / "Transfer_WholeLots.csv")
    exact = scores[(scores.u == p.u) & (scores.m == p.m)].iloc[0]
    assert abs(wx[i] - 100 * exact.indivisible) < 1e-6 and abs(tie - 100 * exact.continuous) < 1e-6

    # Plot the ORIGINAL winner's error advantage to make both panels comparable.
    gap = p.dv * abs(p.market - p.complex)
    june = np.clip(-2 * wy, -gap, gap)
    coupon = read(inpath / "Coupon_Subsets.csv")
    example = read(inpath / "Coupon_Example.csv")
    q50 = example[example.tolerance == 50].iloc[0]
    assert len(coupon) == 2**q50.records
    fig = canvas(6.80)
    label(fig, 0.012, 0.976, "Initial winner’s lead in BRL per 1,000 securities", 9.4, INK, True)
    label(fig, 0.988, 0.976, "Negative values reverse the ranking", 8.1, SLATE, False, "right")
    for j, (xv, yv) in enumerate([(wx, june), (100 * coupon.fraction.values, coupon.gain.values)]):
        top = 0.9 - 0.35 * j
        section(
            fig,
            top,
            "AB"[j],
            ["Treasury bill   ·   June 24, 2024", "Coupon bond   ·   March 5, 2026"][j],
            ["Baseline initially closer", "Adjustment initially closer"][j],
        )
        a = fig.add_axes([0.105, top - 0.261, 0.866, 0.218])
        a.set(xlim=(-2, 102), xticks=range(0, 101, 10))
        a.set_ylim((-0.35 * 5, 1.80) if j == 0 else (-470, 700))
        a.set_yticks([-1.5, -1, -0.5, 0, 0.5, 1, 1.5] if j == 0 else [-400, -200, 0, 200, 400, 600])
        grid(a)
        a.axvspan(0, 50, color="#F1F6F8", zorder=-3)
        a.axvline(50, lw=0.85, color=SLATE, ls=(0, (3, 3)))
        a.axhline(0, lw=0.85, color=INK)
        if j:
            a.fill_between([0, 50], -470, -50, fc=PEACH, zorder=-1)
            a.axhline(-50, lw=0.9, ls=(0, (4, 2)), c=RUST)
        a.scatter(
            xv, yv, s=0.8 if not j else 9, fc=BLUE, lw=0, alpha=0.68 if not j else 0.75, zorder=3
        )
        a.scatter(
            [0, 100],
            [yv[0], yv[-1]] if j else [gap, gap],
            s=31,
            marker="D",
            color=INK,
            ec="white",
            lw=0.6,
            zorder=5,
        )
        if not j:
            a.scatter(wx[i], june[i], s=39, marker="s", fc=RUST, ec="white", lw=0.65, zorder=6)
            guide(a, (wx[i], june[i]), (36, -0.84), f"First switch   {wx[i]:.2f}%", RUST, "right")
            a.text(1, 0.70, "No switch within 50%", fontsize=8.4, color=BLUE, weight="bold")
            a.text(99, -1.48, f"Quote gap   {gap:.2f}", fontsize=8.2, color=SLATE, ha="right")
        else:
            mask = (yv < -50) & (xv <= 50)
            assert int(mask.sum()) == q50.within_half
            a.scatter(xv[mask], yv[mask], s=16, marker="s", color=RUST, zorder=4)
            a.scatter(
                [q50.fraction * 100],
                [q50.gain],
                s=44,
                marker="s",
                ec="white",
                lw=0.8,
                fc=RUST,
                zorder=5,
            )
            guide(
                a,
                (q50.fraction * 100, q50.gain),
                (3, -275),
                f"{100 * q50.fraction:.2f}% removed",
                RUST,
            )
            a.text(3, -387, f"New lead   {num(-q50.gain)}", color=RUST, fontsize=8.3, weight="bold")
            a.text(99, -408, "Margin required   50", size=8.2, ha="right", color=SLATE)
    label(
        fig,
        0.537,
        0.226,
        "Share of recurring quantity removed in whole registrations (%)",
        8.55,
        SLATE,
        False,
        "center",
    )
    section(fig, 0.147, "C", "Minimum removal on March 5", "Strict lead at both evaluations")
    for xx, ss in zip(
        [0.012, 0.432, 0.687, 0.988],
        ["Required lead", "Units removed", "Recurring share", "Subsets within 50%"],
    ):
        label(fig, xx, 0.103, ss, 8.2, SLATE, False, "left" if xx == 0.012 else "right")
    rule(fig, 0.087)
    for j, q in enumerate(example.itertuples()):
        for xx, ss in zip(
            [0.012, 0.432, 0.687, 0.988],
            [
                f"BRL {int(q.tolerance)}",
                f"{q.quantity:,.0f}",
                f"{q.fraction:.2%}",
                f"{q.within_half:.0f}",
            ],
        ):
            label(
                fig,
                xx,
                0.069 - 0.026 * j,
                ss,
                8.5,
                RUST if j == 1 else INK,
                j == 1,
                "left" if xx == 0.012 else "right",
            )
    rule(fig, 0.002, c=INK)
    return fig


def threshold(inpath):
    """Match both thresholds within each comparison before sorting."""
    fig = canvas(6.78)
    marker(fig, 0.022, 0.967, "o", TEAL, 5, True)
    label(fig, 0.045, 0.967, "Divisible quantity to a tie", 8.6, TEAL, True)
    marker(fig, 0.411, 0.967, "s", RUST, 4.8)
    label(fig, 0.434, 0.967, "Whole records to a reversal", 8.6, RUST, True)
    label(fig, 0.988, 0.967, "One pair per case", 8.1, SLATE, False, "right")
    counts = []
    for j, (k, period) in enumerate([("Development", "2025–26"), ("Transfer", "2024")]):
        rows = read(inpath / (k + "_WholeLots.csv"))
        assert rows.continuous.isna().equals(rows.indivisible.isna())
        d = rows.dropna(subset=["continuous"]).sort_values(["continuous", "u", "m"])
        lower = d.continuous.to_numpy() * 100
        upper = d.indivisible.to_numpy() * 100
        assert (upper >= lower - 1e-7).all()
        n = len(d)
        counts.append(
            [
                period,
                len(rows),
                n,
                (lower < 50).sum(),
                (upper <= 50).sum(),
                np.isclose(upper, 100, atol=1e-7, rtol=0).sum(),
            ]
        )
        top = 0.891 - 0.323 * j
        section(
            fig, top, "AB"[j], f"{k}   {period}", f"{n} of {len(rows)} comparisons admit a reversal"
        )
        a = fig.add_axes([0.087, top - 0.246, 0.883, 0.201])
        x = np.arange(1, n + 1)
        a.set(xlim=(0.4, n + 0.6), ylim=(0, 105), yticks=[0, 25, 50, 75, 100])
        a.set_yticklabels(["0", "25", "50", "75", "100%"])
        a.set_xticks([1, 20, 40, 60, 80, 101] if j == 0 else [1, 5, 10, 15, 20, 25, 27])
        grid(a)
        a.axhspan(0, 50, color="#F0F6F5", zorder=-2)
        a.axhline(50, ls=(0, (4, 2)), color=SLATE, lw=0.95, zorder=1)
        shift = 0.178 if j == 0 else 0.096
        a.plot(
            [x - shift, x + shift],
            [lower, upper],
            color="#7F98A4",
            lw=0.73 if j == 0 else 1.15,
            zorder=2,
        )
        a.scatter(x + shift, upper, s=6.1 if j == 0 else 16, marker="s", color=RUST, lw=0, zorder=3)
        a.scatter(
            x - shift,
            lower,
            s=7 if j == 0 else 18,
            facecolors="white",
            edgecolors=TEAL,
            lw=0.95 if j == 0 else 1.15,
            zorder=4,
        )
        a.text(
            n - 0.2, 42.5, "50% cap", size=8.15, color=SLATE, ha="right", va="center", weight="bold"
        )
        if j:
            idx = ((d.u == "2024-06-24") & (d.m == "2024-07-01")).to_numpy().nonzero()[0][0]
            guide(a, (x[idx] + 0.096, upper[idx]), (6.4, 29), f"June 24   {upper[idx]:.2f}%", RUST)
            guide(a, (0.904, lower[0]), (3.4, 12), f"Nov. 13   {lower[0]:.2f}%", TEAL)
    label(fig, 0.53, 0.249, "Case rank by increasing divisible threshold", 8.6, INK, False, "center")
    mc = read(inpath / "Ranking_Cases.csv")
    g = mc[(mc.arm == "prior") & (mc.panel == "Coupon")]
    counts.append(
        [
            "Coupon H1",
            len(g),
            int(g.whole_possible.sum()),
            int(g.divisible50.sum()),
            int(g.whole50.sum()),
            int(g.whole100.sum()),
        ]
    )
    section(fig, 0.174, "C", "Cases by exclusion rule", "Counts of distinct comparisons")
    for x, t in [
        (0.012, "Period"),
        (0.32, "All cases"),
        (0.465, "Reversible"),
        (0.645, "Divisible ≤ 50%"),
        (0.808, "Whole ≤ 50%"),
        (0.987, "100% needed"),
    ]:
        label(fig, x, 0.12, t, 8.05, SLATE, False, "left" if x == 0.012 else "right")
    rule(fig, 0.098)
    for j, row in enumerate(counts):
        for h, (x, val) in enumerate(zip([0.012, 0.32, 0.465, 0.645, 0.808, 0.987], row)):
            label(
                fig,
                x,
                0.073 - 0.027 * j,
                str(val),
                8.9,
                [INK, INK, INK, TEAL, RUST, INK][h],
                h in (3, 4),
                "right" if h else "left",
            )
    rule(fig, 0.005, c=INK)
    return fig


def envelope(inpath):
    """Discrete intervals for each quantity cap. No interpolation of integer states."""
    all_rows = read(inpath / "Mean_Ranges.csv")
    strict = read(inpath / "Mean_KeepOne.csv").set_index("panel")
    d = all_rows[all_rows.panel == "Transfer"].set_index("cap_pct")
    fig = canvas(6.45)
    label(
        fig,
        0.012,
        0.972,
        "Mean absolute error of the baseline minus that of equation (5)",
        9.6,
        INK,
        True,
    )
    label(fig, 0.988, 0.972, "BRL per 1,000", 8.0, SLATE, False, "right")
    for j, (name, tag) in enumerate(
        [("div", "Divisible quantity"), ("whole", "Whole registrations")]
    ):
        top = 0.888 - 0.334 * j
        lo = d[name + "_lb"].to_numpy()
        hi = d[name + "_ub"].to_numpy()
        first = int(np.flatnonzero(lo < 0)[0])
        section(
            fig,
            top,
            "AB"[j],
            tag + "   ·   2024 bills",
            f"First negative lower bound on grid   {first}%",
        )
        a = fig.add_axes([0.086, top - 0.255, 0.88, 0.213])
        x = d.index.to_numpy()
        grid(a)
        a.set(
            xlim=(-1, 101),
            ylim=(-5.1, 11.6),
            xticks=range(0, 101, 10),
            yticks=[-4, -2, 0, 2, 4, 6, 8, 10],
        )
        a.vlines(x, lo, hi, color=SOFT if not j else MINT, lw=2.5)
        a.vlines(x[lo < 0], lo[lo < 0], 0, color=PEACH, lw=2.5)
        a.axhline(0, color=INK, lw=0.8)
        a.axvline(50, color=SLATE, ls=(0, (3, 3)), lw=0.85, ymin=0.25)
        a.scatter(x, hi, s=4, fc=BLUE, lw=0, zorder=5)
        a.scatter(x, lo, s=4, fc=np.where(lo < 0, RUST, TEAL), lw=0, zorder=5)
        a.scatter([50] * 2, [lo[50], hi[50]], s=17, fc="white", ec=INK, lw=1, zorder=6)
        a.scatter([100] * 2, [lo[-1], hi[-1]], s=19, marker="s", fc=[RUST, BLUE], lw=0, zorder=6)
        guide(a, (50, hi[50]), (6, 8.6), f"At 50%    [{num(lo[50])}, {num(hi[50])}]", INK)
        if j:
            rr = strict.loc["Transfer"]
            a.text(
                1,
                -3.7,
                f"Keep at least one recurring record when present    [{num(rr.iloc[0], 3)}, {num(rr.iloc[1], 3)}]",
                size=8.1,
                color=TEAL,
                weight="bold",
            )
        else:
            guide(a, (first, lo[first]), (55, -3.5), f"{first}% on grid", RUST)
    label(
        fig,
        0.53,
        0.235,
        "Maximum share of recurring quantity removed per decision (%)",
        8.65,
        SLATE,
        False,
        "center",
    )
    section(fig, 0.156, "C", "Mean gain across samples", "Separate caps for each issue-day")
    for xx, ss in zip(
        [0.012, 0.345, 0.654, 0.986], ["Sample", "Original", "Half cap, whole", "Any subset"]
    ):
        label(fig, xx, 0.111, ss, 8.3, SLATE, False, "left" if xx == 0.012 else "right")
    rule(fig, 0.093)
    for j, (panel, title) in enumerate(
        [("Development", "Bills 2025–26"), ("Transfer", "Bills 2024"), ("Coupon", "Bonds 2026 H1")]
    ):
        q = all_rows[all_rows.panel == panel].set_index("cap_pct")
        pair = lambda i: f"[{num(q.whole_lb[i])},  {num(q.whole_ub[i])}]"
        for xx, ss in zip(
            [0.012, 0.345, 0.654, 0.986], [title, num(q.whole_lb[0]), pair(50), pair(100)]
        ):
            label(
                fig,
                xx,
                0.075 - 0.029 * j,
                ss,
                8.5,
                INK,
                xx == 0.654,
                "left" if xx == 0.012 else "right",
            )
    rule(fig, 0.002, c=INK)
    return fig


def produce(inpath, out, proof=None):
    for i, fun in enumerate([case, threshold, envelope], 1):
        export(fun(inpath), out, i, proof)


if __name__ == "__main__":
    import sys

    produce(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else None)
