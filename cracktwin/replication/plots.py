"""Numerical plots for the manuscript. Run after run_all.py with Matplotlib.
No image resources, manually entered coordinates or reference photographs.
Figure 1 is an analytic example. The other plots use the supplied numerical tables.
"""

from pathlib import Path
import csv
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib import font_manager

here = Path(__file__).resolve().parent
data = here / "data"
out = here / "results"
figs = here / "figures"
figs.mkdir(exist_ok=True)
width = 178 / 25.4
O = "#B4440E"
U = "#07679C"
ink = "#1E2A32"
dark = "#254652"
grid = "#DFE4E8"
shade = "#ECF4F8"
grey = "#536672"
pale = "#84959F"
white = "white"
fonts = {it.name for it in font_manager.fontManager.ttflist}
font = next(s for s in ["Arial", "Liberation Sans", "DejaVu Sans"] if s in fonts)
plt.rcParams.update(
    {
        "font.family": font,
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlecolor": ink,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.linewidth": 0.65,
        "axes.edgecolor": grey,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "xtick.color": ink,
        "ytick.color": ink,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.frameon": False,
        "legend.fontsize": 8.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "cracktwin2026",
        "savefig.facecolor": "white",
        "lines.solid_capstyle": "round",
    }
)
names = ["Mixed", "PAGG", "Crack900", "BFDD", "HRCDS", "XuMM1000"]
groups = ["dev", "pagg", "masonry", "bfdd", "hrcds", "mm1000"]
grp = dict(zip(groups, names))
p = "FieldsOnly51"


def read(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def vec(records, key):
    return np.array([float(v[key]) for v in records])


def frame(ax, dim="y", zero=False, hide=False):
    ax.set_axisbelow(True)
    ax.grid(axis=dim, c=grid, lw=0.55)
    if zero:
        if dim == "x":
            ax.axvline(0, c=grey, lw=0.85, zorder=1)
        else:
            ax.axhline(0, c=grey, lw=0.85, zorder=1)
    if hide:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)


def note(ax, label, title, px=-0.03):
    ax.text(px, 1.065, label, transform=ax.transAxes, va="bottom", fontweight="bold", fontsize=10.8)
    ax.text(
        px + 0.073,
        1.065,
        title,
        transform=ax.transAxes,
        va="bottom",
        fontweight="bold",
        fontsize=9.7,
    )


def write(fig, ident):
    dest = figs / ("Figure_" + str(ident))
    fig.canvas.draw()
    for txt in fig.findobj(matplotlib.text.Text):
        if not txt.get_visible() or not txt.get_text():
            continue
        if getattr(txt, "axes", None) is None and txt not in fig.texts:
            continue
        b = txt.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        assert b.x0 >= -0.004 and b.y0 >= -0.004 and b.x1 <= 1.004 and b.y1 <= 1.004, (
            ident,
            txt.get_text(),
            b,
        )
    fig.savefig(
        dest.with_suffix(".pdf"),
        metadata={
            "Title": "Crack review queues | Figure " + str(ident),
            "CreationDate": None,
            "ModDate": None,
        },
    )
    fig.savefig(dest.with_suffix(".svg"), metadata={"Date": None})
    fig.savefig(dest.with_suffix(".png"), dpi=360)
    if "--proof" in sys.argv:
        fig.savefig(dest.with_suffix(".proof.png"), dpi=132)
    plt.close(fig)
    print("Figure", ident, flush=True)


def hline(col, style, marker, t):
    return Line2D(
        [],
        [],
        color=col,
        label=t,
        lw=1.45,
        ls=style,
        marker=marker,
        ms=4.6,
        mec=col,
        mfc="white" if marker == "s" else col,
    )


def keys(fig, y, items, x=0.5):
    fig.legend(
        handles=items,
        loc="center",
        bbox_to_anchor=(x, y),
        ncol=len(items),
        columnspacing=2.0,
        handlelength=2.1,
        handletextpad=0.65,
        borderpad=0.1,
    )


def line(ax, xx, y, m, point=True):
    a = m == "O"
    c = O if a else U
    ax.plot(
        xx,
        y,
        ls=(0, (4, 2)) if a else "-",
        lw=1.6,
        color=c,
        marker=("s" if a else "o") if point else None,
        mec=c,
        mfc="white" if a else c,
        ms=3.8,
        markevery=[0, 4, 9, 14, 19, 24, 29] if len(xx) == 30 else 5,
        mew=0.85,
        clip_on=False,
        zorder=4,
    )


def standardLegend(fig, y):
    keys(
        fig,
        y,
        [
            hline(O, (0, (4, 2)), "s", "Conventional F1 (O)"),
            hline(U, "-", "o", "Single-credit F1 (U)"),
        ],
    )


def example():
    fig = plt.figure(figsize=(width, 2.62))
    ax = fig.add_axes([0.102, 0.201, 0.584, 0.706])
    xx = np.linspace(0, 10, 101)
    conventional = 100 * 2 * 10 / (20 + 10)
    single = 100 * 20 / (30 + xx)
    alt = 100 * 16 / (20 + 8)
    assert abs(single[50] - alt) < 1.0e-9
    ax.set(
        xlim=(0, 10),
        ylim=(47, 69),
        xticks=np.arange(0, 11, 2),
        yticks=[50, 55, 60, 65],
        xlabel="Repeated length in queue B (units)",
        ylabel="F1 (%)",
    )
    ax.set_xticks([0, 2, 4, 5, 6, 8, 10])
    frame(ax)
    ax.axvline(5, c=pale, ls=(0, (2, 2)), lw=0.9, ymax=0.75)
    ax.axhline(alt, color=dark, lw=1.35, ls=(0, (1, 1)))
    line(ax, xx, np.full(len(xx), conventional), "O", False)
    line(ax, xx, single, "U", False)
    ax.scatter([5], [alt], s=32, fc="white", ec=ink, linewidth=1.1, zorder=5)
    ax.annotate(
        "Tie at 5 units",
        xy=(5, alt),
        xytext=(5.9, 61.3),
        va="center",
        fontsize=8.8,
        arrowprops=dict(arrowstyle="-", shrinkA=2, shrinkB=4, color=grey, lw=0.7),
    )
    for y, label, c in [
        (conventional, "B   Conventional   66.7", O),
        (alt, "A   Both scores    57.1", dark),
        (single[-1], "B   Single credit   50.0", U),
    ]:
        ax.text(10.30, y, label, va="center", color=c, fontweight="bold", fontsize=8.9)
    write(fig, 1)


def forest():
    arr = read(data / "R52_Paired.csv")
    fig = plt.figure(figsize=(width, 3.63))
    for j, (a, t) in enumerate([("R51C", "Retained planner"), (p, "Restricted planner")]):
        ax = fig.add_axes([0.151 + 0.443 * j, 0.227, 0.375, 0.625])
        bs = np.arange(6)[::-1]
        for order, m in enumerate(["original_f1", "unique_f1"]):
            rs = [
                next(x for x in arr if x["source"] == s and x["arm"] == a and x["metric"] == m)
                for s in groups
            ]
            y = bs + 0.147 * (-1) ** order
            z, lo, hi = map(lambda k: vec(rs, k), ("delta_pp", "lower", "upper"))
            assert np.all(z <= hi) and np.all(z >= lo)
            col = U if order else O
            ax.errorbar(
                z,
                y,
                xerr=[z - lo, hi - z],
                fmt="o" if order else "s",
                color=col,
                mfc=col if order else "white",
                mec=col,
                ms=4.35,
                mew=0.95,
                lw=1.04,
                capsize=1.95,
                elinewidth=1.05,
                zorder=4,
            )
        for k in np.arange(0.5, 5.0, 1):
            ax.axhline(k, color=grid, lw=0.46, zorder=-1)
        ax.set(xlim=(-5.65, 6.4), ylim=(-0.55, 5.55), xticks=np.arange(-4, 7, 2))
        ax.set_yticks(bs, labels=names if not j else [""] * 6)
        frame(ax, "x", True, True)
        note(ax, "ab"[j], t, px=-0.01)
    fig.text(
        0.558,
        0.108,
        "Planner minus strongest rule for each score (percentage points)",
        ha="center",
        va="center",
        fontsize=9,
    )
    standardLegend(fig, 0.039)
    write(fig, 2)


def scatter():
    rows = [r for r in read(out / "budget_points.csv") if r["arm"] == p and r["leader"] == "O"]
    fig = plt.figure(figsize=(width, 3.91))
    for j, opt in enumerate(["30", "shared"]):
        ax = fig.add_axes([0.101 + 0.474 * j, 0.223, 0.386, 0.642])
        xl, yl = [((-9.6, 5.5), (-6.5, 26)), ((-5.5, 5.5), (-5.4, 5.7))][j]
        x = xl[0]
        ax.set(xlim=xl, ylim=yl)
        ax.add_patch(Rectangle((x, 0), -x, yl[1], fc=shade, ec="none", zorder=-4))
        ax.grid(axis="both", lw=0.45, c=grid, zorder=0)
        ax.axhline(0, c=grey, lw=0.8, zorder=1)
        ax.axvline(0, c=grey, lw=0.8, zorder=1)
        ax.set_xticks([-8, -6, -4, -2, 0, 2, 4] if j == 0 else [-4, -2, 0, 2, 4])
        ax.set_yticks([-5, 0, 5, 10, 15, 20, 25] if j == 0 else [-4, -2, 0, 2, 4])
        for s, m, col, h in [("masonry", "o", U, "Masonry"), ("bfdd", "^", O, "BFDD")]:
            q = [v for v in rows if v["source"] == s and v["price"] == opt]
            a, b = vec(q, "O_pp"), vec(q, "U_pp")
            assert a.min() > xl[0] and a.max() < xl[1] and b.min() > yl[0] and b.max() < yl[1]
            count = int(((a < 0) & (b > 0)).sum())
            assert count == ([42, 9][j] if s == "masonry" else 0)
            ax.scatter(
                a,
                b,
                s=18 if s == "masonry" else 34,
                edgecolors="white" if s == "masonry" else col,
                linewidths=0.5 if s == "masonry" else 1.1,
                facecolors=col if s == "masonry" else "none",
                marker=m,
                zorder=4 if s == "masonry" else 5,
                label=h,
            )
        note(ax, "ab"[j], ["Full allowance", "Earlier stopping charge"][j], -0.02)
        ax.text(
            0.045,
            0.924 if j == 0 else 0.91,
            ["42 of 42", "9 of 42"][j],
            color=dark,
            fontsize=8.8,
            fontweight="bold",
            transform=ax.transAxes,
            zorder=6,
            bbox=dict(fc=shade, ec="none", pad=1),
        )
        if not j:
            ax.set_ylabel("Single-credit margin (points)")
    fig.text(0.533, 0.114, "Conventional margin (percentage points)", ha="center", fontsize=9)
    keys(
        fig,
        0.044,
        [
            Line2D([], [], ls="", marker="o", mec=U, mfc=U, ms=4.7, label="Masonry, 42 batches"),
            Line2D([], [], ls="", marker="^", mec=O, mfc="none", ms=5.2, label="BFDD, 8 batches"),
            Rectangle((0, 0), 1, 1, fc=shade, ec="#9CB7C5", lw=0.65, label="Loss on O, win on U"),
        ],
    )
    write(fig, 4)


def trajectory():
    sample = [
        r for r in read(out / "reversals_at_cap.csv") if r["arm"] == p and r["source"] == "masonry"
    ]
    sample.sort(key=lambda x: int(x["cap"]))
    x = vec(sample, "cap")
    assert (x == np.arange(1, 31)).all()
    fig = plt.figure(figsize=(width, 3.39))
    for j in range(2):
        ax = fig.add_axes([0.102 + 0.478 * j, 0.248, 0.385, 0.596])
        ax.set(xlim=(0, 30.9), xticks=[1, 5, 10, 15, 20, 25, 30])
        note(ax, "ab"[j], ["Margin against Marginal", "Batches with a reversal"][j], -0.065)
        if j == 0:
            frame(ax, "y", True)
            for metric in ["O", "U"]:
                line(ax, x, vec(sample, metric + "_pp"), metric)
            ax.set(
                ylim=(-5.6, 18), yticks=[-5, 0, 5, 10, 15], ylabel="Difference (percentage points)"
            )
        else:
            series = vec(sample, "lose_win")
            assert x[series == 42].min() == 24
            ax.set(ylim=(0, 45), yticks=[0, 10, 20, 30, 42], ylabel="Batches (out of 42)")
            ax.bar(
                x,
                series,
                width=0.78,
                color=[grey if v < 42 else U for v in series],
                edgecolor="none",
                zorder=3,
            )
            ax.text(4, 36.2, "All 42 from 24", color=ink, fontsize=9)
            ax.annotate(
                "",
                xy=(23.95, 42),
                xytext=(15.0, 37.7),
                arrowprops={"arrowstyle": "-", "color": grey, "lw": 0.8},
            )
            frame(ax, "y")
    fig.text(
        0.528, 0.125, "Offered budget per photograph (simulated units)", ha="center", fontsize=9.1
    )
    standardLegend(fig, 0.046)
    write(fig, 5)


def planner():
    raw = read(out / "curves_equal_groups.csv")
    fig = plt.figure(figsize=(width, 4.86))
    for row, y in enumerate(["R51C", p]):
        for col, name in enumerate(["vs_step", "vs_control"]):
            ax = fig.add_axes([0.106 + 0.457 * col, 0.597 - 0.411 * row, 0.397, 0.304])
            ax.set(
                xlim=(0, 30.4),
                xticks=[1, 5, 10, 15, 20, 25, 30],
                ylim=(-2.7, 2.3),
                yticks=[-2, -1, 0, 1, 2],
            )
            for metric in ["O", "U"]:
                q = [
                    r
                    for r in raw
                    if r["arm"] == y and r["metric"] == metric and float(r["cap"]) > 0
                ]
                x = vec(q, "cap")
                v = vec(q, name)
                assert len(x) == 30 and v.min() >= -2.7 and v.max() <= 2.3
                line(ax, x, v, metric)
            frame(ax, "y", True)
            title = ["Retained", "Restricted"][row] + [" vs one-step", " vs best prefix rule"][col]
            note(ax, "abcd"[row * 2 + col], title, px=-0.04)
    fig.text(
        0.019,
        0.551,
        "Planner minus comparator (percentage points)",
        rotation=90,
        va="center",
        fontsize=9.4,
    )
    fig.text(
        0.526, 0.093, "Offered budget per photograph (simulated units)", ha="center", fontsize=9.3
    )
    standardLegend(fig, 0.035)
    write(fig, 6)


def spatial():
    rows = [r for r in read(out / "point_summary.csv") if r["arm"] == p]
    fig = plt.figure(figsize=(width, 3.46))
    ax = fig.add_axes([0.172, 0.197, 0.773, 0.643])
    y = np.arange(6)[::-1]
    for yy in np.arange(0.5, 5, 1):
        ax.axhline(yy, c=grid, lw=0.5)
    xall = np.array(
        [
            vec(
                [
                    next(r for r in rows if r["source"] == s and int(r["radius"]) == k)
                    for s in groups
                ],
                "V_best_pp",
            )
            for k in (1, 2, 3)
        ]
    )
    ax.hlines(y, xall.min(axis=0), xall.max(axis=0), color=pale, lw=1.15)
    for z, k in enumerate([1, 2, 3]):
        ax.scatter(
            xall[z],
            y + (1 - z) * 0.083,
            marker=["s", "o", "^"][z],
            facecolor=[white, U, white][z],
            edgecolor=[O, U, ink][z],
            linewidth=1.15,
            s=[22, 24, 27][z],
            label=str(k) + " px",
            zorder=5 - z,
        )
    for j in range(6):
        if j == 2:
            for xx in xall[:, j]:
                tt = f"{xx:.2f}"
                ax.text(xx, y[j] + 0.26, tt, ha="center", fontsize=8.2)
    ax.set_yticks(y, labels=names)
    ax.set(
        ylim=(-0.53, 5.49),
        xlim=(-1.4, 5.9),
        xticks=range(-1, 6),
        xlabel="Point-level score margin after comparator reselection (percentage points)",
    )
    frame(ax, "x", True, True)
    fig.legend(
        loc="center", bbox_to_anchor=(0.54, 0.92), ncol=3, columnspacing=2, handletextpad=0.3
    )
    write(fig, "S1")


def traced_case():
    import json

    geo = json.loads((data / "example_geometry.json").read_bytes())
    stat = json.loads((out / "example.json").read_bytes())
    a, b = stat["scores"]
    fig = plt.figure(figsize=(width, 3.28))
    fig.text(0.012, 0.939, "a", fontweight="bold", fontsize=11)
    fig.text(
        0.052,
        0.939,
        "Five earlier proposals and the next action in one window",
        fontweight="bold",
        fontsize=9.7,
    )
    ax = fig.add_axes([0.084, 0.468, 0.887, 0.376])
    xmax, ymax = geo["extent"]
    ax.set_aspect("equal", adjustable="box")
    ax.set(
        xlim=(0, ymax),
        ylim=(0, xmax),
        xticks=range(0, 51, 10),
        yticks=[0, 5, 10],
        xlabel="Distance along local image y-axis (pixels)",
        ylabel="Local x (pixels)",
    )
    ax.yaxis.labelpad = 3
    ax.xaxis.labelpad = 2
    for k, linepoly in geo["before"]:
        xx, yy = np.array(linepoly).T
        ax.plot(yy, xx, color=pale, lw=1.18, zorder=1)
    x, y = np.array(geo["ref"]).T
    ax.scatter(y, x, s=4, color=ink, lw=0, zorder=2)
    x, y = np.array(geo["proposal_points"]).T
    hit = np.array(geo["hit"])
    ax.scatter(y[hit], x[hit], s=9, color=U, marker="s", lw=0, zorder=3)
    ax.scatter(y[~hit], x[~hit], s=14, color=O, marker="x", lw=1, zorder=4)
    items = [
        Line2D([], [], c=pale, lw=1.4, label="Earlier proposals"),
        Line2D([], [], c=ink, ls="", marker="o", ms=3, label="Reference samples"),
        Line2D([], [], c=U, ls="", marker="s", ms=3.6, label="New hit"),
        Line2D([], [], c=O, ls="", marker="x", ms=4, label="New nonhit"),
    ]
    fig.legend(
        handles=items,
        ncol=4,
        loc="center",
        bbox_to_anchor=(0.52, 0.886),
        handlelength=1.6,
        handletextpad=0.42,
        columnspacing=1.6,
    )
    fig.text(0.012, 0.285, "b", fontweight="bold", fontsize=11)
    fig.text(
        0.052,
        0.285,
        "Change for the photograph after batch action 80",
        fontweight="bold",
        fontsize=9.7,
    )
    cols = ["submitted", "hit", "covered", "allocated", "O", "U"]
    for col, lab in enumerate(["Submitted", "Hit", "Reached", "Allocated", "O (%)", "U (%)"]):
        x = 0.288 + col * 0.133
        clr = [ink] * 4 + [O, U]
        fig.text(x, 0.207, lab, ha="right", color=clr[col], fontweight="bold", fontsize=8.8)
        for i, s in enumerate([a, b]):
            fig.text(x, 0.14 - i * 0.066, format(s[cols[col]], ".2f"), ha="right", fontsize=9)
    for i, label in enumerate(["Before", "After"]):
        fig.text(0.054, 0.14 - i * 0.066, label, fontsize=9)
    for y in [0.19, 0.044]:
        fig.add_artist(
            Line2D([0.052, 0.955], [y, y], lw=0.65, color=pale, transform=fig.transFigure)
        )
    write(fig, "S2")


def sharing():
    rows = read(out / "competition_batches.csv")
    fig = plt.figure(figsize=(width, 3.32))
    marks = ["O", "local", "shared", "U"]
    for j, t in enumerate(["masonry", "bfdd"]):
        ax = fig.add_axes([0.102 + 0.477 * j, 0.20, 0.397, 0.654])
        cur = [
            q
            for q in rows
            if q["arm"] == p
            and q["source"] == t
            and q["timing"] == "full"
            and q["graph"] == "segment"
        ]
        assert len(cur) == (42 if j == 0 else 8)
        V = np.column_stack([vec(cur, c) for c in marks])
        x = np.arange(4)
        m = np.average(V, axis=0, weights=vec(cur, "n"))
        if not j:
            assert (V[:, :2] < 0).all() and (V[:, 2:] > 0).all()
        rgb = U if not j else O
        ax.axvspan(1.0, 2.0, color=shade, zorder=0)
        for one in V:
            ax.plot(
                x,
                one,
                c="#778E99",
                lw=0.65 if j == 0 else 0.9,
                alpha=0.42 if not j else 0.80,
                zorder=2,
            )
        ax.plot(
            x, m, c=rgb, lw=2.1, marker="o" if not j else "s", ms=5, mec="white", mew=0.7, zorder=4
        )
        for k, v in enumerate(m):
            delta = 11 if (k >= 2 and not j) else -12
            ax.annotate(
                ("%+.2f" % v).replace("-", "−"),
                (k, v),
                xytext=(0, delta),
                textcoords="offset points",
                ha="center",
                color=rgb,
                va="center",
                fontweight="bold",
                fontsize=8.4,
                bbox=dict(boxstyle="square,pad=0.13", fc="white", ec="none", alpha=0.90),
                zorder=6,
            )
        ax.set(xlim=(-0.36, 3.36), xticks=x, xticklabels=["F(H,G)", "F(J,G)", "F(T,G)", "F(T,T)"])
        if j == 0:
            ax.set(
                ylabel="Planner minus rule (percentage points)",
                ylim=(-11, 30),
                yticks=[-10, 0, 10, 20, 30],
            )
        else:
            ax.set(ylim=(-7, 4), yticks=[-6, -4, -2, 0, 2, 4])
        assert V.min() > ax.get_ylim()[0] and V.max() < ax.get_ylim()[1], (j, V.min(), V.max())
        frame(ax, "y", True)
        note(ax, "ab"[j], ["Masonry vs Marginal", "BFDD vs NormArc"][j], -0.042)
    keys(
        fig,
        0.052,
        [
            Line2D([], [], c=pale, lw=0.85, label="One batch"),
            Line2D([], [], c=ink, lw=1.9, marker="o", ms=4, label="Mean over photographs"),
            Rectangle((0, 0), 1, 1, fc=shade, ec="#9CB7C5", lw=0.6, label="Sharing imposed"),
        ],
    )
    write(fig, 3)


def main():
    example()
    forest()
    sharing()
    scatter()
    trajectory()
    planner()
    spatial()
    traced_case()


if __name__ == "__main__":
    main()
