"""Regenerate three aggregate figures without any video or feature access.

Requires numpy and matplotlib. Run from the project root:
python tools/plot_timing.py
For Chinese labels: python tools/plot_timing.py zh
"""

from pathlib import Path
import csv
import sys
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import colors, pyplot as plt, font_manager
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties

W = Path(__file__).resolve().parents[1]
lang = sys.argv[1] if len(sys.argv) > 1 else "en"
if lang not in ("zh", "en"):
    raise SystemExit("choose en or zh")
cn = lang == "zh"
installed = {i.name for i in font_manager.fontManager.ttflist}
face = next(
    (name for name in ["Arial", "Liberation Sans", "DejaVu Sans"] if name in installed),
    "DejaVu Sans",
)
han = next(
    (
        name
        for name in [
            "Microsoft YaHei",
            "Noto Sans CJK SC",
            "Source Han Sans CN",
            "PingFang SC",
            "SimHei",
        ]
        if name in installed
    ),
    None,
)
if cn and not han:
    raise SystemExit("Use English or install a CJK font, for example Noto Sans CJK SC.")
mpl.rcParams.update(
    {
        "font.family": face,
        "font.size": 8,
        "axes.unicode_minus": True,
        "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "butt",
    }
)


def tr(a, b):
    return b if cn else a


def read(k):
    (f,) = (W / "results/timing").glob("*/" + k + ".csv")
    with f.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def only(a, **kw):
    (z,) = [r for r in a if all(r[k] == str(v) for k, v in kw.items())]
    return z


def num(x, n=1, plus=False):
    q = f"{x:+.{n}f}" if plus else f"{x:.{n}f}"
    return q.replace("-", "−")


def cc(colors0):
    return colors.LinearSegmentedColormap.from_list("scale", colors0, N=1024)


ink = "#132B43"
sub = "#40566B"
soft = "#62778A"
hair = "#D2DFE7"
wash = "#F1F6FA"
blue = "#23568E"
turq = "#007A73"
orange = "#BE531F"
salmon = "#E46B36"
gold = "#FFAF40"
purple = "#62489A"
seq = cc(["#F2F7FA", "#C0E5E2", "#66C1BC", "#198D9A", "#14598A", "#132F60"])
seq2 = cc(["#EFF5FA", "#CFDAF0", "#8EAFD9", "#4C7CB5", "#264D90", "#142A57"])
bi = cc(["#9F3B22", "#ED8856", "#F7D7BF", "#F7F8F8", "#B9E2D8", "#41ABA3", "#00625F"])


def ctext(c):
    rgb = np.array(colors.to_rgb(c))
    y = np.dot(
        np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4),
        [0.2126, 0.7152, 0.0722],
    )
    return "#FFFFFF" if y < 0.26 else "#102941"


def make(w, h):
    global fig, ax, Wd, H, labels
    Wd = w
    H = h
    labels = []
    fig = plt.figure(figsize=(w / 72, h / 72), dpi=144, facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_axis_off()


def txt(x, y, t, size=8.2, col=ink, b=False, ha="center", rot=0):
    t = str(t)
    zh = any("\u4e00" <= c <= "\u9fff" or c in "，：（）→" for c in t)
    fp = FontProperties(
        family=han if zh and han else face,
        weight="bold" if b else "normal",
        size=size * (0.965 if face == "DejaVu Sans" else 1),
    )
    ob = ax.text(
        x,
        H - y,
        t,
        fontproperties=fp,
        color=col,
        rotation=rot,
        ha=ha,
        va="center",
        zorder=10,
    )
    labels.append(ob)


def line(x, y, u, v, c=hair, w=0.64, ls="-", z=2):
    ax.plot([x, u], [H - y, H - v], color=c, lw=w, ls=ls, zorder=z)


def rect(x, y, w, h, fc, ec="none", lw=0, z=1):
    ax.add_patch(
        Rectangle((x, H - y - h), w, h, facecolor=fc, edgecolor=ec, lw=lw, zorder=z)
    )


def pt(x, y, c=blue, sz=4.8, m="o", fc=None, ec="white", ew=0.55, z=6):
    ax.plot(
        x,
        H - y,
        marker=m,
        ms=sz,
        mec=ec,
        mew=ew,
        mfc=fc or c,
        ls="none",
        color=c,
        zorder=z,
    )


def ci(X, y, lower, m, h, c, shape="o", size=5.5):
    line(X(lower), y, X(h), y, c, 1.26, z=4)
    for q in [lower, h]:
        line(X(q), y - 2, X(q), y + 2, c, 0.8, z=4)
    pt(X(m), y, c, size, shape)


def strip(x, y, w, cm=seq, h=4):
    a = cm(np.linspace(0.0, 1.0, 256)[None])
    ax.imshow(
        a,
        extent=(x, x + w, H - y - h, H - y),
        aspect="auto",
        interpolation="nearest",
        zorder=2,
    )


def axis(X, ticks, y0, y1, origin=0, fmt=lambda v: str(v), dy=8):
    for t in ticks:
        line(
            X(t),
            y0,
            X(t),
            y1,
            sub if t == origin else hair,
            0.78 if t == origin else 0.47,
            (0, (2, 2)) if t == origin else "-",
            2,
        )
        txt(X(t), y1 + dy, fmt(t), 7.45, sub, t == origin)


def export(key):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for t in labels:
        q = t.get_window_extent(renderer)
        if min(q.x0, q.y0) < -1 or q.x1 > Wd * 2 + 1 or q.y1 > H * 2 + 1:
            raise ValueError("Text outside the axes: " + t.get_text())
    f = W / "figures/timing" / (key + "_" + lang + ".png")
    f.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f, dpi=210, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)
    print(f.name)


def origin():
    src = read("native_confusion")
    make(234, 114)
    txt(5.3, 54, tr("Audio shift", "语音移位"), 8, sub, True, rot=90)
    for i, fit in enumerate(("fixed", "balanced")):
        col = 16 + 111 * i
        v = np.array(
            [
                [
                    float(
                        only(src, job=4, path="branch", ranker=fit, audio=r, visual=c)[
                            "fraction"
                        ]
                    )
                    for c in range(3)
                ]
                for r in range(3)
            ]
        )
        np.testing.assert_allclose(v.sum(1), 1, atol=0.000001)
        ttl = [
            tr("Fit on shift 0", "仅用起点 0 训练"),
            tr("Fit on all shifts", "用三个起点训练"),
        ][i]
        txt(col + 48, 6, ttl, 8.5, ink, True)
        txt(col + 51, 18, tr("Selected visual shift", "画面移动的步数"), 7.3, sub)
        for j, k in enumerate(["0", "+1", "+2"]):
            txt(col + 20 + 29 * j, 29, k, 7.6, sub, True)
            txt(col + 3.9, 42 + 16.5 * j, k, 7.15, sub, True, "right")
            for column in range(3):
                x, y = col + 20 + 29 * column, 42 + 16.5 * j
                c = seq(v[j, column])
                rect(x - 14, y - 7.8, 28, 15.6, c)
                if j == column:
                    rect(x - 13.6, y - 7.3, 27.2, 14.6, "none", gold, 1.15, 4)
                txt(x, y, num(100 * v[j, column]), 8.55, ctext(c), True)
        txt(
            col + 49,
            91,
            tr("Balanced", "三起点均值") + "  " + num(100 * np.trace(v) / 3, 2) + "%",
            8.45,
            ink,
            True,
        )
    line(118, 3, 118, 94)
    rect(9, 103, 8, 6, "white", gold, 1)
    txt(21, 106, tr("Target", "正确位置"), 7.45, sub, False, "left")
    txt(79, 106, "0", 7.3, sub)
    strip(86, 103, 83, seq, 5)
    txt(175, 106, "100%", 7.3, sub, False, "left")
    txt(233, 106, tr("row %", "行占比"), 7.25, sub, False, "right")
    return export("origin")


def probes():
    make(486, 175)
    meta = read("native_summary")
    cirows = read("native_probes")
    names = ["MAG-BERT", "MulT-W", "MulT-I", "MAG-BERT", "MulT-W", "MulT-A", "MulT-B"]
    yy = [39, 56, 73, 95, 112, 129, 146]
    jobs = [1, 2, 6, 3, 7, 4, 5]
    for j, (k, label) in enumerate(
        [
            ("input", tr("Input features", "输入特征")),
            ("branch", tr("Fusion layers", "融合层")),
        ]
    ):
        L = 108 + j * 191
        txt(L + 80, 7, label, 9.35, ink, True)
        line(L - 7, 16, L + 171, 16)

        def X(x):
            return L + 74 + 1.44 * x

        txt(L + 10, 25, tr("Fixed", "固定"), 7.6, blue, True)
        txt(L + 45, 25, tr("Balanced", "轮换"), 7.45, turq, True)
        txt(L + 115, 25, tr("Drop (pp)", "降幅（百分点）"), 7.65, ink, True)
        axis(X, [-10, 0, 20, 40, 60], 32, 154, fmt=lambda x: num(x, 0), dy=9)
        for t, (job, y) in enumerate(zip(jobs, yy)):
            s = only(meta, job=job, path=k)
            f = only(cirows, job=job, path=k, contrast="shortcut_gap")
            if j == 0:
                txt(70, y, names[t], 8.3, ink, job == 4, "right")
                txt(99, y, f"{int(s['active']):,}", 7.55, sub, False, "right")
            txt(L + 10, y, num(float(s["top1"]) * 100), 8.0, blue, True)
            txt(L + 45, y, num(float(s["balanced_top1"]) * 100), 8.0, turq, True)
            a, b, c = [float(f[m]) * 100 for m in ("lower", "estimate", "upper")]
            assert abs(b - float(s["fixed_gap"]) * 100) < 1.0e-6
            ci(X, y, a, b, c, blue if not j else turq, "o" if not j else "D", 5.2)
    for x, y, t in [(6, 56, "MOSI"), (6, 120.5, "MOSEI")]:
        txt(x, y, t, 8.6, ink, True, rot=90)
    txt(70, 25, tr("Model", "模型"), 7.7, sub, True, "right")
    txt(99, 25, tr("n", "句数"), 7.6, sub, True, "right")
    line(0, 84, 483, 84)
    line(285.5, 1, 285.5, 157)
    return export("probes")


def order():
    P = read("pairs")
    make(486, 213)
    tr("Control", "对照")
    txt(2, 8, tr("Within-word controls", "词内对照"), 8.6, ink, True, "left")
    txt(2, 24, tr("ΔMAE × 1,000", "MAE 差 × 1,000"), 7.65, sub, False, "left")
    for x, group in enumerate(("all", "nonzero")):
        txt(
            5,
            75 + 70 * x,
            ([tr("All", "全量"), tr("Nonzero", "非零")][x]),
            7.65,
            sub,
            True,
            rot=90,
        )
        for i, name in enumerate(
            [
                tr("Joint off", "联合关闭"),
                tr("Both paths", "特征和门控"),
                tr("Gate only", "仅门控"),
                tr("Anchor fixed", "固定锚点"),
            ]
        ):
            txt(82, 51 + 16 * i + 70 * x, name, 8.15, ink, i == 1, "right")
    for j, d in enumerate(("mosi", "mosei")):
        a = 91 + 199 * j
        txt(a + 93, 8, d.upper(), 10, ink, True)
        line(a - 3, 16, a + 190, 16)
        txt(a + 43, 24, tr("Backbone seed", "随机种子"), 7.5, sub, True)
        txt(a + 143, 24, tr("Pooled estimate", "平均差值与区间"), 7.5, sub, True)
        for m, k in enumerate(["1", "11", "111"]):
            txt(a + 15 + 30 * m, 36, k, 7.5, sub, True)

        def X(v):
            return a + 117 + 51 * v

        axis(
            X, [-0.4, 0, 0.7, 1.4], 43, 177, fmt=lambda n: num(n, 1) if n else "0", dy=8
        )
        for x, group in enumerate(("all", "nonzero")):
            for i, k in enumerate(["off", "both", "gate", "anchor"]):
                y = 51 + 16 * i + 70 * x
                r = only(P, dataset=d, cohort=group, key=k)
                lo, mu, hi = [float(r[n]) * 1e3 for n in ("lo", "estimate", "hi")]
                assert lo >= -0.48 and hi <= 1.40
                ci(
                    X,
                    y,
                    lo,
                    mu,
                    hi,
                    blue if not x else turq,
                    "o" if not x else "D",
                    5.75,
                )
                for m, col in enumerate(("s1", "s11", "s111")):
                    v = float(r[col]) * 1e3
                    assert abs(v) <= 0.90
                    c = bi(0.5 + 0.5 * v / 0.9)
                    rect(a + 30 * m, y - 7.48, 29, 14.96, c)
                    txt(a + 14.5 + 30 * m, y, num(v, 3, True), 7.38, ctext(c), i == 1)
    line(285, 2, 285, 191)
    line(1, 110, 483, 110)
    strip(173, 198, 125, bi)
    txt(169, 200.5, "−0.9", 7.35, orange, True, "right")
    txt(301.5, 200.5, "+0.9", 7.35, turq, True, "left")
    txt(235, 208, "0", 6.5, sub)
    txt(
        141,
        200.5,
        tr("Control has lower MAE", "对照误差更低"),
        8.1,
        orange,
        True,
        "right",
    )
    txt(
        333,
        200.5,
        tr("Original has lower MAE", "原配对误差更低"),
        8.1,
        turq,
        True,
        "left",
    )
    return export("order")


if __name__ == "__main__":
    origin()
    probes()
    order()
