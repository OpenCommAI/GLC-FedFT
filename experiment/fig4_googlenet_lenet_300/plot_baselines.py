"""Typeset the three baseline client-mean test CE series in the Fig. 4 style."""
import csv
from math import isfinite
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import Bbox


HERE = Path(__file__).resolve().parent / "figures"
PLOTS = {
    "local": ("Local FT design", "#ff0000"),
    "fixed": ("LAM-assisted FT design", "#0000ff"),
    "feddpa_cosine": ("FedDPA-T", "#edbd00"),
}
FONT = "Times New Roman"
WIDTH, HEIGHT, SCALE = 848, 616, 200


def read_data():
    with (HERE / "comparison_metrics_three.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if {r["method"] for r in rows} != set(PLOTS):
        raise ValueError("Unexpected method list")
    for method, (label, color) in PLOTS.items():
        data = [r for r in rows if r["method"] == method]
        rounds = [int(r["round"]) for r in data]
        loss = [float(r["test_ce"]) for r in data]
        if rounds != list(range(301)) or not all(isfinite(y) and 1.2 < y < 2.4 for y in loss):
            raise ValueError(f"Check round sequence or loss limits for {method}")
        yield label, color, rounds, loss


def render():
    font_manager.findfont(FONT, fallback_to_default=False)
    plt.rcParams.update({
        "font.family": FONT, "font.size": 7.6, "pdf.fonttype": 42,
        "axes.edgecolor": "#383838", "axes.linewidth": .4,
        "path.simplify": False, "figure.facecolor": "white", "axes.facecolor": "white",
    })
    fig = plt.figure(figsize=(WIDTH / SCALE, HEIGHT / SCALE), dpi=SCALE)
    ax = fig.add_axes([181 / WIDTH, (HEIGHT-423) / HEIGHT, 523 / WIDTH, 387 / HEIGHT])
    ax.set_axisbelow(True)
    ax.grid(True, color="#dedede", linewidth=.35)
    ax.set(xlim=(0, 300), ylim=(1.2, 2.4))
    ax.set_xticks(range(0, 301, 30))
    ax.set_yticks([i/10 for i in range(12, 25, 2)])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax.tick_params(axis="both", direction="in", top=True, right=True, length=2.2,
                   color="#383838", width=.4, pad=2.65)
    ax.set_xlabel("Communication round", fontsize=8.5, labelpad=1.25)
    ax.set_ylabel("local average loss", fontsize=8.5, labelpad=1.25)
    for label, color, x, y in read_data():
        ax.plot(x, y, label=label, color=color, lw=.98, solid_capstyle="butt",
                solid_joinstyle="round", zorder=3)
    leg = ax.legend(loc="upper right", bbox_to_anchor=(.913, .962),
                    borderaxespad=0, frameon=True, fancybox=False, framealpha=1,
                    facecolor="white", edgecolor="#3e3e3e", fontsize=7.35,
                    handlelength=2.2, handletextpad=.18, borderpad=.38, labelspacing=.39)
    leg.get_frame().set_linewidth(.4)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = leg.get_window_extent(renderer).expanded(1.02, 1.07)
    for line in ax.lines:
        if line.get_transform().transform_path(line.get_path()).intersects_bbox(bounds, filled=False):
            raise ValueError("A curve runs under the legend")
    panel = ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())
    panel = Bbox.from_extents(panel.x0-.05, panel.y0-.05, panel.x1+.05, panel.y1+.05)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"test_ce_three_baselines.{ext}", dpi=600,
                    bbox_inches=panel, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    render()
