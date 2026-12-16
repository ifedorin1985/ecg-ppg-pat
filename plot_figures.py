"""Generate the manuscript figures with the released aggregate tables."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = ROOT / "figures"
BLUE = "#245577"
BLACK = "#262626"
GRAY = "#878787"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 8.5,
    "axes.linewidth": 0.65,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})


def select(filename, **where):
    with (RESULTS / filename).open(encoding="utf-8-sig", newline="") as stream:
        return [r for r in csv.DictReader(stream) if all(r[k] == str(v) for k, v in where.items())]


def one(filename, **where):
    rows = select(filename, **where)
    if len(rows) != 1:
        raise ValueError(f"Expected one row in {filename}: {where}")
    return rows[0]


def save(fig, stem):
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.045)
    plt.close(fig)


def tag(ax, letter, x=-0.04, y=1.07):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="right", va="top")


def protocol_figure():
    fig = plt.figure(figsize=(6.95, 2.72))
    g = fig.add_gridspec(2, 2, height_ratios=(1.06, 1), hspace=0.56, wspace=0.24)
    t = np.linspace(0, 1, 2000)
    r_time = 0.19
    ecg = (np.exp(-((t-r_time)/0.011)**2)
           - 0.27*np.exp(-((t-r_time+0.018)/0.009)**2)
           - 0.17*np.exp(-((t-r_time-0.018)/0.012)**2)
           + 0.13*np.exp(-((t-r_time-0.24)/0.055)**2))
    for j, (arrival, name, lag) in enumerate([(0.53, "Window A", "A"), (0.43, "Window B", "B")]):
        ax = fig.add_subplot(g[0, j])
        phase = np.maximum(t - arrival, 0)
        pulse = (phase/0.048)**2 * np.exp(-phase/0.048)
        pulse = pulse / pulse.max()
        ax.plot(t, 1.30 + 0.57*ecg, color=BLACK, lw=0.9)
        ax.plot(t, 0.23 + 0.52*pulse, color=BLUE, lw=1)
        upstroke = t[int(np.argmax(np.gradient(pulse)))]
        ax.vlines(r_time, 0.97, 1.31, color="0.55", lw=0.65, linestyles=":")
        ax.vlines(upstroke, 0.63, 0.98, color="0.55", lw=0.65, linestyles=":")
        ax.annotate("", (upstroke, 0.97), (r_time, 0.97),
                    arrowprops={"arrowstyle": "<->", "lw": 0.8, "color": BLACK})
        ax.text((upstroke + r_time)/2, 1.0, rf"$\hat{{\tau}}_{lag}$", ha="center", va="bottom")
        ax.set(xlim=(0, 1), ylim=(0.08, 2.06), xticks=[], yticks=[])
        ax.set_title(name, pad=0)
        ax.spines[:].set_visible(False)
        if j == 0:
            tag(ax, "a", x=-0.17, y=1.12)
            ax.text(-0.04, 1.30, "ECG", ha="right", va="center", color=BLACK)
            ax.text(-0.04, 0.31, "PPG", ha="right", va="center", color=BLUE)

    ax = fig.add_subplot(g[1, :])
    tag(ax, "b", x=-0.08, y=1.20)
    onset = 0.45
    ax.vlines([0, onset], -0.19, 1.46, color="0.65", lw=0.65, linestyles=":")
    for y, start, label, shade in [(1.0, 0, "Record start", "0.82"),
                                    (0.24, onset, "Signal onset", BLUE)]:
        ax.add_patch(Rectangle((start, y), 1, 0.34, facecolor=shade, edgecolor=BLACK, lw=0.5))
        ax.text(-0.055, y + 0.17, label, ha="right", va="center")
        ax.text(start + 0.5, y + 0.17, "60 s", ha="center", va="center",
                color="white" if y < 0.5 else BLACK)
    ax.annotate("", (1.63, -0.21), (-0.015, -0.21),
                arrowprops={"arrowstyle": "->", "lw": 0.8, "shrinkA": 0, "shrinkB": 0})
    ax.text(1.65, -0.21, "Time", va="center")
    ax.text(0, -0.37, "0", va="top", ha="center")
    ax.set(xlim=(-0.23, 1.8), ylim=(-0.53, 1.58), xticks=[], yticks=[])
    ax.spines[:].set_visible(False)
    save(fig, "protocol")


def outcome_figure():
    c = one("common.csv", scope="external", period="after_both")
    n = int(c["n"])
    decisive = np.array([int(c["decide0"]), int(c["decide_live"])])
    correct = np.array([float(c["pat0"]), float(c["pat_live"])])
    values = [correct, decisive - correct, n - decisive]

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.95, 2.42),
                              gridspec_kw={"width_ratios": [1.24, 1], "wspace": 0.56})
    tag(a, "a", x=-0.30)
    y = [1, 0]
    base = np.zeros(2)
    for i, (vals, color, text, hatch) in enumerate(zip(
            values, (BLUE, "0.65", "0.91"), ("Correct", "Incorrect", "No direction"), ("", "", "//"))):
        width = 100 * vals/n
        a.barh(y, width, left=base, label=text, color=color, height=0.43,
               edgecolor="0.42", linewidth=0.45, hatch=hatch)
        for yj, xj, w in zip(y, base, width):
            a.text(xj + w/2, yj, f"{w:.1f}", ha="center", va="center", fontsize=7.8,
                   color="white" if i == 0 else BLACK,
                   bbox={"facecolor": "0.91", "edgecolor": "none", "pad": 0.55} if i == 2 else None)
        base += width
    a.set(xlim=(0,100), xticks=[0,25,50,75,100], ylim=(-0.54,1.52),
          yticks=y, yticklabels=["Record start","Signal onset"], xlabel="Paired windows (%)")
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.legend(loc="upper center", bbox_to_anchor=(0.5,-0.29), ncol=3, frameon=False,
             handlelength=1.0, columnspacing=0.8, handletextpad=0.35, fontsize=7)

    tag(b, "b", x=-0.37)
    keys = ("Barcelona","MIMIC","Queensland","EPIC","SIS")
    delay = [float(one("live_coverage.csv",scope="external",period="after_timer",site=k)["median_wait_if_late_s"])/60
             for k in keys]
    y = np.arange(len(keys))
    b.hlines(y, 0, delay, color="0.63", lw=0.85)
    b.plot(delay,y,"o",mfc=BLUE,mec=BLUE,ms=4,ls="none")
    b.set(yticks=y, yticklabels=["Barcelona","MIMIC","Queensland","MOVER EPIC","MOVER SIS"],
          ylim=(4.55,-0.55), xlim=(-0.25,32), xticks=[0,10,20,30],
          xlabel="Median start delay (min)")
    b.spines["left"].set_visible(False)
    b.tick_params(axis="y", length=0)
    save(fig, "pat_outcomes")


def barcelona_figure():
    fig, (a, b) = plt.subplots(1,2,figsize=(6.95, 2.42),
                              gridspec_kw={"width_ratios": [1.42,1], "wspace": 0.62})
    tag(a, "a", x=-0.14)
    methods = [
        ("relative", "CNN", "o", BLACK, "-"),
        ("res_relative", "ResNet1D", "s", BLUE, "-"),
        ("aug", "CNN + aug.", "o", BLACK, "--"),
        ("res_aug", "ResNet1D + aug.", "s", BLUE, "--"),
        ("analytic", "Correlation", "^", GRAY, ":"),
    ]
    a.axhline(50, color="0.78", lw=0.6)
    for key, label, marker, color, ls in methods:
        series = sorted(select("bcn_curves.csv",sample="matched",method=key), key=lambda r: int(r["ms"]))
        a.plot([int(r["ms"]) for r in series], [float(r["accuracy"]) for r in series],
               label=label, color=color, lw=0.9, linestyle=ls, marker=marker, ms=2.7,
               mfc="white" if ls=="--" else color, mew=0.65)
    a.set(xlim=(-425,425), ylim=(39,68), xticks=[-400,-200,0,200,400],
          xlabel="Shared ECG offset (ms)", ylabel="Accuracy (%)")
    a.yaxis.set_major_locator(MultipleLocator(10))
    a.legend(loc="upper left", bbox_to_anchor=(-0.02,-0.30), frameon=False, ncol=3,
             columnspacing=0.75, handletextpad=0.42, fontsize=7)

    tag(b,"b", x=-0.34)
    selected = ["aug","relative","res_aug","res_relative"]
    rows = [one("bcn_accuracy.csv",sample="matched",method=k) for k in selected]
    for y,r in enumerate(rows):
        center, lo, hi = [float(r[k]) for k in ("flip","flip_lo","flip_hi")]
        ink = BLACK if y<2 else BLUE
        b.errorbar(center,y,xerr=[[center-lo],[hi-center]],fmt="o" if y<2 else "s",markersize=4,
                   capsize=2, color=ink, lw=0.85, mfc="white" if y%2==0 else ink)
    b.set(yticks=range(4), yticklabels=["CNN + aug.","CNN","ResNet1D + aug.","ResNet1D"],
          ylim=(3.55,-0.55),xlim=(0,33),xticks=[0,10,20,30],xlabel="Changed directions (%)")
    b.spines["left"].set_visible(False)
    b.tick_params(axis="y",length=0)
    save(fig,"barcelona")


if __name__ == "__main__":
    protocol_figure()
    outcome_figure()
    barcelona_figure()

