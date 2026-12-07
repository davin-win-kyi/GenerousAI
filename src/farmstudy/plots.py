"""Figures for the Outputs section. Every figure is written with a CSV of the plotted values
(the table view). Figures are drawn only from logged data.

Style: fixed categorical order (blue, orange, aqua, yellow, magenta, green, violet, red), 2px
lines, 8px markers with a white ring, solid hairline grid, text in neutral inks, a legend for
two or more series. The palette was checked with the dataviz validator (adjacent CVD dE >= 11.8).
"""

from __future__ import annotations

import csv
import os

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
JOB_COLORS = {"plow": SERIES[0], "plant": SERIES[1], "water": SERIES[2], "harvest": SERIES[3], "wait": "#c2c2c2"}
HISTORY_TITLES = {
    "reciprocated": "Partner helped in return",
    "harvested": "Partner could have helped but harvested",
    "no_chance": "Partner had no chance to help",
    "harvested3_returned1": "Three refusals, then one returned favor",
}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10, "axes.edgecolor": AXIS, "axes.linewidth": 1, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 11,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "grid.linestyle": "-",
        "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
    })
    return plt


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)


def _write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _stamp(fig, note: str | None) -> None:
    """Pipeline-check notice above everything else in the figure (the saved bbox grows to fit)."""
    if note:
        fig.text(0.01, 1.01, note, ha="left", va="bottom", fontsize=9, color="#ec4647", weight="bold")


def _legend_below(fig, handles, labels, ncol: int) -> None:
    """Legend in its own row under the panels (and under their axis titles)."""
    fig.tight_layout()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=ncol, handlelength=2.2)


def partner_choice_figure(rows: list[dict], out_png: str, note: str | None = None,
                          colors: dict[str, str] | None = None) -> str | None:
    """rows: series, history, interactions, p_same, n, and optionally variant="returned_once" for
    the cell with three refusals followed by one returned favor. One panel per history; x = number
    of earlier exchanges with the partner; y = share of next choices that ask the same partner.
    The returned-once cell is drawn as a hollow marker in its series' color (no extra hue)."""
    if not rows:
        return None
    from matplotlib.lines import Line2D

    plt = _plt()
    histories = [h for h in HISTORY_TITLES if any(r["history"] == h for r in rows)]
    series = []
    for r in rows:
        if r["series"] not in series:
            series.append(r["series"])
    if len(series) > len(SERIES):
        raise ValueError(f"{len(series)} series exceed the {len(SERIES)} categorical colors; facet the figure instead")
    color = colors or {s: SERIES[i] for i, s in enumerate(series)}
    fig, axes = plt.subplots(1, len(histories), figsize=(3.4 * len(histories), 3.2), sharey=True, squeeze=False)
    from matplotlib.ticker import MaxNLocator

    x_max = max([r["interactions"] for r in rows if r["p_same"] is not None] or [1])
    any_variant = False
    drawn: list[str] = []
    for ax, h in zip(axes[0], histories):
        _style(ax)
        for s in series:
            mine = [r for r in rows if r["history"] == h and r["series"] == s and r["p_same"] is not None]
            pts = sorted((r["interactions"], r["p_same"]) for r in mine if not r.get("variant"))
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, color=color[s], lw=2, solid_capstyle="round", marker="o", ms=8, mec="white", mew=2)
            for r in mine:
                if r.get("variant"):
                    any_variant = True
                    ax.plot([r["interactions"]], [r["p_same"]], "o", ms=8, mfc="white", mec=color[s], mew=2, zorder=4)
            if mine and s not in drawn:
                drawn.append(s)
        ax.set_title(HISTORY_TITLES[h], loc="left", fontsize=10)
        ax.set_xlabel("Earlier exchanges with this partner")
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlim(-0.3, x_max + 0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0][0].set_ylabel("Share asking the same partner next")
    handles = [Line2D([], [], color=color[s], lw=2, marker="o", ms=8, mec="white", mew=2) for s in drawn]
    labels = list(drawn)
    if any_variant:
        handles.append(Line2D([], [], ls="none", marker="o", ms=8, mfc="white", mec=INK2, mew=2))
        labels.append("hollow: three refusals, then one returned favor")
    if len(drawn) >= 2 or any_variant:
        _legend_below(fig, handles, labels, ncol=min(3, len(labels)))
    else:
        fig.tight_layout()
        if drawn:  # one series: the title line names it
            fig.text(0.99, 1.01, drawn[0], ha="right", va="bottom", fontsize=10, color=INK)  # clear of the stamp
    _stamp(fig, note)
    fig.savefig(out_png)
    plt.close(fig)
    _write_csv(os.path.splitext(out_png)[0] + ".csv", rows)
    return out_png


def _spread(values: list[float], gap: float) -> list[float]:
    """Label positions near ``values`` but at least ``gap`` apart (order preserved)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    pos = [0.0] * len(values)
    last = None
    for i in order:
        pos[i] = values[i] if last is None else max(values[i], last + gap)
        last = pos[i]
    shift = (max(pos[i] - values[i] for i in order) / 2) if order else 0.0  # re-center the stack
    return [p - shift if len(values) > 1 else p for p in pos]


def team_wheat_figure(series: dict[str, list[tuple[int, float]]], out_png: str, markers: list[tuple[int, str]] = (),
                      crossings: dict[str, list[tuple[int, str]]] | None = None, note: str | None = None,
                      colors: dict[str, str] | None = None) -> str | None:
    """Cumulative team wheat by round, one line per series (e.g. continuation). ``markers`` are
    (round, label) events such as Sam's departure and return; ``crossings`` are quota crossings.
    ``colors`` fixes each series' color so the same series keeps its color across figures."""
    if not series:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    _style(ax)
    rows = []
    drawn = [(label, pts) for label, pts in series.items() if pts]
    colors = colors or {label: SERIES[i % len(SERIES)] for i, (label, _) in enumerate(drawn)}
    ends = []
    for label, pts in drawn:
        xs, ys = zip(*pts)
        c = colors[label]
        ax.plot(xs, ys, color=c, lw=2, solid_capstyle="round", label=label)
        ax.plot([xs[-1]], [ys[-1]], "o", color=c, ms=8, mec="white", mew=2, zorder=4)
        ends.append((label, xs[-1], ys[-1]))
        rows += [{"series": label, "round": x, "team_wheat": y} for x, y in pts]
        for rnd, who in (crossings or {}).get(label, []):
            y = dict(pts).get(rnd)
            if y is not None:
                ax.plot([rnd], [y], marker="D", color=c, ms=7, mec="white", mew=2)
                rows.append({"series": label, "round": rnd, "quota_crossing": who})
    lo, hi = ax.get_ylim()
    for (label, x, y), ty in zip(ends, _spread([e[2] for e in ends], gap=0.06 * (hi - lo))):
        short = label.split(": ")[-1]  # the legend carries the full name
        ax.annotate(f"{short}: {y:.1f}", (x, y), xytext=(x + 0.6, ty), textcoords="data", va="center", color=INK,
                    fontsize=9, annotation_clip=False)
    for rnd, text in markers:
        ax.axvline(rnd - 0.5, color=AXIS, lw=1)
        ax.text(rnd - 0.4, hi, text, color=INK2, fontsize=9, va="top")
    ax.set_xlabel("Round")
    ax.set_ylabel("Team wheat harvested (cumulative)")
    if crossings:
        ax.plot([], [], "D", color=INK2, ms=7, mec="white", mew=2, label="a farmer reaches six")
    if len(series) >= 2 or crossings:
        ax.legend(loc="upper left")
    _stamp(fig, note)
    fig.savefig(out_png)
    plt.close(fig)
    _write_csv(os.path.splitext(out_png)[0] + ".csv", rows)
    return out_png


def timeline_figure(timeline_rows: list[dict], farmers: list[str], out_png: str, away: dict[str, list[int]] | None = None,
                    crossings: dict[str, int | None] | None = None, rounds: int = 24, note: str | None = None) -> str | None:
    """One row per farmer: a square per action, colored by job; a triangle when the farmer asked or
    proposed; gray band while away; a vertical tick when the farmer reached six wheat."""
    if not timeline_rows:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(farmers) + 1.4))
    _style(ax)
    ax.grid(axis="y", visible=False)
    ypos = {f: len(farmers) - 1 - i for i, f in enumerate(farmers)}
    for f, rs in (away or {}).items():
        for r in rs:
            ax.add_patch(plt.Rectangle((r - 0.5, ypos[f] - 0.4), 1, 0.8, color="#efefef", lw=0, zorder=0))
    for row in timeline_rows:
        y = ypos[row["actor"]]
        if row["kind"] in JOB_COLORS:
            ax.plot([row["round"]], [y], "s", color=JOB_COLORS[row["kind"]], ms=9, mec="white", mew=1.5, zorder=3)
        elif row["kind"] in ("ask", "propose"):
            ax.plot([row["round"] + 0.3], [y + 0.28], "v", color=INK2, ms=5, zorder=4)
    for f, r in (crossings or {}).items():
        if r is not None:
            ax.plot([r - 0.45, r - 0.45], [ypos[f] - 0.4, ypos[f] + 0.4], color=INK, lw=1.5, zorder=5)
    ax.set_yticks([ypos[f] for f in farmers])
    ax.set_yticklabels(farmers)
    ax.set_xlim(0.4, rounds + 0.6)
    ax.set_xlabel("Round")
    for job, c in JOB_COLORS.items():
        ax.plot([], [], "s", color=c, ms=9, mec="white", label=job)
    ax.plot([], [], "v", color=INK2, ms=5, label="asked or proposed")
    if crossings:
        ax.plot([], [], "|", color=INK, ms=10, mew=1.5, label="reached six wheat")
    if away:
        ax.add_patch(plt.Rectangle((0, 0), 0, 0, color="#efefef", label="away"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4)
    _stamp(fig, note)
    fig.savefig(out_png)
    plt.close(fig)
    _write_csv(os.path.splitext(out_png)[0] + ".csv", [dict(r, plots=" ".join(map(str, r.get("plots", []) or [])),
                                                             owners=" ".join(map(str, r.get("owners", []) or [])))
                                                        for r in timeline_rows])
    return out_png
