"""Figures for the progress report (report/progress.tex), computed from the raw per-task logs. Run from codesign/:

  ../project/.venv/bin/python report/make_progress_figs.py

Needs the git-ignored run logs under results/ (sweep, sweep_a, sweep_m, p3r, p3a, p3r_rate1.0, p3r_rate1.5,
longout). Every
number drawn is also written to report/figs/progress_fig_data.json, so the figures can be checked without the logs.

Rules followed, so that the figures hide nothing:
- every task of every run is included; no task class is dropped;
- every comparison is paired by (seed, task) and drawn with its 95% two-level bootstrap CI (resample seeds, then
  tasks within each seed: the same method as scripts/analyze_sweep_a.py);
- classes where our rules lose are drawn next to the ones where they win;
- the full distribution (CDF) is shown next to the mean, because means hide tails;
- results from different hosts or seed counts are labelled as such.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "report" / "figs"
DATA: dict = {}

GRAY, ORANGE, GREEN, BLUE, PURPLE, LIGHTBLUE = "#6b7280", "#eb6834", "#1baf7a", "#2a78d6", "#8b5cf6", "#8fb8e8"
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans", "axes.titlesize": 8})
RNG = np.random.default_rng(0)
NBOOT = 4000


# ---------------------------------------------------------------- data
def load(root: Path, kv: str = "kv1000"):
    """lat[cfg][(seed, task)] = latency; info[(seed, task)] = (shape, model_calls, n_tools) from the C0a run."""
    lat, info = defaultdict(dict), {}
    for f in sorted((root / kv).glob("s*/tasks_*.csv")):
        seed, cfg = f.parts[-2], f.stem.rsplit("_", 1)[-1]
        for row in csv.DictReader(f.open()):
            if row["latency"] in ("", "None"):
                continue
            key = (seed, row["task_id"])
            lat[cfg][key] = float(row["latency"])
            if cfg == "C0a":
                info[key] = (row["shape"], int(row["model_calls"]), int(row.get("n_tools") or 0))
    return lat, info


def boot(by_seed: list[np.ndarray]) -> tuple[float, float]:
    """95% CI of the pooled mean: resample seeds, then tasks within each seed."""
    k = len(by_seed)
    sums = np.zeros(NBOOT)
    cnts = np.zeros(NBOOT)
    picks = RNG.integers(0, k, size=(NBOOT, k))
    for j in range(k):
        for s in range(k):
            rows = picks[:, j] == s
            m = int(rows.sum())
            if not m:
                continue
            xs = by_seed[s]
            draw = xs[RNG.integers(0, len(xs), size=(m, len(xs)))]
            sums[rows] += draw.sum(axis=1)
            cnts[rows] += len(xs)
    means = np.sort(sums / cnts)
    return float(means[int(0.025 * NBOOT)]), float(means[int(0.975 * NBOOT)])


def by_seed(d: dict) -> list[np.ndarray]:
    g = defaultdict(list)
    for (s, _), v in d.items():
        g[s].append(v)
    return [np.array(g[s]) for s in sorted(g)]


def paired(base: dict, d: dict, keys=None) -> dict:
    """Seconds saved per task (base - cfg), paired; mean, CI, n tasks, n seeds."""
    diff = {k: base[k] - v for k, v in d.items() if k in base and (keys is None or k in keys)}
    bs = by_seed(diff)
    lo, hi = boot(bs)
    return dict(mean=float(np.mean(list(diff.values()))), lo=lo, hi=hi, n=len(diff), seeds=len(bs))


def level(d: dict, keys=None) -> dict:
    """Mean latency with CI, and percentiles, over the tasks in keys."""
    dd = {k: v for k, v in d.items() if keys is None or k in keys}
    xs = np.array(list(dd.values()))
    lo, hi = boot(by_seed(dd))
    return dict(mean=float(xs.mean()), lo=lo, hi=hi, p50=float(np.percentile(xs, 50)),
                p90=float(np.percentile(xs, 90)), n=len(xs), seeds=len({s for s, _ in dd}))


# ---------------------------------------------------------------- drawing helpers
def ci_rows(ax, rows, title, xlabel="seconds saved per task vs vLLM FCFS"):
    """Horizontal dot-and-whisker plot (95% CI). rows: (label, stats, colour), drawn top to bottom."""
    for i, (lab, s, c) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([s["lo"], s["hi"]], [y, y], color=c, lw=1.6, solid_capstyle="round")
        ax.plot(s["mean"], y, "o", color=c, ms=6, mec="white", mew=0.8, zorder=3)
        sig = "*" if s["lo"] > 0 or s["hi"] < 0 else ""
        ax.annotate(f"{s['mean']:+.1f}{sig}", (s["hi"], y), xytext=(3, 0), textcoords="offset points",
                    va="center", fontsize=6.5, color="#374151")
    ax.axvline(0, color="#111827", lw=0.7)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    ax.grid(axis="x", lw=0.4, color="#e5e7eb")
    ax.set_axisbelow(True)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi + 0.12 * (hi - lo))  # room for the value labels


def cdf(ax, series, title):
    for lab, d, c, ls in series:
        xs = np.sort(np.array(list(d.values())))
        ax.plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=c, ls=ls, lw=1.5, label=lab)
    ax.set_xlabel("task completion time (s)")
    ax.set_ylabel("fraction of tasks finished")
    ax.set_title(title, loc="left")
    ax.set_ylim(0, 1.01)
    ax.set_xlim(0, None)
    ax.grid(lw=0.4, color="#e5e7eb")
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=6.5, handlelength=2.2)


def grouped_ci(ax, groups, series, title, ylabel="seconds saved per task vs vLLM FCFS"):
    """Vertical grouped dot-and-whisker (95% CI): groups on x, one offset series per rule.
    series: (label, colour, marker, [stats per group])."""
    n = len(series)
    w = 0.7 / n
    for j, (lab, c, m, stats) in enumerate(series):
        for i, s in enumerate(stats):
            x = i - 0.35 + w * (j + 0.5)
            ax.plot([x, x], [s["lo"], s["hi"]], color=c, lw=1.5)
            ax.plot(x, s["mean"], m, color=c, ms=6.5, mec="white", mew=0.7, zorder=3,
                    label=lab if i == 0 else None)
    ax.axhline(0, color="#111827", lw=0.7)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.grid(axis="y", lw=0.4, color="#e5e7eb")
    ax.set_axisbelow(True)
    ax.legend(fontsize=6.5, loc="best", handlelength=1, markerscale=0.9)


def stats_of(cfgs, rows):
    return {c[1]: r[1] for c, r in zip(cfgs, rows)}


# ---------------------------------------------------------------- figures
def fig_sweep_a():
    lat, info = load(RES / "sweep_a")
    base = lat["C0a"]
    r6 = {k for k, (sh, mc, _) in info.items() if sh != "fanout" and mc - 1 == 6}
    cfgs = [("Z' (C0b, ours)", "C0b", BLUE), ("Z' w/o kick term (C9)", "C9", LIGHTBLUE),
            ("GPU work only (C8)", "C8", LIGHTBLUE), ("aging γ=8 (A8)", "A8", BLUE), ("aging γ=4 (A4)", "A4", BLUE),
            ("aging γ=2 (A2)", "A2", BLUE), ("aging γ=1 (A1)", "A1", BLUE), ("task FCFS (C1s)", "C1s", GRAY),
            ("Continuum-like (C1)", "C1", GRAY), ("Autellix-like (C2s)", "C2s", GRAY),
            ("LAMPS-like (C2ps)", "C2ps", GRAY)]
    all_ = [(lab, paired(base, lat[c]), col) for lab, c, col in cfgs]
    six = [(lab, paired(base, lat[c], r6), col) for lab, c, col in cfgs]
    DATA["sweep_a"] = {"all_tasks": stats_of(cfgs, all_), "react6_tasks": stats_of(cfgs, six),
                       "n_react6_tasks": len(r6)}
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.7), sharey=True)
    ci_rows(a, all_, f"(a) all {all_[0][1]['n']} tasks, {all_[0][1]['seeds']} seeds")
    ci_rows(b, six, f"(b) six-turn ReAct tasks only ({len(r6)} tasks)")
    fig.tight_layout()
    fig.savefig(OUT / "sweep_a.pdf")
    plt.close(fig)


def fig_pred():
    lat, info = load(RES / "p3r")
    base = lat["C0a"]

    def cls(k):
        sh, _, n = info[k]
        if sh == "fanout":
            return "fan-out\n1–3" if n <= 3 else "fan-out\n4–8"
        return "ReAct\n1" if n <= 1 else "ReAct\n2" if n == 2 else "ReAct\n3–8"
    groups = ["fan-out\n1–3", "fan-out\n4–8", "ReAct\n1", "ReAct\n2", "ReAct\n3–8"]
    keys = {g: {k for k in info if cls(k) == g} for g in groups}
    cfgs = [("oracle length (Po)", "Po", PURPLE), ("predictor (Pz, ours)", "Pz", BLUE),
            ("Gittins (Pg, ours)", "Pg", BLUE), ("Autellix-like (C2s)", "C2s", GRAY),
            ("cap Z' + aging (A8)", "A8", LIGHTBLUE), ("cap Z' (C0b)", "C0b", LIGHTBLUE),
            ("Continuum-like (C1)", "C1", GRAY)]
    all_ = [(lab, paired(base, lat[c]), col) for lab, c, col in cfgs]
    sel = [("Autellix-like (C2s)", GREEN, "s", "C2s"), ("predictor (Pz)", BLUE, "D", "Pz"),
           ("oracle (Po)", PURPLE, "^", "Po")]
    per = [(lab, c, m, [paired(base, lat[cfg], keys[g]) for g in groups]) for lab, c, m, cfg in sel]
    DATA["pred_replay"] = {"all_tasks": stats_of(cfgs, all_),
                           "by_class": {s[3]: dict(zip([g.replace("\n", " ") for g in groups], p[3]))
                                        for s, p in zip(sel, per)},
                           "class_sizes": {g.replace("\n", " "): len(keys[g]) for g in groups}}
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.6), gridspec_kw=dict(width_ratios=[1, 1.15]))
    ci_rows(a, all_, f"(a) all {all_[0][1]['n']} tasks, {all_[0][1]['seeds']} seeds")
    grouped_ci(b, [f"{g}\n(n={len(keys[g])})" for g in groups], per, "(b) by realized length", ylabel="seconds saved vs vLLM FCFS")
    b.set_ylim(top=b.get_ylim()[1] + 14)  # headroom for the legend, so it covers no data
    b.legend(fontsize=6.5, loc="upper center", ncol=3, handlelength=1)
    b.set_title("(b) by realized length (searches)", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "pred.pdf")
    plt.close(fig)


def fig_longout():
    lat, info = load(RES / "longout")
    base = lat["C0a"]
    rep = {k for k, (sh, _, _) in info.items() if sh == "report"}
    oth = set(info) - rep
    cfgs = [("Thm D adm. + CPU offload (C3x)", "C3x", BLUE), ("Thm D admission (C3)", "C3", BLUE),
            ("Z' + CPU offload (C0bx)", "C0bx", BLUE), ("Z', stock admission (C0b)", "C0b", BLUE),
            ("Z' w/o kick term (C9)", "C9", LIGHTBLUE), ("Z' + aging γ=8 (A8)", "A8", LIGHTBLUE),
            ("GPU work only (C8)", "C8", LIGHTBLUE), ("Autellix-like (C2s)", "C2s", GRAY)]
    all_ = [(lab, paired(base, lat[c]), col) for lab, c, col in cfgs]
    groups = [f"report tasks\n(n={len(rep)})", f"all other tasks\n(n={len(oth)})"]
    sel = [("GPU work only (C8)", ORANGE, "s", "C8"), ("Z' (C0b)", LIGHTBLUE, "o", "C0b"),
           ("Thm D adm. (C3)", GREEN, "v", "C3"), ("C3 + offload (C3x)", BLUE, "D", "C3x")]
    per = [(lab, c, m, [paired(base, lat[cfg], rep), paired(base, lat[cfg], oth)]) for lab, c, m, cfg in sel]
    DATA["longout"] = {"all_tasks": stats_of(cfgs, all_),
                       "levels": {c: level(lat[c]) for c in ["C0a"] + [x[1] for x in cfgs]},
                       "report_vs_other": {s[3]: {"report": p[3][0], "other": p[3][1]} for s, p in zip(sel, per)},
                       "n_report": len(rep), "n_other": len(oth)}
    fig = plt.figure(figsize=(6.9, 4.7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05])
    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1])
    c = fig.add_subplot(gs[1, :])
    ci_rows(a, all_, f"(a) all {all_[0][1]['n']} tasks, {all_[0][1]['seeds']} seeds")
    grouped_ci(b, groups, per, "(b) who pays: report tasks vs the rest")
    cdf(c, [("vLLM FCFS (C0a)", lat["C0a"], GRAY, "-"), ("GPU work only (C8)", lat["C8"], ORANGE, "--"),
            ("Z', stock admission (C0b)", lat["C0b"], LIGHTBLUE, "-"),
            ("Thm D admission (C3)", lat["C3"], GREEN, "-."),
            ("Thm D adm. + CPU offload (C3x)", lat["C3x"], BLUE, "-")],
        "(c) full distribution of completion times (all tasks)")
    fig.tight_layout()
    fig.savefig(OUT / "longout.pdf")
    plt.close(fig)


def fig_aging_pred():
    lat, _ = load(RES / "p3a")  # this run has no FCFS arm: compare with Pz rerun on the same host
    _, info = load(RES / "p3r")  # length classes from the reference FCFS run (the same replayed tasks)
    base = lat["Pz"]
    long_ = {k for k, (sh, _, n) in info.items() if sh != "fanout" and n >= 3}
    cfgs = [("κ=16 (Pa16)", "Pa16"), ("κ=8 (Pa8)", "Pa8"), ("κ=4 (Pa4)", "Pa4")]
    series = []
    for lab, c in cfgs:
        p_pz, p_c = np.percentile(list(base.values()), 90), np.percentile(list(lat[c].values()), 90)
        p90 = dict(mean=float(p_pz - p_c), lo=float(p_pz - p_c), hi=float(p_pz - p_c))  # point value, no CI
        series.append((lab, c, paired(base, lat[c]), paired(base, lat[c], long_), p90))
    DATA["aging_pred"] = {c: {"all": a, "react3plus": l, "p90_saved": p["mean"]} for _, c, a, l, p in series}
    DATA["aging_pred"]["n_react3plus"] = len(long_)
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    cols, marks = [BLUE, LIGHTBLUE, PURPLE], ["D", "o", "^"]
    grouped_ci(ax, ["mean\nall tasks", f"mean, ReAct 3–8\n(n={len(long_)})", "p90\n(point value)"],
               [(lab, cols[i], marks[i], [a, l, p]) for i, (lab, c, a, l, p) in enumerate(series)],
               "", ylabel="seconds saved vs predictor (Pz)")
    ax.legend(fontsize=6.5, loc="upper left", handlelength=1)
    fig.tight_layout()
    fig.savefig(OUT / "aging_pred.pdf")
    plt.close(fig)


def fig_rates():
    rates = ["1.0", "1.5", "2.0"]
    dirs = {"1.0": RES / "p3r_rate1.0", "1.5": RES / "p3r_rate1.5", "2.0": RES / "p3r"}
    lats = {r: load(d)[0] for r, d in dirs.items()}
    rules = [("vLLM FCFS (C0a)", "C0a", GRAY, "o", "-"), ("Autellix-like (C2s)", "C2s", GREEN, "s", "--"),
             ("predictor (Pz, ours)", "Pz", BLUE, "D", "-"), ("oracle length (Po)", "Po", PURPLE, "^", ":")]
    lev = {c: [level(lats[r][c]) for r in rates] for _, c, _, _, _ in rules}
    DATA["rates"] = {c: dict(zip(rates, v)) for c, v in lev.items()}
    DATA["rates"]["pz_saved_vs_c2s"] = {r: paired(lats[r]["C2s"], lats[r]["Pz"]) for r in rates}
    xt = [f"{r}\n({lev['C0a'][i]['seeds']} seeds, host {'A' if r == '2.0' else 'B'})" for i, r in enumerate(rates)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.4))
    x = np.arange(3)
    for j, (lab, c, col, m, ls) in enumerate(rules):
        off = (j - 1.5) * 0.06
        v = lev[c]
        a.errorbar(x + off, [s["mean"] for s in v], yerr=[[s["mean"] - s["lo"] for s in v],
                                                          [s["hi"] - s["mean"] for s in v]],
                   color=col, marker=m, ms=4.5, lw=1.4, ls=ls, capsize=0, label=lab)
        b.plot(x + off, [s["p90"] for s in v], color=col, marker=m, ms=4.5, lw=1.4, ls=ls, label=lab)
    for ax, t, yl in ((a, "(a) mean with 95% CI", "mean completion time (s)"),
                      (b, "(b) 90th percentile", "p90 completion time (s)")):
        ax.set_xticks(x, xt)
        ax.set_xlabel("arrival rate (tasks/s)")
        ax.set_ylabel(yl)
        ax.set_title(t, loc="left")
        ax.set_ylim(0, None)
        ax.grid(axis="y", lw=0.4, color="#e5e7eb")
        ax.set_axisbelow(True)
    a.legend(fontsize=6.5, loc="upper left", handlelength=2)
    fig.tight_layout()
    fig.savefig(OUT / "rates.pdf")
    plt.close(fig)


def fig_memory():
    """Z' vs FCFS as KV memory grows. 12.8k: Sweep M (5 seeds); 16k: Sweep A (7 seeds); 24k, 30k, full: the
    midterm sweep (3 seeds, an earlier host). Paired seconds saved with 95% CIs, and both rules' p90."""
    cells = [("12.8k", RES / "sweep_m", "kv800", "5 seeds"), ("16k", RES / "sweep_a", "kv1000", "7 seeds"),
             ("24k", RES / "sweep", "kv1500", "3 seeds*"), ("30k", RES / "sweep", "kv1875", "3 seeds*"),
             ("full\n(167k)", RES / "sweep", "kvfull", "3 seeds*")]
    rows = []
    for lab, root, kv, note in cells:
        lat, _ = load(root, kv)
        rows.append((lab, note, paired(lat["C0a"], lat["C0b"]), level(lat["C0a"]), level(lat["C0b"])))
    DATA["memory"] = {r[0].replace("\n", " "): {"saved": r[2], "fcfs": r[3], "zprime": r[4], "note": r[1]}
                      for r in rows}
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.3))
    x = np.arange(len(rows))
    for i, r in enumerate(rows):
        s_ = r[2]
        a.plot([i, i], [s_["lo"], s_["hi"]], color=BLUE, lw=1.6)
        a.plot(i, s_["mean"], "o", color=BLUE, ms=6, mec="white", mew=0.8, zorder=3)
        a.annotate(f"{s_['mean'] + 0.0:+.1f}".replace("-0.0", "0.0"), (i, s_["hi"]), xytext=(0, 3), textcoords="offset points", ha="center",
                   fontsize=6.5, color="#374151")
    a.axhline(0, color="#111827", lw=0.7)
    a.set_ylim(top=max(r[2]["hi"] for r in rows) + 2.5)
    b.plot(x, [r[3]["p90"] for r in rows], color=GRAY, marker="o", ms=5, lw=1.4, label="vLLM FCFS (C0a)")
    b.plot(x, [r[4]["p90"] for r in rows], color=BLUE, marker="D", ms=5, lw=1.4, label="Z' (C0b)")
    ticks = [f"{r[0]}\n{r[1]}" for r in rows]
    for ax, t, yl in ((a, "(a) mean seconds saved per task by Z', 95% CI", "seconds saved vs vLLM FCFS"),
                      (b, "(b) 90th percentile", "p90 completion time (s)")):
        ax.set_xticks(x, ticks)
        ax.set_xlabel("KV cache size (tokens)")
        ax.set_ylabel(yl)
        ax.set_title(t, loc="left")
        ax.grid(axis="y", lw=0.4, color="#e5e7eb")
        ax.set_axisbelow(True)
    b.set_ylim(0, None)
    b.legend(fontsize=6.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "memory_sizes.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in (fig_sweep_a, fig_memory, fig_pred, fig_longout, fig_aging_pred, fig_rates):
        f()
        print("done", f.__name__)
    (OUT / "progress_fig_data.json").write_text(json.dumps(DATA, indent=1, sort_keys=True))
    print("wrote figures and", OUT / "progress_fig_data.json")
