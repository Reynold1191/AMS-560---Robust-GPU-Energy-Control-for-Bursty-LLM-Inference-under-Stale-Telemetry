"""D8 failure-boundary map: burst size x telemetry delay.

Pools the 4x-burst runs of the final matrix (results/attempt_13..15) with the
other burst sizes from scripts/run_d8_burst.ps1 (results/d8_burst_size) and reports,
for every (controller, burst multiplier, delay) cell, the share of burst-phase
requests that missed the SLO. The share is pooled: all burst requests of all
runs in the cell, the same way the headline 13.3 -> 49.4 % numbers are built.
Requests still unfinished at the end of a run are counted as burst misses,
which is conservative.

    python src/analyze_burst_size.py
    python src/analyze_burst_size.py --dirs results/d8_burst_size results/attempt_15
    python src/analyze_burst_size.py --plot-multipliers 2 3 4 --fig docs/img/d8_failure_map.png

Writes to --out (default results/d8_burst_size):
    d8_failure_map.csv        one row per cell
    fig_d8_failure_map.png    heatmaps: naive | ours | max clock (or --fig PATH;
                              --plot-multipliers picks the rows to draw)
and prints the boundary table: per burst size, the largest delay that keeps
burst misses within the 5 % budget.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

DEFAULT_DIRS = ["results/d8_burst_size", "results/attempt_13",
                "results/attempt_14", "results/attempt_15"]
CONTROLLERS = ["naive_slo", "robust", "static_high"]
LABELS = {"naive_slo": "Naive SLO-aware DVFS",
          "robust": "Age-aware controller (ours)",
          "static_high": "Max clock"}


def load_runs(dirs):
    """One row per finished sharp-burst run, with its burst-phase misses."""
    rows = []
    for d in dirs:
        path = os.path.join(ROOT, d) if not os.path.isabs(d) else d
        summ = os.path.join(path, "run_summary.csv")
        if not os.path.exists(summ):
            print(f"  (no run_summary.csv in {d}, skipped)")
            continue
        s = pd.read_csv(summ)
        s = s[(s["workload"] == "sharp_burst") & s["controller"].isin(CONTROLLERS)]
        s = s.drop_duplicates("run_id", keep="last")
        for r in s.itertuples(index=False):
            req = os.path.join(path, f"{r.run_id}_requests.csv")
            if not os.path.exists(req):
                continue
            q = pd.read_csv(req)
            b = q[q["phase"] == "burst"]
            unfinished = int(r.n_unfinished) if pd.notna(r.n_unfinished) else 0
            rows.append({
                "dir": d, "run_id": r.run_id, "controller": r.controller,
                "burst_multiplier": float(r.burst_multiplier), "delay_ms": int(r.delay_ms),
                "seed": int(r.seed), "base_rate": float(r.base_rate),
                "burst_n": len(b) + unfinished,
                "burst_miss": int(b["slo_miss"].sum()) + unfinished,
                "unfinished": unfinished,
                "j_per_token": float(r.j_per_token),
                "n_clock_changes": float(r.n_clock_changes),
            })
    return pd.DataFrame(rows)


def cell_table(runs, budget):
    g = runs.groupby(["controller", "burst_multiplier", "delay_ms"])
    t = g.agg(runs=("run_id", "count"), seeds=("seed", "nunique"),
              burst_requests=("burst_n", "sum"), burst_misses=("burst_miss", "sum"),
              unfinished=("unfinished", "sum"),
              j_per_token=("j_per_token", "mean"),
              clock_changes=("n_clock_changes", "mean")).reset_index()
    t["burst_miss_pct"] = 100.0 * t["burst_misses"] / t["burst_requests"]
    # spread across runs, so one bad seed is visible
    per_run = runs.assign(pct=100.0 * runs["burst_miss"] / runs["burst_n"])
    rng = per_run.groupby(["controller", "burst_multiplier", "delay_ms"])["pct"]
    t = t.merge(rng.min().rename("run_min_pct").reset_index(), how="left")
    t = t.merge(rng.max().rename("run_max_pct").reset_index(), how="left")
    t["within_budget"] = t["burst_miss_pct"] <= budget * 100
    return t.sort_values(["controller", "burst_multiplier", "delay_ms"])


def boundary(t, budget):
    """Per controller and burst size: the largest delay up to which every
    tested delay stays within budget, and the first delay that fails."""
    out = []
    for (c, m), g in t[t["controller"] != "static_high"].groupby(["controller", "burst_multiplier"]):
        safe, first_bad = "none", "none"
        for d, v in zip(g.sort_values("delay_ms")["delay_ms"], g.sort_values("delay_ms")["burst_miss_pct"]):
            if v > budget * 100:
                first_bad = f"{int(d)} ms"
                break
            safe = f"{int(d)} ms"
        out.append({"controller": c, "burst": f"{m:g}x",
                    "safe_up_to": safe, "first_failing": first_bad})
    return pd.DataFrame(out)


def plot(t, out_png, budget, only=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    if only:
        t = t[t["burst_multiplier"].isin([float(m) for m in only])]
    mults = sorted(t["burst_multiplier"].unique())[::-1]          # largest burst on top
    delays = sorted(t.loc[t["controller"] != "static_high", "delay_ms"].unique())
    has_static = (t["controller"] == "static_high").any()
    panels = ["naive_slo", "robust"] + (["static_high"] if has_static else [])
    widths = [len(delays), len(delays)] + ([1] if has_static else [])

    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 + 2.6 * len(delays), 1.0 + 0.9 * len(mults)),
                             gridspec_kw={"width_ratios": widths}, squeeze=False)
    axes = axes[0]
    vmax = max(50.0, float(np.nanmax(t["burst_miss_pct"])))
    cmap = plt.get_cmap("YlOrRd")
    for ax, c in zip(axes, panels):
        cols = [0] if c == "static_high" else delays
        grid = np.full((len(mults), len(cols)), np.nan)
        nrun = np.zeros_like(grid)
        for i, m in enumerate(mults):
            for j, d in enumerate(cols):
                r = t[(t["controller"] == c) & (t["burst_multiplier"] == m) & (t["delay_ms"] == d)]
                if len(r):
                    grid[i, j] = r["burst_miss_pct"].iloc[0]
                    nrun[i, j] = r["runs"].iloc[0]
        im = ax.imshow(grid, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        for i in range(len(mults)):
            for j in range(len(cols)):
                v = grid[i, j]
                if np.isnan(v):
                    ax.text(j, i, "not run", ha="center", va="center", fontsize=8, color="#888")
                    continue
                ax.text(j, i, f"{v:.1f} %\nn={int(nrun[i, j])}", ha="center", va="center", fontsize=9,
                        color="white" if v > 0.6 * vmax else "#132A3E",
                        fontweight="bold" if v <= budget * 100 else "normal")
                if v <= budget * 100:  # within the error budget: blue frame
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                           edgecolor="#1D6FA3", linewidth=2.5))
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(["any" if c == "static_high" else f"{d / 1000:g} s" for d in cols])
        ax.set_yticks(range(len(mults)))
        ax.set_yticklabels([f"{m:g}x" for m in mults] if ax is axes[0] else [])
        ax.set_xlabel("no control" if c == "static_high" else "telemetry delay")
        ax.set_title(LABELS[c], fontsize=10)
    axes[0].set_ylabel("burst size (x base rate)")
    fig.colorbar(im, ax=list(axes), shrink=0.85, label="late burst requests (%)")
    fig.suptitle(f"D8 failure boundary: late burst requests (SLO 5 s). "
                 f"Blue frame = within the {budget * 100:g} % budget", fontsize=11)
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dirs", nargs="+", default=DEFAULT_DIRS)
    p.add_argument("--out", default="results/d8_burst_size")
    p.add_argument("--budget", type=float, default=0.05)
    p.add_argument("--plot-multipliers", type=float, nargs="+", default=None,
                   help="burst sizes to draw in the figure (default: all); the CSV keeps all")
    p.add_argument("--fig", default=None, help="figure path (default: <out>/fig_d8_failure_map.png)")
    a = p.parse_args(argv)

    runs = load_runs(a.dirs)
    if runs.empty:
        print("No sharp-burst runs found.")
        return 1
    rates = sorted(float(x) for x in runs["base_rate"].unique())
    if len(rates) > 1:
        # attempt_13 auto-calibrated to 1.75 req/s, the later runs use 1.8: a 3 % gap
        # that is already inside the headline numbers. Anything wider is not comparable.
        level = "WARNING" if rates[-1] / rates[0] - 1 > 0.05 else "Note"
        print(f"{level}: base rates {rates} req/s across runs.")

    out = os.path.join(ROOT, a.out) if not os.path.isabs(a.out) else a.out
    os.makedirs(out, exist_ok=True)
    t = cell_table(runs, a.budget)
    t.to_csv(os.path.join(out, "d8_failure_map.csv"), index=False)

    pd.set_option("display.width", 140)
    print(f"\n{len(runs)} runs from {runs['dir'].nunique()} folder(s)\n")
    show = t.pivot_table(index=["controller", "burst_multiplier"], columns="delay_ms",
                         values="burst_miss_pct").round(1)
    print("Late burst requests (%), pooled:\n" + show.to_string() + "\n")
    print("Runs per cell:\n" + t.pivot_table(index=["controller", "burst_multiplier"],
                                             columns="delay_ms", values="runs").to_string() + "\n")
    b = boundary(t, a.budget)
    if len(b):
        print(f"Delay boundary for the {a.budget * 100:g} % budget "
              "(safe_up_to none = fails even with fresh data):")
        print(b.to_string(index=False) + "\n")

    # energy: ours vs naive per burst size, matched cells only
    e = t[t["controller"].isin(["naive_slo", "robust"])].pivot_table(
        index=["burst_multiplier", "delay_ms"], columns="controller", values="j_per_token").dropna()
    if len(e):
        e["ours_vs_naive_pct"] = 100 * (e["robust"] / e["naive_slo"] - 1)
        print("Energy per token, ours vs naive (%):")
        print(e.groupby("burst_multiplier")["ours_vs_naive_pct"].mean().round(1).to_string() + "\n")
    if runs["unfinished"].sum():
        print(f"Note: {int(runs['unfinished'].sum())} unfinished requests counted as burst misses.")

    png = a.fig or os.path.join(out, "fig_d8_failure_map.png")
    if not os.path.isabs(png):
        png = os.path.join(ROOT, png) if a.fig else png
    plot(t, png, a.budget, a.plot_multipliers)
    print(f"Wrote {os.path.join(out, 'd8_failure_map.csv')}\nWrote {png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
