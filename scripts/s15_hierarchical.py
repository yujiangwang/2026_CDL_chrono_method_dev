"""
Step 1.5 — Hierarchical CDL pipeline (reverse-EMD style).

Scale ladder (all at 5-min resolution):
  L0  30 min atoms  →  smoothed density  →
  L1   2 h  atoms   →  smoothed density  →
  L2   8 h  atoms   →  smoothed density  →
  L3  24 h  atoms

At each level: subtract slow trend (moving avg) before CDL; save trend separately.
Output density for next level: Gaussian-smoothed sum of activation amplitudes.

Primary subject: AT003 (56 days, best continuous coverage).
Also run S040 (30 days) for comparison.

Outputs: outputs/s15_hierarchical/<subject>/
  level_L0.png ... level_L3.png   — per-level detail plots
  all_trends.png                  — stacked trends from all levels
  all_atoms.png                   — all atoms in one panel
  results.txt                     — runtimes, nnz, config
"""

import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.load import load_hr
from src.hierarchical import run_level, activation_density

# ---------------------------------------------------------------------------
# Scale ladder
# ---------------------------------------------------------------------------
BINS_PER_HOUR = 12   # 5-min resolution

LEVELS = [
    dict(
        name="L0_30min",
        n_times_atom = 6,                   # 30 min
        n_atoms      = 3,
        reg          = 0.10,
        detrend_window = 2  * BINS_PER_HOUR,  # 2h trend window
        density_sigma  = 3,                   # 15-min Gaussian smoothing
        label        = "L0 · 30 min atoms",
        color        = "steelblue",
    ),
    dict(
        name="L1_2h",
        n_times_atom = 24,                  # 2 h
        n_atoms      = 2,
        reg          = 0.20,
        detrend_window = 8  * BINS_PER_HOUR,  # 8h trend window
        density_sigma  = 12,                  # 1h smoothing
        label        = "L1 · 2 h atoms",
        color        = "darkorange",
    ),
    dict(
        name="L2_8h",
        n_times_atom = 96,                  # 8 h
        n_atoms      = 2,
        reg          = 0.30,
        detrend_window = 48 * BINS_PER_HOUR,  # 2-day trend window
        density_sigma  = 48,                  # 4h smoothing
        label        = "L2 · 8 h atoms",
        color        = "mediumseagreen",
    ),
    dict(
        name="L3_24h",
        n_times_atom = 288,                 # 24 h
        n_atoms      = 2,
        reg          = 0.50,
        detrend_window = 48 * BINS_PER_HOUR,  # 2-day trend window
        density_sigma  = 144,                 # 12h smoothing
        label        = "L3 · 24 h atoms",
        color        = "mediumpurple",
    ),
]

SUBJECTS = [
    dict(parquet="Data/seed/collate_labfront/AT003.parquet", subject="AT003"),
    dict(parquet="Data/seed/collate_labfront/S040.parquet",  subject="S040"),
]

N_ITER = 150
N_JOBS = 4

# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def fmt_xax(ax, time_idx, freq="weekly"):
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    if freq == "weekly":
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
    ax.tick_params(axis="x", labelsize=7)


def plot_level(result, time_idx, out_path, freq_str="5min"):
    """One figure per level: trend+signal | atoms | activations | output density."""
    T        = len(result.signal_raw)
    T_z      = result.z.shape[1]           # length of activation series
    t_signal = time_idx                    # full signal time axis
    t_z      = time_idx[:T_z]             # activation time axis (slightly shorter)
    t_atom   = np.arange(result.n_times_atom) * 5 / 60   # hours

    n_atoms = result.n_atoms
    # figure layout: 4 rows
    # row 0: input signal + trend (wide)
    # row 1: atoms side-by-side
    # row 2: activation trains (wide)
    # row 3: output density (wide)
    fig = plt.figure(figsize=(16, 11), dpi=130)
    fig.suptitle(f"{result.name}  |  n_atoms={n_atoms}  reg={result.reg}  "
                 f"detrend={result.detrend_window} bins  ({result.elapsed:.1f}s)",
                 fontsize=10)

    gs = fig.add_gridspec(4, n_atoms, hspace=0.45, wspace=0.3,
                          left=0.07, right=0.97, top=0.93, bottom=0.06)

    # --- Row 0: input signal + trend ---
    ax0 = fig.add_subplot(gs[0, :])
    ax0.plot(t_signal, result.signal_raw, lw=0.4, color="steelblue",
             alpha=0.6, label="Input signal")
    ax0.plot(t_signal, result.trend, lw=1.5, color="tomato",
             alpha=0.9, label=f"Slow trend (window={result.detrend_window} bins = "
                              f"{result.detrend_window*5/60:.0f}h)")
    ax0.set_ylabel("Amplitude", fontsize=8)
    ax0.legend(fontsize=7, loc="upper right")
    fmt_xax(ax0, t_signal)

    # --- Row 1: atoms ---
    for k in range(n_atoms):
        ax = fig.add_subplot(gs[1, k])
        ax.plot(t_atom, result.v[k], lw=1.5, color="steelblue")
        ax.axhline(0, color="gray", lw=0.5, ls="--")
        nnz = (result.z[k] > 0).mean()
        ax.set_title(f"atom {k}  nnz={nnz:.3f}", fontsize=8)
        ax.set_xlabel(f"hours (0–{t_atom[-1]:.0f}h)", fontsize=7)
        # vertical hour markers every 25% of atom
        for frac in [0.25, 0.5, 0.75]:
            ax.axvline(t_atom[-1] * frac, color="lightgray", lw=0.5, ls=":")

    # --- Row 2: activation trains ---
    ax2 = fig.add_subplot(gs[2, :])
    colors = ["coral", "steelblue", "mediumseagreen"]
    for k in range(n_atoms):
        act = result.z[k]
        nz  = act > 0
        ax2.vlines(t_z[nz], 0, act[nz], lw=0.5,
                   color=colors[k % len(colors)], alpha=0.7, label=f"atom {k}")
    ax2.set_ylabel("Activation amplitude", fontsize=8)
    ax2.legend(fontsize=7, loc="upper right")
    fmt_xax(ax2, t_z)

    # --- Row 3: output density to next level ---
    ax3 = fig.add_subplot(gs[3, :])
    dens_t = time_idx[:len(result.density_out)]
    ax3.fill_between(dens_t, result.density_out, alpha=0.5, color="mediumpurple")
    ax3.plot(dens_t, result.density_out, lw=0.6, color="mediumpurple")
    ax3.set_ylabel("Density out\n(→ next level)", fontsize=8)
    ax3.set_xlabel("Date (UTC)", fontsize=8)
    fmt_xax(ax3, dens_t)

    fig.savefig(out_path)
    plt.close(fig)


def add_day_separators(ax, time_idx):
    """Draw a faint vertical line at every midnight (local day boundary in UTC)."""
    import pandas as pd
    # find all midnight boundaries within the time range
    start = time_idx[0].normalize()   # floor to midnight
    end   = time_idx[-1]
    day   = start
    while day <= end:
        ax.axvline(day, color="gray", lw=0.4, ls="--", alpha=0.5, zorder=0)
        day += pd.Timedelta("1D")


def plot_all_trends(results, time_idx, out_path):
    """Stacked plot of the trend extracted at each level, with daily separators."""
    fig, axes = plt.subplots(len(results), 1, figsize=(16, 3 * len(results)),
                             sharex=True, dpi=150)
    fig.subplots_adjust(hspace=0.15, left=0.08, right=0.97, top=0.93, bottom=0.06)
    for ax, res in zip(axes, results):
        cfg = next(l for l in LEVELS if l["name"] == res.name)
        add_day_separators(ax, time_idx)
        ax.plot(time_idx, res.trend, lw=1.0, color=cfg["color"], zorder=2)
        ax.fill_between(time_idx, res.trend, alpha=0.25, color=cfg["color"], zorder=1)
        ax.set_ylabel(cfg["label"] + "\ntrend", fontsize=8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        ax.tick_params(axis="x", labelsize=6.5, rotation=45)
    axes[-1].set_xlabel("Date (UTC)", fontsize=9)
    fig.suptitle("Slow baselines extracted at each level  (dashed = midnight UTC)", fontsize=10)
    fig.savefig(out_path)
    plt.close(fig)


def plot_all_atoms(results, out_path):
    """All atoms from all levels in one panel grid."""
    total_atoms = sum(r.n_atoms for r in results)
    n_levels    = len(results)
    max_atoms   = max(r.n_atoms for r in results)

    fig, axes = plt.subplots(n_levels, max_atoms,
                             figsize=(4.5 * max_atoms, 3 * n_levels),
                             tight_layout=True, dpi=130)
    # ensure 2-D indexing
    if n_levels == 1:
        axes = axes[np.newaxis, :]
    if max_atoms == 1:
        axes = axes[:, np.newaxis]

    for row, res in enumerate(results):
        cfg   = next(l for l in LEVELS if l["name"] == res.name)
        t_ax  = np.arange(res.n_times_atom) * 5 / 60
        for k in range(max_atoms):
            ax = axes[row, k]
            if k < res.n_atoms:
                ax.plot(t_ax, res.v[k], lw=1.5, color=cfg["color"])
                ax.axhline(0, color="gray", lw=0.5, ls="--")
                nnz = (res.z[k] > 0).mean()
                ax.set_title(f"{cfg['label']}  atom {k}\nnnz={nnz:.3f}", fontsize=8)
                ax.set_xlabel(f"hours (0–{t_ax[-1]:.0f}h)", fontsize=7)
                for frac in [0.25, 0.5, 0.75]:
                    ax.axvline(t_ax[-1] * frac, color="lightgray", lw=0.5, ls=":")
            else:
                ax.set_visible(False)

    fig.suptitle("All atoms — hierarchical CDL", fontsize=10)
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_subject(parquet, subject):
    out_dir = Path(f"outputs/s15_hierarchical/{subject}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*65}")
    print(f"Hierarchical CDL — {subject}")
    print(f"{'='*65}")

    # Load full recording (no start/end clip)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        signal, mask, time_idx = load_hr(parquet)
        for w in caught:
            if "still NaN" in str(w.message) or "dropped" in str(w.message):
                print(f"  [load] {w.message}")

    T = len(signal)
    span_days = (time_idx[-1] - time_idx[0]).total_seconds() / 86400
    print(f"Signal: {T} bins  ({span_days:.1f} days)  missing={mask.mean():.3f}")

    # Run levels, chaining density output as next level's input
    results = []
    current_signal = signal.copy()

    for cfg in LEVELS:
        print(f"\n--- {cfg['name']} ---")
        res = run_level(
            signal          = current_signal,
            name            = cfg["name"],
            n_times_atom    = cfg["n_times_atom"],
            n_atoms         = cfg["n_atoms"],
            reg             = cfg["reg"],
            detrend_window  = cfg["detrend_window"],
            density_sigma   = cfg["density_sigma"],
            n_iter          = N_ITER,
            n_jobs          = N_JOBS,
        )
        results.append(res)

        # Next level receives the density padded back to length T
        # (density_out is length T_z = T - n_times_atom + 1; pad tail with final value)
        dens = res.density_out
        padded = np.empty(T)
        padded[:len(dens)] = dens
        padded[len(dens):] = dens[-1]
        current_signal = padded

    # --- Save plots ---
    print("\nSaving plots ...")
    for res in results:
        plot_level(res, time_idx, out_dir / f"level_{res.name}.png")
        print(f"  level_{res.name}.png")

    plot_all_trends(results, time_idx, out_dir / "all_trends.png")
    print("  all_trends.png")

    plot_all_atoms(results, out_dir / "all_atoms.png")
    print("  all_atoms.png")

    # --- Save results text ---
    lines = [f"Hierarchical CDL — {subject}",
             f"Signal: {T} bins ({span_days:.1f} days)  missing={mask.mean():.4f}", ""]
    total_time = 0.0
    for res in results:
        cfg = next(l for l in LEVELS if l["name"] == res.name)
        nnz = [(res.z[k] > 0).mean() for k in range(res.n_atoms)]
        lines += [
            f"{res.name}:",
            f"  atom_length={res.n_times_atom} ({cfg['label']})  "
            f"n_atoms={res.n_atoms}  reg={res.reg}",
            f"  runtime={res.elapsed:.2f}s  nnz/atom={[round(n,4) for n in nnz]}",
            f"  pobj: {res.pobj[0]:.1f} → {res.pobj[-1]:.1f}  ({len(res.pobj)} entries)",
            "",
        ]
        total_time += res.elapsed
    lines.append(f"Total runtime: {total_time:.1f}s ({total_time/60:.2f} min)")
    (out_dir / "results.txt").write_text("\n".join(lines))
    print(f"  results.txt")
    print(f"\nTotal runtime: {total_time:.1f}s ({total_time/60:.2f} min)")
    return results


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    for subj in SUBJECTS:
        run_subject(**subj)
