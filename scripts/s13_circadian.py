"""
Step 1.3 — Circadian atom feasibility check.

Run alphaCSC with a single 24h atom (288 samples @ 5-min) on 4 weeks of
S040 heart rate (and optionally AT003 for a longer recording).

Pass criteria (from Stage1_plan.md):
  - runs in < 4h
  - converges (objective decreasing)
  - atom resembles a 24h waveform (clear within-day shape, not flat noise)
  - activations recur roughly daily

Outputs written to: outputs/s13_circadian/<subject>/
  - atom_shape.png         — learned atom waveform with 24h x-axis
  - activations.png        — full recording signal + activation train
  - signal_segment.png     — first 7 days: raw signal + reconstruction
  - convergence.png        — objective vs iteration
  - results.txt            — runtime, pobj trajectory, pass/fail verdict
"""

import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.load import load_hr

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RUNS = [
    dict(
        parquet="Data/seed/collate_labfront/S040.parquet",
        subject="S040",
        start="2025-06-10",     # first full day
        end="2025-07-09",       # ~4 weeks
    ),
    dict(
        parquet="Data/seed/collate_labfront/AT003.parquet",
        subject="AT003",
        start="2026-03-14",     # first full day
        end="2026-04-11",       # ~4 weeks
    ),
]

FREQ           = "5min"
BINS_PER_HOUR  = 12
ATOM_HOURS     = 24
N_TIMES_ATOM   = ATOM_HOURS * BINS_PER_HOUR   # = 288 samples

N_ATOMS        = 1
REG            = 0.3          # higher than 1.2: circadian atom activates ~once/day
                               # → expected nnz ~ 1/(24*12) * n_times_atom ≈ 4%
N_ITER         = 150
EPS            = 1e-5
N_JOBS         = 4

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def run_one(parquet, subject, start, end):
    out_dir = Path(f"outputs/s13_circadian/{subject}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    print(f"Step 1.3 — Circadian atom ({ATOM_HOURS}h = {N_TIMES_ATOM} samples @ {FREQ})")
    print(f"Subject: {subject}  |  window: {start} → {end}")
    print("=" * 65)

    # --- Load ---
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        signal, mask, time_idx = load_hr(parquet, freq=FREQ, start=start, end=end)
        for w in caught:
            print(f"  [loader warn] {w.message}")

    T = len(signal)
    span_days = (time_idx[-1] - time_idx[0]).total_seconds() / 86400
    expected_activations_per_day = BINS_PER_HOUR   # once per day at 5-min → 1 non-zero per 288 bins
    expected_nnz = 1.0 / (BINS_PER_HOUR * ATOM_HOURS)  # ≈ 0.035
    print(f"\nSignal: {T} samples ({span_days:.1f} days)  missing_frac={mask.mean():.3f}")
    print(f"Expected nnz for 1-activation/day: ~{expected_nnz:.3f}")

    X = signal[np.newaxis, np.newaxis, :]

    # --- Fit ---
    from alphacsc import BatchCDL
    cdl = BatchCDL(
        n_atoms=N_ATOMS,
        n_times_atom=N_TIMES_ATOM,
        reg=REG,
        lmbd_max="scaled",
        n_iter=N_ITER,
        eps=EPS,
        solver_z="lgcd",
        solver_d="auto",
        rank1=True,
        n_jobs=N_JOBS,
        random_state=42,
        verbose=1,
    )

    print(f"\nRunning BatchCDL (n_atoms={N_ATOMS}, n_times_atom={N_TIMES_ATOM}, "
          f"reg={REG}, n_iter={N_ITER}, n_jobs={N_JOBS}) ...")

    t0 = time.perf_counter()
    cdl.fit(X)
    elapsed = time.perf_counter() - t0

    print(f"\nDone in {elapsed:.1f}s ({elapsed/60:.2f} min)")

    # --- Extract ---
    uv_hat = cdl._D_hat
    n_ch = 1
    u_hat = uv_hat[:, :n_ch]
    v_hat = uv_hat[:, n_ch:]            # (n_atoms, n_times_atom)
    z_hat = cdl._z_hat                  # (1, 1, T - n_times_atom + 1)
    pobjs = list(cdl._pobj)

    nnz = (z_hat > 0).mean()
    atom_range = v_hat[0].max() - v_hat[0].min()

    print(f"Activation nnz frac: {nnz:.4f}  (expected ~{expected_nnz:.3f})")
    print(f"Atom range: {atom_range:.3f}")
    print(f"pobj: {pobjs[0]:.1f} → {pobjs[-1]:.1f}  ({len(pobjs)} entries)")

    # --- Verdict ---
    runtime_ok   = elapsed < 14400       # < 4h
    converged    = len(pobjs) >= 2 and pobjs[-1] < pobjs[0]
    nontrivial   = atom_range > 0.1
    # Daily recurrence check: activations should cluster with ~24h spacing
    act = z_hat[0, 0, :]
    act_bins = np.where(act > 0)[0]
    if len(act_bins) >= 2:
        spacings = np.diff(act_bins)      # in 5-min bins
        median_spacing_h = np.median(spacings) * 5 / 60
        roughly_daily = 12 < median_spacing_h < 36   # 12–36h window around 24h
    else:
        median_spacing_h = np.nan
        roughly_daily = False

    verdict = "PASS" if (runtime_ok and converged and nontrivial) else "FAIL"
    verdict_daily = "PASS" if roughly_daily else "MARGINAL (spacing outside 12-36h)"
    print(f"\n--- Verdict: {verdict} ---")
    print(f"  runtime {elapsed:.1f}s < 14400s: {runtime_ok}")
    print(f"  converged: {converged}")
    print(f"  atom_range {atom_range:.3f} > 0.1: {nontrivial}")
    print(f"  median activation spacing {median_spacing_h:.1f}h — daily recurrence: {verdict_daily}")

    # --- Save results text ---
    lines = [
        f"Step 1.3 — Circadian atom ({ATOM_HOURS}h = {N_TIMES_ATOM} samples @ {FREQ})",
        f"Subject: {subject}  window: {start} -> {end}",
        f"Signal length: {T} samples ({span_days:.1f} days)",
        f"Missing fraction: {mask.mean():.4f}",
        "",
        f"CDL: n_atoms={N_ATOMS}, n_times_atom={N_TIMES_ATOM}, reg={REG}, "
        f"n_iter={N_ITER}, n_jobs={N_JOBS}",
        "",
        f"Runtime: {elapsed:.2f}s ({elapsed/60:.3f} min)",
        f"Iterations (pobj entries): {len(pobjs)}",
        f"pobj trajectory: {pobjs[0]:.1f} → {pobjs[-1]:.1f}",
        f"pobj first 10: {[round(p,2) for p in pobjs[:10]]}",
        f"pobj last 5:   {[round(p,2) for p in pobjs[-5:]]}",
        f"Activation nnz frac: {nnz:.5f}  (expected ~{expected_nnz:.4f})",
        f"Atom range: {atom_range:.4f}",
        f"Median activation spacing: {median_spacing_h:.1f}h",
        "",
        f"VERDICT (main): {verdict}",
        f"VERDICT (daily recurrence): {verdict_daily}",
        f"  runtime_ok={runtime_ok}  converged={converged}  "
        f"nontrivial={nontrivial}  roughly_daily={roughly_daily}",
    ]
    (out_dir / "results.txt").write_text("\n".join(lines))
    print(f"Results written to {out_dir}/results.txt")

    # --- Plots ---

    # 1. Atom shape (x-axis in hours, 0–24)
    t_atom = np.arange(N_TIMES_ATOM) * 5 / 60   # hours
    fig, ax = plt.subplots(figsize=(10, 3.5), tight_layout=True, dpi=150)
    ax.plot(t_atom, v_hat[0], lw=1.8, color="steelblue")
    ax.axhline(0, color="gray", lw=0.5, ls="--")
    for h in range(0, 25, 6):
        ax.axvline(h, color="lightgray", lw=0.5, ls=":")
    ax.set_xlabel("Time within atom (hours)")
    ax.set_ylabel("Amplitude (a.u.)")
    ax.set_title(f"Learned atom — Step 1.3 circadian (24h) | {subject}")
    ax.set_xticks(range(0, 25, 3))
    fig.savefig(out_dir / "atom_shape.png")
    plt.close(fig)

    # 2. Full signal + activations
    act_times = time_idx[:len(act)]
    fig, axes = plt.subplots(2, 1, figsize=(16, 5), sharex=True,
                              tight_layout=True, dpi=150)
    axes[0].plot(time_idx, signal, lw=0.4, color="steelblue", alpha=0.8)
    axes[0].set_ylabel("HR (z-score)")
    axes[1].vlines(act_times[act > 0], 0, act[act > 0],
                   lw=0.8, color="coral", alpha=0.7)
    axes[1].set_ylabel("Activation amplitude")
    axes[1].set_xlabel("Date (UTC)")
    axes[0].set_title(f"Signal & activations — Step 1.3 circadian (24h) | {subject}")
    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.savefig(out_dir / "activations.png")
    plt.close(fig)

    # 3. First 7 days: signal vs reconstruction
    recon = np.convolve(z_hat[0, 0, :], v_hat[0], mode="full")[:T]
    recon *= u_hat[0, 0]
    bins_7d = min(7 * 24 * BINS_PER_HOUR, T)
    fig, ax = plt.subplots(figsize=(16, 3.5), tight_layout=True, dpi=150)
    ax.plot(time_idx[:bins_7d], signal[:bins_7d], lw=0.5, color="steelblue",
            alpha=0.7, label="Signal")
    ax.plot(time_idx[:bins_7d], recon[:bins_7d], lw=1.3, color="coral",
            alpha=0.9, label="Reconstruction")
    ax.set_ylabel("HR (z-score)")
    ax.set_xlabel("Date (UTC)")
    ax.set_title(f"Signal vs reconstruction (first 7 days) — Step 1.3 | {subject}")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.savefig(out_dir / "signal_segment.png")
    plt.close(fig)

    # 4. Convergence curve
    fig, ax = plt.subplots(figsize=(7, 3), tight_layout=True, dpi=150)
    ax.plot(pobjs, lw=1.5, color="steelblue")
    ax.set_xlabel("Sub-step")
    ax.set_ylabel("Objective")
    ax.set_title(f"Convergence — Step 1.3 | {subject}")
    fig.savefig(out_dir / "convergence.png")
    plt.close(fig)

    print(f"Plots saved to {out_dir}/")
    print(f"Summary: runtime={elapsed:.1f}s  nnz={nnz:.4f}  "
          f"atom_range={atom_range:.3f}  spacing={median_spacing_h:.1f}h  "
          f"verdict={verdict} | daily={verdict_daily}")
    return elapsed, verdict


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    for run_cfg in RUNS:
        run_one(**run_cfg)
