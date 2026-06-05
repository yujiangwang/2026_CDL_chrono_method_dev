"""
Step 1.2 — Ultradian atom feasibility check.

Run alphaCSC with a single 2h atom (24 samples @ 5-min) on 1 week of
S040 heart rate. Records runtime and convergence, saves atom/activation plots.

Pass criteria (from Stage1_plan.md):
  - runs in < 1h
  - converges (objective decreasing, no blow-up)
  - atom shape is a plausible physiological waveform (not flat / random noise)

Outputs written to: outputs/s12_ultradian/
  - atom_shape.png     — learned atom waveform
  - activations.png    — activation time series over 1 week
  - signal_segment.png — first 3 days: raw signal + reconstruction
  - results.txt        — runtime, pobj trajectory, pass/fail verdict
"""

import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.load import load_hr

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PARQUET = "Data/seed/collate_labfront/S040.parquet"
SUBJECT = "S040"
FREQ    = "5min"               # temporal resolution
BINS_PER_HOUR = 12             # 60 / 5

ATOM_HOURS   = 2               # ultradian: 2h
N_TIMES_ATOM = ATOM_HOURS * BINS_PER_HOUR   # = 24 samples

N_ATOMS  = 1
REG      = 0.1                 # fraction of lambda_max (scaled mode)
N_ITER   = 100                 # generous; early-stop via eps if converges sooner
EPS      = 1e-5                # objective-decrease convergence threshold
N_JOBS   = 4                   # parallel z-step workers; 4 is safe on 8-core Mac

# 1-week window — start at first full day to avoid partial-day edge effects
START    = "2025-06-10"        # first full day after recording start (06-09 08:30 UTC)
END      = "2025-06-17"        # exclusive upper bound → 7 full days

OUT_DIR  = Path("outputs/s12_ultradian")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Load signal
# ---------------------------------------------------------------------------
print("=" * 60)
print(f"Step 1.2 — Ultradian atom  ({ATOM_HOURS}h = {N_TIMES_ATOM} samples @ {FREQ})")
print(f"Subject: {SUBJECT}  |  window: {START} → {END}")
print("=" * 60)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    signal, mask, time_idx = load_hr(PARQUET, freq=FREQ, start=START, end=END)
    for w in caught:
        print(f"  [loader warn] {w.message}")

T = len(signal)
span_days = (time_idx[-1] - time_idx[0]).total_seconds() / 86400
print(f"\nSignal: {T} samples  ({span_days:.2f} days)  "
      f"originally-missing frac: {mask.mean():.3f}")
print(f"Signal: mean={signal.mean():.4f}  std={signal.std():.4f}  "
      f"min={signal.min():.2f}  max={signal.max():.2f}")

# alphaCSC expects (n_trials, n_channels, n_times)
X = signal[np.newaxis, np.newaxis, :]   # shape (1, 1, T)
print(f"Input tensor shape: {X.shape}")

# ---------------------------------------------------------------------------
# Run alphaCSC
# ---------------------------------------------------------------------------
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

print(f"\nRunning BatchCDL  (n_atoms={N_ATOMS}, n_times_atom={N_TIMES_ATOM}, "
      f"reg={REG}, n_iter={N_ITER}, n_jobs={N_JOBS}) ...")

t0 = time.perf_counter()
cdl.fit(X)
elapsed = time.perf_counter() - t0

print(f"\nDone in {elapsed:.1f}s ({elapsed/60:.2f} min)")

# ---------------------------------------------------------------------------
# Extract results
# ---------------------------------------------------------------------------
# Atom: u (spatial, shape (n_atoms, n_channels)) and v (temporal, shape (n_atoms, n_times_atom))
# For rank-1, D_hat_ is (n_atoms, n_channels, n_times_atom); v = D_hat_[k, 0, :]
D_hat = cdl._D_hat        # (n_atoms, n_channels + n_times_atom) for rank1
# In rank1 mode alphacsc stores [u | v] concatenated along last axis of uv
# Access via transform instead for activations, and use D_hat for atom shape
uv_hat = cdl._D_hat       # shape (n_atoms, n_channels + n_times_atom)
n_ch = 1
u_hat = uv_hat[:, :n_ch]             # spatial filter (1,) per atom
v_hat = uv_hat[:, n_ch:]             # temporal atom  (n_times_atom,) per atom

z_hat = cdl._z_hat        # (n_trials, n_atoms, n_times - n_times_atom + 1)
pobj  = cdl._pobj         # flat list of floats, one entry per D/z sub-step

print(f"\nAtom shape: u={u_hat.shape}  v={v_hat.shape}")
print(f"Activation shape: {z_hat.shape}  nnz frac: {(z_hat > 0).mean():.4f}")
print(f"Objective trajectory (first 5 / last 5 entries):")
pobjs = list(pobj)
print("  ", pobjs[:5])
print("  ...")
print("  ", pobjs[-5:])

# ---------------------------------------------------------------------------
# Pass / fail verdict
# ---------------------------------------------------------------------------
runtime_ok = elapsed < 3600
converged  = len(pobjs) >= 2 and pobjs[-1] < pobjs[0]   # objective decreased overall
# "plausible waveform": atom should have some variation (not flat)
atom_range = v_hat[0].max() - v_hat[0].min()
nontrivial = atom_range > 0.1   # in z-score units, a 0.1 range is minimal

verdict = "PASS" if (runtime_ok and converged and nontrivial) else "FAIL"
print(f"\n--- Verdict: {verdict} ---")
print(f"  runtime {elapsed:.1f}s < 3600s: {runtime_ok}")
print(f"  objective non-increasing: {converged}")
print(f"  atom range {atom_range:.3f} > 0.1: {nontrivial}")

# ---------------------------------------------------------------------------
# Save results text
# ---------------------------------------------------------------------------
results_lines = [
    f"Step 1.2 — Ultradian atom ({ATOM_HOURS}h = {N_TIMES_ATOM} samples @ {FREQ})",
    f"Subject: {SUBJECT}  window: {START} -> {END}",
    f"Signal length: {T} samples ({span_days:.2f} days)",
    f"Missing fraction (original): {mask.mean():.4f}",
    "",
    f"CDL params: n_atoms={N_ATOMS}, n_times_atom={N_TIMES_ATOM}, reg={REG}, "
    f"n_iter={N_ITER}, n_jobs={N_JOBS}",
    "",
    f"Runtime: {elapsed:.2f}s ({elapsed/60:.3f} min)",
    f"Iterations run: {len(pobj)}",
    f"pobj first 10: {pobjs[:10]}",
    f"pobj last 5:   {pobjs[-5:]}",
    f"Activation nnz frac: {(z_hat > 0).mean():.5f}",
    f"Atom range (z-score units): {atom_range:.4f}",
    "",
    f"VERDICT: {verdict}",
    f"  runtime_ok={runtime_ok}  converged={converged}  nontrivial={nontrivial}",
]
(OUT_DIR / "results.txt").write_text("\n".join(results_lines))
print(f"\nResults written to {OUT_DIR}/results.txt")

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
fig_kw = dict(dpi=150, tight_layout=True)
t_axis = np.arange(N_TIMES_ATOM) * 5 / 60   # hours

# 1. Atom shape
fig, ax = plt.subplots(figsize=(7, 3), **fig_kw)
ax.plot(t_axis, v_hat[0], lw=1.8, color="steelblue")
ax.axhline(0, color="gray", lw=0.5, ls="--")
ax.set_xlabel("Time within atom (hours)")
ax.set_ylabel("Amplitude (a.u.)")
ax.set_title(f"Learned atom — Step 1.2 ultradian ({ATOM_HOURS}h) | {SUBJECT}")
fig.savefig(OUT_DIR / "atom_shape.png")
plt.close(fig)

# 2. Activation train (sparse spike plot)
act = z_hat[0, 0, :]        # (T - n_times_atom + 1,)
act_times = time_idx[:len(act)]

fig, axes = plt.subplots(2, 1, figsize=(14, 5), sharex=True, **fig_kw)
axes[0].plot(time_idx, signal, lw=0.5, color="steelblue", alpha=0.8, label="HR (z-scored)")
axes[0].set_ylabel("HR (z-score)")
axes[0].legend(fontsize=8)
axes[1].vlines(act_times[act > 0], 0, act[act > 0], lw=0.6, color="coral", label="activations")
axes[1].set_ylabel("Activation amplitude")
axes[1].set_xlabel("Date (UTC)")
axes[1].legend(fontsize=8)
axes[0].set_title(f"Signal & activations — Step 1.2 ultradian ({ATOM_HOURS}h) | {SUBJECT}")
fig.savefig(OUT_DIR / "activations.png")
plt.close(fig)

# 3. Signal segment: first 3 days, signal vs reconstruction
# reconstruction = sum_k conv(z_hat[0,k], D_hat[k,0])
# Use numpy convolve for the single-atom single-channel case
recon = np.convolve(z_hat[0, 0, :], v_hat[0], mode="full")[:T]
# Scale by u_hat spatial weight
recon *= u_hat[0, 0]

bins_3d = min(3 * 24 * BINS_PER_HOUR, T)
fig, ax = plt.subplots(figsize=(14, 3.5), **fig_kw)
ax.plot(time_idx[:bins_3d], signal[:bins_3d], lw=0.6, color="steelblue",
        alpha=0.7, label="Signal")
ax.plot(time_idx[:bins_3d], recon[:bins_3d], lw=1.2, color="coral",
        alpha=0.9, label="Reconstruction")
ax.set_ylabel("HR (z-score)")
ax.set_xlabel("Date (UTC)")
ax.set_title(f"Signal vs reconstruction (first 3 days) — Step 1.2 | {SUBJECT}")
ax.legend(fontsize=8)
fig.savefig(OUT_DIR / "signal_segment.png")
plt.close(fig)

print(f"Plots saved to {OUT_DIR}/")
print(f"\nSummary: runtime={elapsed:.1f}s  nnz={((z_hat>0).mean()):.4f}  "
      f"atom_range={atom_range:.3f}  verdict={verdict}")
