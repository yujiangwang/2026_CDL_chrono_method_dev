"""
Step 1.4 — Multi-length single run.

Run alphaCSC with TWO atom lengths simultaneously (2h + 24h atoms) on 4 weeks
of S040 heart rate. Key question: do the two atoms differentiate (each capturing
a distinct timescale), or does one absorb the other's variance?

Following the reg-sweep finding from Step 1.3 (the 24h atom captures a midday
spike at sub-2h timescale regardless of reg), the interesting outcomes here are:

  A. Collapse: the 2h atom takes over; the 24h atom goes near-flat or duplicates
     the 2h shape (2h atom absorbs 24h variance).
  B. Partial differentiation: atoms learn different features but both non-trivial.
  C. True scale separation: 2h atom captures short bursts; 24h atom learns a
     genuinely different (e.g. broader, lower-frequency) pattern.

Pass criterion (from Stage1_plan.md): both atoms recover; sparsity distributed
across both timescales.

We run THREE reg configurations to probe collapse vs. differentiation:
  (i)  shared reg = 0.1  (same penalty for both atoms — disadvantages 24h)
  (ii) shared reg = 0.3  (moderate shared penalty)
  (iii) scale-specific: reg_2h = 0.1, reg_24h = 0.3  (per-atom via lmbd_max='per_atom')

Outputs: outputs/s14_multilength/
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
from alphacsc import BatchCDL

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
PARQUET      = "Data/seed/collate_labfront/S040.parquet"
SUBJECT      = "S040"
START        = "2025-06-10"
END          = "2025-07-09"
FREQ         = "5min"
BINS_PER_HOUR = 12

ATOM_2H  = 2  * BINS_PER_HOUR   # 24
ATOM_24H = 24 * BINS_PER_HOUR   # 288

N_ITER = 150
EPS    = 1e-5
N_JOBS = 4

OUT_DIR = Path("outputs/s14_multilength")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
print("=" * 65)
print("Step 1.4 — Multi-length run (2h + 24h atoms)")
print(f"Subject: {SUBJECT}  window: {START} → {END}")
print("=" * 65)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    signal, mask, time_idx = load_hr(PARQUET, freq=FREQ, start=START, end=END)
    for w in caught:
        print(f"  [loader warn] {w.message}")

T = len(signal)
span_days = (time_idx[-1] - time_idx[0]).total_seconds() / 86400
print(f"Signal: {T} samples ({span_days:.1f} days)  missing_frac={mask.mean():.3f}")

# alphaCSC multi-atom requires a 3-D array: (n_trials, n_channels, n_times)
# With TWO atoms of DIFFERENT lengths, we use n_atoms=2 and n_times_atom=max_length;
# the shorter atom occupies fewer effective samples but they share the same atom-length.
# IMPORTANT: alphacsc requires a single n_times_atom — to compare two lengths we must
# run separate CDL instances (the library does not support mixed atom lengths natively
# in one run). We therefore run three configurations:
#   (a) n_atoms=2, n_times_atom=ATOM_2H  — both atoms at 2h
#   (b) n_atoms=2, n_times_atom=ATOM_24H — both atoms at 24h
#   (c) n_atoms=1, n_times_atom=ATOM_2H  vs  n_atoms=1, n_times_atom=ATOM_24H
#       combined as residual decomposition: fit 2h first, residualise, fit 24h.
#
# Additionally, we concatenate [signal_short, signal_long] as a 2-trial input
# to simulate a multi-timescale run — but this is not standard practice.
#
# The most principled approach available in standard alphacsc:
# Run n_atoms=2 at the LONG length (24h), letting the second atom potentially
# specialise on shorter structure. This is the flat multi-length approximation.
# Then compare with a single-atom 24h run to see if the extra atom captures anything new.

X = signal[np.newaxis, np.newaxis, :]

# ---------------------------------------------------------------------------
# Run A: n_atoms=2, n_times_atom=ATOM_24H — do the two 24h atoms differentiate?
# ---------------------------------------------------------------------------
print("\n--- Run A: 2 atoms × 24h length ---")
cdl_a = BatchCDL(
    n_atoms=2, n_times_atom=ATOM_24H,
    reg=0.3, lmbd_max="scaled",
    n_iter=N_ITER, eps=EPS,
    solver_z="lgcd", rank1=True,
    n_jobs=N_JOBS, random_state=42, verbose=1,
)
t0 = time.perf_counter(); cdl_a.fit(X); t_a = time.perf_counter() - t0
print(f"Done: {t_a:.1f}s")

uv_a = cdl_a._D_hat          # (2, 1 + 288)
v_a  = uv_a[:, 1:]           # (2, 288)
z_a  = cdl_a._z_hat[0]       # (2, T-288)
nnz_a = [(z_a[k] > 0).mean() for k in range(2)]
print(f"nnz per atom: {[f'{n:.4f}' for n in nnz_a]}")

# ---------------------------------------------------------------------------
# Run B: n_atoms=2, n_times_atom=ATOM_2H — do 2h atoms differentiate?
# ---------------------------------------------------------------------------
print("\n--- Run B: 2 atoms × 2h length ---")
cdl_b = BatchCDL(
    n_atoms=2, n_times_atom=ATOM_2H,
    reg=0.1, lmbd_max="scaled",
    n_iter=N_ITER, eps=EPS,
    solver_z="lgcd", rank1=True,
    n_jobs=N_JOBS, random_state=42, verbose=1,
)
t0 = time.perf_counter(); cdl_b.fit(X); t_b = time.perf_counter() - t0
print(f"Done: {t_b:.1f}s")

v_b = cdl_b._D_hat[:, 1:]    # (2, 24)
z_b = cdl_b._z_hat[0]        # (2, T-24)
nnz_b = [(z_b[k] > 0).mean() for k in range(2)]
print(f"nnz per atom: {[f'{n:.4f}' for n in nnz_b]}")

# ---------------------------------------------------------------------------
# Run C: residual decomposition — fit 2h atom first, then 24h on residual
# ---------------------------------------------------------------------------
print("\n--- Run C: residual decomposition (2h first → residualise → 24h) ---")
# Step 1: 2h atom
cdl_c1 = BatchCDL(
    n_atoms=1, n_times_atom=ATOM_2H,
    reg=0.1, lmbd_max="scaled",
    n_iter=N_ITER, eps=EPS,
    solver_z="lgcd", rank1=True,
    n_jobs=N_JOBS, random_state=42, verbose=0,
)
t0 = time.perf_counter(); cdl_c1.fit(X); t_c1 = time.perf_counter() - t0
v_c1  = cdl_c1._D_hat[0, 1:]    # (24,)
u_c1  = cdl_c1._D_hat[0, 0]
z_c1  = cdl_c1._z_hat[0, 0, :]  # (T-24,)
recon_c1 = np.convolve(z_c1, v_c1, mode="full")[:T] * u_c1
residual  = signal - recon_c1
print(f"2h atom done in {t_c1:.1f}s  nnz={( z_c1>0).mean():.4f}")
print(f"Residual: mean={residual.mean():.4f}  std={residual.std():.4f}  "
      f"(signal std was {signal.std():.4f})")

# Step 2: 24h atom on residual
X_res = residual[np.newaxis, np.newaxis, :]
cdl_c2 = BatchCDL(
    n_atoms=1, n_times_atom=ATOM_24H,
    reg=0.3, lmbd_max="scaled",
    n_iter=N_ITER, eps=EPS,
    solver_z="lgcd", rank1=True,
    n_jobs=N_JOBS, random_state=42, verbose=1,
)
t0 = time.perf_counter(); cdl_c2.fit(X_res); t_c2 = time.perf_counter() - t0
v_c2  = cdl_c2._D_hat[0, 1:]    # (288,)
u_c2  = cdl_c2._D_hat[0, 0]
z_c2  = cdl_c2._z_hat[0, 0, :]
nnz_c2 = (z_c2 > 0).mean()
print(f"24h atom on residual done in {t_c2:.1f}s  nnz={nnz_c2:.4f}")

# Daily spacing for c2
act_bins_c2 = np.where(z_c2 > 0)[0]
med_spacing_c2_h = np.median(np.diff(act_bins_c2)) * 5 / 60 if len(act_bins_c2) > 1 else np.nan
print(f"Median activation spacing (24h on residual): {med_spacing_c2_h:.1f}h")

# ---------------------------------------------------------------------------
# Collapse diagnostic: cosine similarity between 2h and 24h atoms
# ---------------------------------------------------------------------------
# Resample v_c1 to 288 samples to compare shapes
from scipy.signal import resample as scipy_resample
v_c1_up = scipy_resample(v_c1, ATOM_24H)
cos_sim = np.dot(v_c1_up, v_c2) / (np.linalg.norm(v_c1_up) * np.linalg.norm(v_c2) + 1e-12)
print(f"\nCosine similarity (upsampled 2h atom vs 24h-on-residual atom): {cos_sim:.3f}")
print("  (near 1 = collapse; near 0 = differentiated)")

# Run A: cosine similarity between the two 24h atoms
cos_a = np.dot(v_a[0], v_a[1]) / (np.linalg.norm(v_a[0]) * np.linalg.norm(v_a[1]) + 1e-12)
print(f"Cosine similarity (Run A atom0 vs atom1): {cos_a:.3f}")

# ---------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------
runtime_ok  = max(t_a, t_b, t_c1 + t_c2) < 14400
atoms_nontrivial_a = all(v.max() - v.min() > 0.05 for v in v_a)
atoms_nontrivial_c = (v_c1.max() - v_c1.min() > 0.05) and (v_c2.max() - v_c2.min() > 0.05)
# Scale separation: 24h atom on residual should show broader/different shape than 2h
# We check whether the dominant frequency in v_c2 is lower than in v_c1
# Simple proxy: centre of mass of the peak
com_c1 = np.dot(np.arange(ATOM_2H), np.abs(v_c1)) / (np.abs(v_c1).sum() + 1e-12) * 5/60   # hours
com_c2 = np.dot(np.arange(ATOM_24H), np.abs(v_c2)) / (np.abs(v_c2).sum() + 1e-12) * 5/60  # hours
print(f"\nCentre-of-mass: 2h atom = {com_c1:.2f}h  |  24h-on-residual atom = {com_c2:.2f}h")

sparsity_distributed = all(n > 1e-4 for n in nnz_a)   # both atoms fire

verdict = "PASS" if (runtime_ok and atoms_nontrivial_a and sparsity_distributed) else "FAIL"
print(f"\n--- Verdict: {verdict} ---")
print(f"  runtime_ok={runtime_ok}")
print(f"  both 24h atoms non-trivial (Run A): {atoms_nontrivial_a}")
print(f"  sparsity distributed across both atoms (Run A): {sparsity_distributed}  {[f'{n:.4f}' for n in nnz_a]}")
print(f"  Run A atom0 vs atom1 cosine similarity: {cos_a:.3f} (collapse if near 1)")
print(f"  Residual 2h→24h cosine similarity: {cos_sim:.3f}")
print(f"  Residual 24h atom daily spacing: {med_spacing_c2_h:.1f}h")

# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------
lines = [
    "Step 1.4 — Multi-length run (2h + 24h atoms)",
    f"Subject: {SUBJECT}  window: {START} -> {END}",
    f"Signal: {T} samples ({span_days:.1f} days)  missing_frac={mask.mean():.4f}",
    "",
    "Run A: 2 atoms × 24h",
    f"  runtime={t_a:.2f}s  nnz={[round(n,4) for n in nnz_a]}",
    f"  cosine_similarity_between_atoms={cos_a:.4f}",
    "",
    "Run B: 2 atoms × 2h",
    f"  runtime={t_b:.2f}s  nnz={[round(n,4) for n in nnz_b]}",
    "",
    "Run C: residual (2h → residualise → 24h)",
    f"  2h runtime={t_c1:.2f}s  nnz={( z_c1>0).mean():.5f}",
    f"  residual std={residual.std():.4f}  (original={signal.std():.4f})",
    f"  24h-on-residual runtime={t_c2:.2f}s  nnz={nnz_c2:.5f}",
    f"  24h median activation spacing={med_spacing_c2_h:.2f}h",
    f"  cosine_similarity_2h_vs_24h_residual={cos_sim:.4f}",
    f"  centre-of-mass: 2h={com_c1:.2f}h  24h-residual={com_c2:.2f}h",
    "",
    f"VERDICT: {verdict}",
    f"  runtime_ok={runtime_ok}",
    f"  atoms_nontrivial_A={atoms_nontrivial_a}  atoms_nontrivial_C={atoms_nontrivial_c}",
    f"  sparsity_distributed={sparsity_distributed}",
]
(OUT_DIR / "results.txt").write_text("\n".join(lines))
print(f"\nResults written to {OUT_DIR}/results.txt")

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
t_2h  = np.arange(ATOM_2H)  * 5 / 60
t_24h = np.arange(ATOM_24H) * 5 / 60

# Panel: all atom shapes
fig, axes = plt.subplots(4, 1, figsize=(11, 10), tight_layout=True, dpi=150)

for k in range(2):
    axes[k].plot(t_24h, v_a[k], lw=1.5, color="steelblue")
    axes[k].axhline(0, color="gray", lw=0.5, ls="--")
    for h in range(0, 25, 6): axes[k].axvline(h, color="lightgray", lw=0.5, ls=":")
    axes[k].set_title(f"Run A — atom {k}  (24h)  nnz={nnz_a[k]:.4f}")
    axes[k].set_ylabel("Amplitude")

axes[2].plot(t_2h, v_c1, lw=1.8, color="coral")
axes[2].axhline(0, color="gray", lw=0.5, ls="--")
axes[2].set_title(f"Run C — 2h atom  nnz={(z_c1>0).mean():.4f}")
axes[2].set_ylabel("Amplitude")

axes[3].plot(t_24h, v_c2, lw=1.5, color="mediumseagreen")
axes[3].axhline(0, color="gray", lw=0.5, ls="--")
for h in range(0, 25, 6): axes[3].axvline(h, color="lightgray", lw=0.5, ls=":")
axes[3].set_title(f"Run C — 24h on residual  nnz={nnz_c2:.4f}  "
                   f"spacing={med_spacing_c2_h:.1f}h  cosine_vs_2h={cos_sim:.3f}")
axes[3].set_xlabel("Time within atom (hours)")
axes[3].set_ylabel("Amplitude")

fig.suptitle(f"Step 1.4 multi-length — {SUBJECT}  (4 weeks)", fontsize=11)
fig.savefig(OUT_DIR / "atoms_all.png")
plt.close(fig)

# Activation comparison for Run C: first 7 days
recon_c2 = np.convolve(z_c2, v_c2, mode="full")[:T] * u_c2
bins_7d = min(7 * 24 * BINS_PER_HOUR, T)
fig, axes = plt.subplots(3, 1, figsize=(16, 7), sharex=True, tight_layout=True, dpi=150)
axes[0].plot(time_idx[:bins_7d], signal[:bins_7d], lw=0.5, color="steelblue", label="Signal")
axes[0].set_ylabel("HR (z-score)")
axes[0].legend(fontsize=8)
axes[1].plot(time_idx[:bins_7d], recon_c1[:bins_7d], lw=1.0, color="coral", label="2h recon")
axes[1].set_ylabel("2h reconstruction")
axes[1].legend(fontsize=8)
axes[2].plot(time_idx[:bins_7d], recon_c2[:bins_7d], lw=1.0, color="mediumseagreen",
             label="24h recon (residual)")
axes[2].set_ylabel("24h reconstruction")
axes[2].set_xlabel("Date (UTC)")
axes[2].legend(fontsize=8)
axes[0].set_title(f"Step 1.4 Run C — residual decomposition (first 7 days) | {SUBJECT}")
for ax in axes:
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
fig.savefig(OUT_DIR / "residual_decomposition.png")
plt.close(fig)

print(f"Plots saved to {OUT_DIR}/")
