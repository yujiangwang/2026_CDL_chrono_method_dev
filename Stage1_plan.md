# Stage 1 Plan — alphaCSC Feasibility Check

> Working plan for Stage 1 of Paper 1 (see `Project_guide.md`). Self-contained so it
> can be picked up in a fresh Claude Code session. Update the **Status log** at the
> bottom as steps complete.

## Goal (from the guide)

Confirm `alphaCSC` (CDL via DICOD solver) is **computationally tractable at day-scale
atom lengths** before committing to the framework. Stage 1 is a gating feasibility
check — the deliverable is runtime/convergence evidence and a decision, not a result.

**Pass overall:** flat multi-length CDL runs in reasonable time and recovers atoms at
distinct timescales. **Fail modes to document:** intractable runtime at 24h atoms, no
convergence, or one atom absorbing another's variance (collapse).

---

## The data (`Data/seed/`)

### `collate_labfront/` — Garmin Venu3, **the Stage 1 signal source**
Long-format multi-metric parquet. One `metric` column; values live in
`beatsPerMinute` / `bbi` / `steps` / `temperature` / `stressLevel` / `breathsPerMinute`.
Index is `unixTimestampInMs`; `isoDate` is the parseable timestamp; `timezone` = Europe/London.

| Subject | Span | HR cadence | 5-min coverage | Notes |
|---|---|---|---|---|
| S040  | 30 d | 1/min | **98.7%** | cleanest baseline → **primary Step 1.2–1.4** |
| S088  | 69 d | 1/min | **43%** | ⚠ TWO huge gaps: ~285h and ~414h (device off). Effectively two ~14d segments. **Unsuitable for continuous 4-week CDL** |
| S121  | 31 d | 1/min | 98.6% | Good backup |
| S178  | 30 d | 1/min | 83.9% | Several multi-hour gaps; usable but noisier |
| AT003 | 56 d | 1/min | **93%** | Gaps ≤18h, well-distributed. **Best for circadian/multidien (longest clean recording)** |

- **HR value column:** `beatsPerMinute`, filtered to `metric == 'garmin-device-heart-rate'`.
- **Artefacts:** HR==0 / HR<30 occur ~0.14% (off-wrist) → drop before resampling.
- HR sampled ~once/minute; far exceeds the guide's "hourly or finer" minimum.

### `collate_freestyle_libre_web/` — FreeStyle Libre CGM
Same 4 subjects (S040/088/121/178). Single column `Combined Manual Glucose mmol/L`,
~15-min cadence, ~28–30 days, index `Device Timestamp` (UTC). Glucose is meal/sleep-driven
→ weaker clean circadian test signal. **Hold for Stage 4 / multimodal exploration.**

---

## Key decision: temporal resolution = **5-min grid** (locked)

Atom length is specified in *samples*, so resolution sets the alphaCSC problem size.

| Grid | 2h atom | 24h atom | 4-week signal len | |
|---|---|---|---|---|
| 1-min | 120 | 1440 | ~40,000 | stress test only |
| **5-min** | **24** | **288** | **~8,000** | **primary** |
| 15-min | 8 | 96 | ~2,700 | too coarse for ultradian shape |

5-min matches actigraphy/CDL convention and keeps the 24h atom tractable. The guide
lists downsampling as the fallback if 24h atoms are intractable — we adopt it up front.
**Optional:** rerun 1.3 at 1-min purely as a solver-scaling data point for the paper.

---

## Execution steps

### Step 0 — Environment & loader ✓
- Environment via **`uv`** — `uv sync` from project root, Python 3.11, deps in `pyproject.toml`.
- Loader module `src/load.py` (`load_hr(path, freq, start, end, zscore, interpolate_max_gap_bins)`):
  - Reads labfront parquet, filters `metric == 'garmin-device-heart-rate'`.
  - Drops HR < 30 bpm (off-wrist artefacts, ~0.1% of rows).
  - Parses `isoDate` to UTC, resamples to grid (default 5-min, mean per bin).
  - Returns (1) z-scored signal array, (2) original NaN mask (for Stage 2 masked-CDL), (3) time index.
  - Short gaps (≤6 bins = 30 min by default) linearly interpolated; longer gaps filled with warning (Stage 1 needs dense input; mask preserves truth).
- Validated on all five subjects. S088 flagged as **unsuitable** (see table above).

### Step 1.2 — Ultradian atom
alphaCSC, `n_atoms=1`, `n_times_atom` = 2–4 h (= 24–48 samples @ 5-min), on **1 week of S040**.
- **Pass:** runs <1h, converges, atom is a plausible physiological waveform.
- Record: wall-clock, n_iter to converge, atom plot.

### Step 1.3 — Circadian atom
`n_times_atom` = 24 h (= 288 samples), on **4 weeks of S040** (also try S088, 69 d).
- **Pass:** runs <4h, atom resembles a 24h waveform, activations recur ~daily.
- **Fail:** >4h or no convergence → try 1-min→coarser downsample, or inspect DICOD.

### Step 1.4 — Multi-length single run
Two atom lengths **simultaneously** (2h + 24h) on the same 4-week recording.
- **Pass:** both atoms recover; sparsity distributed across both timescales.
- **Fail/partial:** one atom absorbs the other's variance (collapse), or intractable.

### Step 1.5 — Decision point
Update the `Project_guide.md` decisions log + Status log below with:
runtimes, convergence behaviour, whether timescales separate or collapse, and the
chosen path into Stage 2 (flat / scale-specific λ / downsample / pivot to short atoms).

### Deliverables per step
Numbered script under `scripts/` (e.g. `scripts/s12_ultradian.py`) + a figure
(signal, learned atom(s), activation train) saved to `outputs/`. Keep runs reproducible.

---

## Environment (uv)

- Manager: `uv`. Python pinned (3.11). Core deps: `alphacsc`, `numpy`, `scipy`,
  `mne` (alphacsc dep), `pandas`, `pyarrow`, `matplotlib`, `jupyter`.
- Recreate: `uv sync` from the project root.
- Run anything: `uv run python scripts/...` or `uv run jupyter lab`.

---

## Step 1.5 — Decision (completed 2026-06-04)

### Runtime verdict: PASS — not the bottleneck

All experiments ran in under 35 seconds on a MacBook (8 cores, n_jobs=4):
- 2h atom, 1-week signal: 10s
- 24h atom, 4-week signal: 19s
- Multi-atom runs: 18–35s

**alphaCSC at 24h atom lengths is computationally trivial.** The guide's feared
intractability (>4h) does not materialise at 5-min resolution with the LGCD solver.
This is a positive result to report.

### The core structural finding: full-period atoms do NOT capture full-period oscillations

This is the most important Stage 1 result. Across every reg value (0.3–0.9) and both
subjects (S040, AT003), the 24h atom consistently learns a **sharp midday transient**
(~1–2h wide, peaking around hours 13-15) rather than a 24h waveform. The atom fires
~14–1500 times across 29 days at median spacing ~0.2h — not once per day.

**Why**: CDL's shift-invariance optimises for a sparse set of activations of a repeated
transient shape. The "support" of the atom sets the maximum feature width, but does not
force the atom to span the full support. A compact spike at one position inside a 24h
window is more efficient (lower sparsity cost per unit variance explained) than a
smooth oscillation spanning all 288 samples. The 288-sample support is merely a context
window; CDL finds the best transient within it.

Multi-atom runs confirm this: two simultaneous 24h atoms learn mirror-image spikes
(cosine similarity = −0.19), not different timescales. Residual decomposition (2h atom
first, then 24h on the residual) shows the 2h atom explains 53% of variance and captures
activity bursts well; the 24h atom on the residual captures a noisy slow trend (CoM ~10h)
but not a clear circadian oscillation.

This finding does NOT invalidate CDL for circadian analysis — it recasts the question.

### Decision: path into Stage 2

The guide's option **(a) — short atoms + analyse activations** is now the primary path.

**Rationale:**
- Short atoms (2–4h) cleanly capture activity-burst transients, which DO encode
  circadian information: their density, timing, and amplitude vary systematically across
  the day/night cycle.
- The circadian pattern is in the **activation time series** (when and how much the atom
  fires each day), not in the atom shape itself.
- This is actually the CDL use case closest to existing practice and best supported by
  the solver.

**What to explore next in Stage 2:**
1. Increase n_atoms at short timescales (e.g. 3–5 atoms at 2h) — do they specialise
   on sleep, activity, recovery phases?
2. Test whether the activation density time series (aggregated over 24h) recovers a
   recognisable circadian envelope (compare to cosinor).
3. For a full-period circadian representation, consider bandpass-filtering the signal
   (e.g. Gaussian-smooth to 1-h resolution) before CDL — removes short bursts, leaves
   the slow oscillation for a long atom to learn. This is the "independent per-timescale"
   architecture option in the guide.
4. Scale-specific λ (one per atom length): provisionally still useful even within
   regime (a) if mixing 2h and 4h atoms.

**Honest null interpretation (if Stage 2 also fails):** CDL captures the transient
texture of physiological rhythms, not the oscillatory envelope. Paper contribution
becomes characterising this distinction and proposing a bandpass-CDL hybrid.

### Updated decisions log

| Decision | Outcome | Date | Notes |
|---|---|---|---|
| Atom length regime | **(a) short atoms + activations** | 2026-06-04 | Full-period atoms learn sub-period transients; runtime is not the issue |
| Multi-timescale architecture | Independent per timescale (bandpass → CDL) **or** flat short atoms | 2026-06-04 | Flat multi-length with same-scale atoms collapses to mirror features |
| Scale-specific λ | Provisional: yes | — | Still relevant if mixing 2h/4h atoms |
| PerCDL time warping in scope? | Out of scope for paper 1 | — | |
| Deliverable: paper alone or + package? | TBD | — | |

---

## Open items / things to revisit
- Multimodal (HR + temp + steps + CGM) is out of scope for Stage 1; note for later.
- numpy pinned to <2 (`alphacsc` numpy-2 incompatibility); also requires Python <3.13.
- S088 unusable as continuous 4-week recording (two ~14-day segments with week-scale gaps).

## Status log
| Step | Status | Runtime | Notes | Date |
|---|---|---|---|---|
| 0 env | ✓ done | — | uv project, Python 3.11, alphacsc 0.4.1 | 2026-06-02 |
| 0 loader | ✓ done | — | `src/load.py`; all subjects validated; S088 flagged as gapped | 2026-06-03 |
| 1.2 ultradian | ✓ PASS | 10.2s | n_atoms=1, n_times_atom=24 (2h@5min), 1wk S040. Converged in 31 iters. Atom: sharp rise ~15min, slow decay (plausible activity-burst shape). nnz=50% — reg=0.1 too permissive; note for 1.4. numpy pinned to <2 (alphacsc numpy-2 incompatibility) | 2026-06-04 |
| 1.3 circadian | ✓ PASS (runtime) / MARGINAL (structure) | 19–20s | n_atoms=1, n_times_atom=288 (24h@5min), 4wk S040+AT003. Runs trivially fast. Atom learns sharp midday spike (~hours 13-15), NOT a full 24h oscillation. nnz=19% regardless of reg (even reg=0.9 → 14 activations/day). Reg sweep confirms atom shape is robust to sparsity: always the same midday transient. See reg_sweep_S040.png | 2026-06-04 |
| 1.4 multi-length | ✓ PASS (runtime) / MARGINAL (structure) | <35s all runs | Run A (2 atoms × 24h): atoms learn mirror-image midday spikes (cosine=-0.19), not different timescales. Run C (residual 2h→24h): 2h atom explains 53% variance; 24h atom on residual captures noisy slow trend (centre-of-mass 9.95h), not circadian oscillation. Scale separation does NOT emerge naturally. | 2026-06-04 |
| 1.5 decision | ✓ done | — | See below | 2026-06-04 |
