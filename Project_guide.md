# Paper 1: Step-by-Step Checklist

**Research question:** Can CDL recover known multi-scale, non-sinusoidal rhythm atoms from long physiological recordings, and under what conditions does it cleanly separate ultradian, circadian, and multidien structure?

**Falsification criterion:** CDL fails if it cannot recover planted atoms at their correct timescales with better shape fidelity than wavelet MRA and VMD under realistic noise, OR if multi-timescale CDL consistently collapses to a single dominant scale.

**Done criterion:** Submitted paper characterising CDL as a multi-timescale rhythm extraction method with explicit success/failure conditions, head-to-head benchmark on simulated signals, and a real-data teaser.

**Honest null:** CDL does not outperform comparators or collapses to one timescale. Paper contribution becomes characterising why and what architectural fix is needed. Still publishable.

---

## Checklist

### Stage 0: Literature (parallel to Stage 1)

- [ ] **0.1** Run multi-timescale CDL literature review (separate chat prompt provided). Target: understand whether flat multi-length CDL separates timescales or requires hierarchical architecture.
- [ ] **0.2** Read mandatory comparator papers: Baud et al. 2018 (wavelet multidien), Fossion et al. 2017 (SSA actigraphy), Aledavood et al. 2022 (NMF chronotyping).
- [ ] **0.3** Read mandatory multi-scale CDL papers: Mairal et al. 2008, Ophir et al. 2011, Chang et al. 2018.

*These inform design decisions in Stage 2 but should not block Stage 1.*

---

### Stage 1: Feasibility check (GATING — do first)

**Purpose:** Confirm alphaCSC is computationally tractable at day-scale atom lengths before committing to the framework.

- [ ] **1.1 Get a suitable public dataset.** You need a wearable HR or actigraphy recording with a known, strong circadian rhythm. Candidates: UK Biobank accelerometry (public subset), MESA Sleep Study (actigraphy), or any Garmin/Fitbit export from a healthy participant. Minimum: 2 weeks continuous, hourly resolution or finer.

- [ ] **1.2 Single-scale alphaCSC: ultradian atom.** Set atom length to 2–4 hours (in samples). Run alphaCSC on 1 week of HR data. Check: does it run in reasonable time (<1h)? Does it return a non-trivial atom shape?
  - **Pass:** runs, converges, atom looks like a plausible physiological waveform.
  - **Fail:** does not converge, or runtime is prohibitive. If fail → investigate DICOD solver before proceeding.

- [ ] **1.3 Scale up atom length: circadian atom.** Set atom length to 24 hours (in samples). Run alphaCSC on 4 weeks of the same data.
  - **Pass:** runs in <4h, atom resembles a 24h waveform, activation time series shows roughly daily recurrence.
  - **Fail:** runtime >4h or no convergence. If fail → try downsampled signal (reduce temporal resolution to make atom length feasible), or investigate DICOD. Document the failure mode precisely — it is data for paper 1.

- [ ] **1.4 Multi-length single run.** Run alphaCSC with two atom lengths simultaneously (2h + 24h) on the same 4-week recording.
  - **Pass:** both atoms recover; sparsity is distributed across both timescales.
  - **Fail / partial:** one atom absorbs the other's variance, or runtime becomes intractable. Document.

- [ ] **1.5 Decision point.** Based on 1.2–1.4, decide:
  - Is flat multi-length CDL tractable and separating? → Proceed with flat architecture.
  - Is it tractable but collapsing? → Try scale-specific λ before abandoning.
  - Is it intractable at 24h atoms? → Try DICOD or downsampling; if still intractable, pivot to regime (a) (short atoms + analyse activations).
  - Update the decisions log at the bottom of this document.

---

### Stage 2: Design decisions

*Complete after Stage 1 and Stage 0 literature review.*

- [ ] **2.1 Choose atom length regime.** Options:
  - (a) Short atoms + analyse activations (closest to existing practice, safest)
  - (b) Full-period atoms (24h atom for circadian, 7d atom for multidien)
  - (c) Multi-length flat CDL (preferred if Stage 1 passes)
  - *Informed by:* Stage 1 results + multi-scale CDL literature review.

- [ ] **2.2 Choose multi-timescale architecture.** Options:
  - Flat: single CDL, atoms of different lengths, shared or scale-specific λ
  - Hierarchical: learn ultradian atoms → residualise → learn circadian → residualise → multidien
  - Independent per timescale: separate CDL per bandpass-filtered signal
  - *Key question from literature:* does U-Net-style hierarchical structure transfer to unsupervised 1D CDL?

- [ ] **2.3 Decide on scale-specific λ.** Start with scale-specific λ_k (one per atom length). Justification: long atoms activate rarely by design, so a shared sparsity penalty structurally disadvantages them.

- [ ] **2.4 Confirm masked CDL for missing data.** Verify M-Cns-P or M-FISTA (Garcia-Cardona & Wohlberg 2018) is compatible with chosen atom length regime and multi-length setup.

- [ ] **2.5 Confirm PerCDL time warping is out of scope for paper 1.** Flag as known limitation: shift-invariance handles translation but not internal shape deformation (e.g., sleep duration varying day to day within a circadian atom). Reserve for paper 2.

- [ ] **2.6 Update decisions log.**

---

### Stage 3: Simulation study

*Purpose: establish identifiability conditions with ground truth.*

- [ ] **3.1 Build signal generator.** Synthesise recordings with planted atoms at three timescales (ultradian ~2–4h, circadian ~24h, short-multidien ~3–7d). Atom shapes: truncated sinusoid, sawtooth, ramp, sharp spike.

- [ ] **3.2 Baseline condition.** Clean signal, no jitter, no missing data. Confirm CDL recovers all three timescales at cosine similarity > 0.85 with planted atom and activation F1 > 0.80. If it does not under clean conditions, the method needs rethinking before adding noise.

- [ ] **3.3 Stress tests (one variable at a time):**
  - Period jitter: ±10%, ±20%
  - Missing windows: 5%, 15%, 30%
  - Additive noise: SNR 20dB, 10dB
  - Amplitude drift across recording

- [ ] **3.4 Recording length sweep.** Test recovery at 1 week, 2 weeks, 4 weeks, 3 months. Establish minimum length per timescale.

- [ ] **3.5 Recurrence sweep.** Establish minimum number of atom occurrences for reliable recovery.

- [ ] **3.6 Comparator benchmark.** Apply wavelet MRA (Morlet), VMD, and alphaCSC single-timescale to same simulated signals. Compare atom shape recovery (cosine similarity) and activation timing (F1). CDL needs to beat at least two comparators to meet the falsification criterion.

- [ ] **3.7 Multi-timescale collapse test.** Explicitly test whether CDL with multi-length atoms allocates atoms to their planted timescales or collapses. Document systematically.

- [ ] **3.8 Write up simulation results section.**

---

### Stage 4: Real data teaser

*Purpose: demonstrate on real wearable data. No population claims needed here.*

- [ ] **4.1 Confirm NCL 4-week subset modality coverage** (HR-only or multimodal). HR-only is sufficient for teaser.

- [ ] **4.2 Apply validated framework to n = 10–20 participants.**

- [ ] **4.3 Inspect learned atoms.** Are they interpretable? Can each be labelled (e.g., "circadian HR elevation", "ultradian rest-activity transition")? Do activation time series show expected temporal structure?

- [ ] **4.4 Qualitative comparison to established metrics.** Show activation patterns alongside cosinor fit and IS/IV/RA. Do CDL atoms capture something the standard metrics miss?

- [ ] **4.5 Write up teaser section.** Keep claims conservative: "atoms are consistent with known physiology" not "atoms reveal new biology".

---

### Stage 5: Paper

- [ ] **5.1 Write methods section** (CDL framework, simulation design, comparators, real data pipeline).
- [ ] **5.2 Write results section** (simulation: identifiability conditions + benchmark; real data: teaser).
- [ ] **5.3 Write discussion** including: explicit success/failure conditions, comparison to wavelet/VMD/EMD paradigm, PerCDL extension as future work, honest null interpretation if applicable.
- [ ] **5.4 Decide deliverable form: paper alone, or paper + Python package.** (Open item.)
- [ ] **5.5 Submit.**

---

## Decisions log

| Decision | Outcome | Date | Notes |
|---|---|---|---|
| Atom length regime | TBD | — | Pending Stage 1 + lit review |
| Multi-timescale architecture | TBD | — | Pending Stage 1 + lit review |
| Scale-specific λ | Provisional: yes | — | Review after Stage 1 |
| PerCDL time warping in scope? | Out of scope for paper 1 | — | Known limitation; reserve for paper 2 |
| Deliverable: paper alone or + package? | TBD | — | |

---

## Quiet assumptions to revisit at each stage

- Shift-invariance handles period jitter sufficiently at ±10–20%. If not, time warping enters paper 1 scope.
- A 4-week recording is long enough to characterise circadian atom shape. (Probably yes; multidien requires 3 months.)
- Atom shapes in physiological recordings are non-sinusoidal enough that CDL's shape-learning advantage over wavelets is detectable at realistic SNR.
- alphaCSC scales to 24h atoms at wearable resolution. **(Stage 1 tests this directly.)**
- U-Net-style hierarchical CDL does not directly transfer to unsupervised 1D settings. **(Stage 0 literature review should confirm or refute.)**

---

## Literature status

| Paper | Status | Needed for |
|---|---|---|
| Jas et al. 2017 (alphaCSC) | ✓ read | Stage 1 implementation |
| Dupré la Tour et al. 2018 (multivariate CSC) | ✓ read | Stage 2 design |
| Power et al. 2023 (CDL population) | ✓ read | Stage 2 design |
| Roques et al. 2025 (PerCDL) | ✓ read | Stage 2 design |
| Garcia-Cardona & Wohlberg 2018 | ✓ read | Stage 2 masked CDL |
| Liu et al. 2022 (MUSC) | ✓ read | Stage 0 lit review |
| Mairal et al. 2008 | ☐ | Stage 0 lit review |
| Ophir et al. 2011 | ☐ | Stage 0 lit review |
| Chang et al. 2018 | ☐ | Stage 0 lit review |
| Baud et al. 2018 | ☐ | Stage 3 comparator context |
| Fossion et al. 2017 | ☐ | Stage 3 comparator |
| Aledavood et al. 2022 | ☐ | Stage 3 comparator |
