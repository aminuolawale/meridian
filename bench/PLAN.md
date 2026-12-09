# Improvement plan, its three reviews, and the plan that was implemented

Spec: *Autonomous Deep Space Astroprocessing (Revised)*, cited as "book §x". Baseline: the working tree
as of 2026-12-09 before this plan (snapshot used for every "base" number). Metrics: `bench/METRICS.md`.

## 1. What the baseline measurement found

Simulated sessions (3 scenarios × 3 seeds, `bench/results/report.md`) and the M1 session:

| # | Finding | Evidence | Book |
|---|---|---|---|
| F1 | Faint red nebulosity is greyed in the restored colour planes: R −25 to −27 %, G +7 % | `M3_science.lsb_bias_pct` (osc, osc_bright); the coadd itself is −4 to −8 % | §7.3: linear RGB ratios are to be preserved |
| F2 | Cause of F1: the chroma map adds a constant k = 2σ_L to numerator and denominator ("faint sky tends to neutral") | `stage34.colour_planes` | §7.3 |
| F3 | Blank sky over-subtracted by 0.14–0.21 σ_pixel; faint nebulae 4–8 % too dim in the coadd | `M2_blank_sky_offset_sigma`, `M2_lsb_bias_pct` | §4.1 (single-stack surfaces carve moats), §4.2 (pedestal anchor: noise-corrected low quantile) |
| F4 | The stack surface (GCV polynomial ≤ 4, asymmetric clip) runs on every channel with no object mask, even when the parallactic model was accepted | `run.py::_stack_surface` | §4.1, §4.2 |
| F5 | VAR overstates the noise by 5–11 %: blank-sky z sd 0.89–0.95; the pipeline's own null coadd says the same (rms 0.96 mono) | `M6_noise_whiteness.*.z_std`, ledger `null_coadd` | §8.1 (the contract's Σ), metric 6 |
| F6 | Point-source SNR efficiency 0.77–0.90 of the CRLB; excess large-scale noise (8×8 box variance 1.1–1.6× white) | `M1_eta_snr`, `box_var_ratio.8` | §2.1 metric 1, §3.4 |
| F7 | Pass 2 memory model 10 B per frame-pixel; measured tile peak ≈ 32 B; M1 at 12 workers peaked at 23 GiB | earlier profiling; `m1_base.time.json` | §8.3 |
| F8 | Restoration flux check used a 2.5-FWHM aperture, which counts the sharper restored star as a flux gain (+2 to +5 %) | metric artefact, fixed in the metric | — |

On M1 the parallactic model is rejected for all three channels (χ²_td 2–6× a free quadratic), so the
background there is the free per-frame quadratic plus the degree-4 stack surface (peak-to-peak 6–14 σ).

## 2. Plan v1

- **P1 Chroma without a neutral prior (F1, F2).** Replace `(sm_c + k)/(sm_L + k)` by a chroma map whose
  smoothing grows where the luminance SNR is low (Gaussian scales 1.5 → 24 px; each pixel takes the
  smallest scale at which the smoothed luminance reaches SNR 5). Ratios stay unbiased at every scale.
- **P2 Background.** (a) Mask emission before fitting the stack surface (multi-scale detection on the
  residual, iterated). (b) Degree ≤ 2 when the parallactic model was accepted. (c) Anchor the constant
  term with the book's noise-corrected 2nd percentile (§4.2) on emission-free pixels.
- **P3 Calibrated VAR (F5).** Rescale each channel's VAR by the null coadd's measured RMS².
- **P4 SNR efficiency (F6).** Find the loss; candidate: flux scales from a fixed aperture are biased low
  in poor seeing (measured: up to −8 %), which mis-weights frames.
- **P5 Memory (F7).** Measure the per-tile peak and correct the model; cut the float64 temporaries.

## 3. Review 1: fidelity to the book

*Reviewer stance: every change must be traceable to the text, and nothing may claim more than the book
allows.*

1. **P2(c) misreads §4.2.** The 2nd-percentile rule there anchors the single pedestal *c₁* after an
   accepted parallactic fit. The book also says it "is biased whenever no part of the field is empty".
   As a blanket replacement for the surface's constant term it is not in the book. It is defensible
   only on emission-masked pixels, and the bias must stay visible in the ledger. **Resolution:** apply
   it to the masked residual, record the anchor and the masked fraction, and keep the stage at L0.
2. **P2(a)/(b) are still a single-stack method.** §4.1 says any clipped surface bends into wide
   emission. Masking reduces this; it does not remove it. **Resolution:** the `static_background` WARN
   stays, its text names the masked fraction, and no evidence level is raised.
3. **P3 turns a test into a correction.** §3.5/§8 use the null coadd to *test* whiteness and variance.
   Rescaling VAR by it is a new estimator, and if the null is contaminated (nebula leaking into it) the
   VAR would be corrupted silently. **Resolution:** rescale only when the null passes its whiteness gate
   and the factor is within [0.8, 1.25]; outside that, keep VAR and WARN. Record the factor per channel.
4. **P1 against the book's priorities.** §9.2 puts "the tone mapper and the color matrix" last. But
   F1 is in the *linear science cube*, not the display, so §7.3's ratio preservation and §8.1's contract
   apply. **Resolution:** keep P1; display changes only follow from it.
5. **P4: §3.5 wants Gaia zero points.** Offline there are none, and relative scales from PSF photometry
   are what is available. **Resolution:** acceptable as L0, stated as such. Measure the gain before
   claiming it.
6. **Missing from v1:** §4.3's acceptance criterion for the parallactic model (the predicted shape
   error from the full covariance, not a fixed condition number). **Resolution:** out of scope here
   (M1 rejects the model on χ², not on conditioning). Listed as open.

## 4. Review 2: statistics and evidence

*Reviewer stance: is the improvement real, or tuned to a simulator that shares the pipeline's
assumptions?*

1. **Inverse crime (book Preface, §4.3).** The simulator's sky gradient is the parallactic model
   itself, so a background change can look good on it and fail on real skies. **Resolution:** P2 is
   judged on the simulator *and* on M1, where that model is rejected; M1's background flatness and moat
   depth must not get worse.
2. **The metric was adjusted after seeing baseline numbers** (the η_SNR estimator went through four
   versions). **Resolution:** freeze `metrics.py` before scoring any changed version, and declare that
   (METRICS.md). Report the single-frame validation (1.03, 1.01, 0.84) so the yardstick's precision is
   known: about ±5 %. η changes below that are not claims.
3. **Three seeds.** Small. **Resolution:** report every seed in `results.json`, and count a change as
   real only if it exceeds the seed spread or has the same sign on every seed (METRICS.md).
4. **P1 could trade bias for noise.** Smoothing chroma further at low SNR is still smoothing.
   **Resolution:** also report the display colour metrics and look at M1 crops. Bias at 1–5 σ is the
   claim; it must not create colour blotches (checked visually on M1).
5. **P3 could hide a real noise-model error behind a rescale factor.** **Resolution:** factor in the
   ledger, gated, and the M6 z-sd must reach 1 ± 0.03 *because of* the rescale, not by accident
   elsewhere.
6. **P2(c) on crowded fields.** The 2nd-percentile anchor assumes Gaussian noise. Masked pixels
   still hold faint-star wings (positive skew, which the low quantile is insensitive to) but also
   correlated noise from drizzle. **Resolution:** σ from the masked pixels' own robust spread, not from
   VAR; check `M2_blank_sky_offset_sigma` on all scenarios.

## 5. Review 3: engineering and the user's outcome

*Reviewer stance: the user runs M1 on a 59 GB machine and judges by the picture.*

1. **The stars were the last complaint.** Nothing here may bring back rings, crescents or speckle.
   **Resolution:** the display star metrics (colour in core and ring, dark-ring depth) and M1 crops are
   part of the proof; any regression blocks the change.
2. **P5 is the one with user-visible risk** (an out-of-memory crash on default settings). The other
   items change images; this one decides whether a run finishes. **Resolution:** do it, with a test
   that the admitted concurrency × measured tile peak stays inside `--mem`.
3. **Backward compatibility:** `meridian restore` on an existing `coadd_linear.fits` must still work
   (P1 is in Stage 4a, so old coadds get it; P2 and P3 need a new run). Say so to the user.
4. **Determinism:** P2 adds no randomness. M7 checks it.
5. **Provenance:** every new constant goes into the ledger's `params_in` (scales, k, quantile, rescale
   factor). No hidden knobs (§2.1 metric 7).
6. **Scope:** P4 is open-ended. **Resolution:** time-box it. If no change clears the ±5 % yardstick
   precision, report the loss honestly, with its decomposition.
7. **Tests:** each fix gets a regression test on the simulator (fast: 24-frame mono or 64-frame OSC).

## 6. Plan as implemented (v2)

| Item | Change | Acceptance (declared before scoring) |
|---|---|---|
| P1 | SNR-adaptive multi-scale chroma, no neutral prior | osc/osc_bright `M3_science.lsb_bias_pct` R within ±8 % (base −25 to −27 %); display star colour and dark-ring metrics no worse; M1 nebula science/coadd R/G within 5 % |
| P2 | Emission-masked stack surface (large scales, masked share capped); degree ≤ 2 after an accepted parallactic model; constant term anchored by the noise-corrected 2nd percentile of masked pixels | `M2_blank_sky_offset_sigma` within ±0.07 (base −0.14 to −0.21); `M2_lsb_bias_pct` |bias| down on every scenario; `bg_block_rms` no worse by > 0.02; M1 flatness and moat no worse |
| P3 | VAR × (measured/predicted σ)² per channel, measured on the emission- and star-free blank sky by the lower-tail spread of z, when the factor is in [0.8, 1.25] (see §7: the null coadd was the planned estimator and was rejected) | `M6 z_std` within 1 ± 0.03 on every channel (base 0.89–0.95) |
| P4 | Flux scales from PSF-matched photometry (time-boxed) | adopt only if `M1_eta_snr` rises on every seed with no LSB/colour regression |
| P5 | Memory model from a measured tile peak; fewer float64 temporaries | measured tile peak within ±25 % of the model; M1 peak RSS inside the budget at default workers |
| M7 | (no change) | coadd bytes identical on rerun |

## 7. What happened when it was implemented

Changes against plan v2, each forced by a measurement:

1. **P3's estimator.** On Bayer-drizzled data the null coadd reads RMS ≈ 1.0 while the true blank-sky
   z spread is 0.89–0.93, because drizzle correlates the noise the null differences. The rescale uses
   the blank sky's lower-tail spread (z(15.87 %) − z(2.28 %)), which faint stars do not inflate.
2. **P2's anchor σ.** σ from second differences over-corrected by about 0.06σ, because faint stars
   inflate it. μ = 2·q(15.87 %) − q(2.28 %) uses the lower tail only.
3. **P2's mask, after the first A/B run.** The per-channel emission mask failed its own criterion on
   osc: flatness +0.03–0.05σ and η G/B −0.08. Each channel masked its own noise. Three variants were
   scored on all osc seeds and, from a dump of the pre-surface stack, on M1 (`real.py` measures):

   | variant | osc η R/G/B | osc flatness (true σ) | osc LSB % | M1 moat (σ) | M1 flatness R/G/B |
   |---|---|---|---|---|---|
   | base | 0.84/0.88/0.90 | 0.124/0.135/0.123 | −4.1/−8.2/−5.2 | −12.4 | 0.30/0.35/0.24 |
   | no mask | 0.85/0.85/0.88 | 0.124/0.135/0.125 | −0.9/−2.5/−1.4 | −12.4 | 0.30/0.35/0.24 |
   | per-channel mask | 0.83/0.80/0.81 | 0.138/0.154/0.167 | +0.4/+1.5/−1.3 | −5.4 | 0.30/0.35/0.24 |
   | **shared mask (adopted)** | 0.80/0.82/0.88 | 0.137/0.146/0.136 | −0.5/−0.8/−1.1 | −5.9 | 0.30/0.35/0.24 |
   | shared, 32 px only | 0.82/0.78/0.86 | 0.149/0.154/0.119 | −0.1/−2.6/−1.5 | | |
   | shared, cap 20 % | 0.86/0.82/0.83 | 0.128/0.135/0.144 | −1.4/−1.1/−2.7 | | |

   The shared mask is adopted. It halves the moat on the real session (book §4.1's failure mode), and
   its simulator cost (+0.01σ flatness, η about −0.03) is inside the declared +0.02 limit and the
   seed scatter. The η cost may still be real, and it is the open item.
4. **A Stage 3 defect found by the M1 crops (not in the plan).** The first M1 run of the new code
   drew a dark ring round one bright star in five (survey of 144 bright isolated stars; base: 3 %).
   Diagnosis:
   - The ring did not move when VAR was put back.
   - It halved when the 0.06σ level shift was put back.
   - The empirical PSF's encircled energy within 16 px was 0.955 (base), 0.940 (new) and 0.950 (level put
     back): the PSF stamps assumed the stack's zero exact, so any residual level became PSF wing.

   Fix: one common sky offset (median outer-ring level of the PSF stars) is removed before the
   stamps are cut. After it the PSF is identical (EE16 0.9695) whatever the level, and the rings are
   better than base (below).
   A first hypothesis, the saturated-star annulus fit, was tested and made no difference, and was
   reverted.
5. **Chroma threshold.** At SNR 5 per scale, faint stars below the fitted-star limit were speckled red
   and green on M1. The fine scales now need SNR 15 (fading in from 8), which gives about 10 % colour noise.
6. **P4 not adopted.** Flux scales from 2.5-FWHM apertures with annulus backgrounds changed η by
   −0.03 to +0.05, with mixed signs across seeds and channels.

## 8. Result against the declared acceptance criteria

Simulator: `bench/results/report.md` (base vs final, 3 seeds; every run, the rejected variants
included, is in `results.json`). M1: `bench/results/m1_real.json`, `m1_*.time.json`, `m1_crops/`
(left base, right final; same display pipeline settings).

| Item | Criterion | Result | |
|---|---|---|---|
| P1 | science R LSB within ±8 % | osc −5.9 % (base −24.9); osc_bright −8.5 % (base −27.3) | met on osc, **missed by 0.5 pt** on osc_bright |
| P1 | M1 nebula R/G science vs coadd within 5 % | 2–5σ band +0.35 % (base −3.1 %); B/G +0.8 % (base −2.1 %) | met |
| P1 | display star metrics no worse | dark-ring median osc 0.11 → 0, osc_bright 0.64 → 0.33 ‰; core colour error same; `M5_star_colour_err` osc 1.23 → 1.13, **osc_bright 1.40 → 1.76 %** | met except the osc_bright star-colour error |
| P2 | blank-sky offset within ±0.07σ | mono −0.026; osc −0.057…−0.079; osc_bright −0.052…−0.079 (base −0.14…−0.21) | met on mono; **within 0.01 of the limit** on two OSC channels |
| P2 | LSB \|bias\| down on every scenario | mono −8.3 → +2.4 %; osc −4…−8 → −0.5…−1.1 %; osc_bright −5…−7 → −0.8…+0.3 % | met |
| P2 | flatness no worse by > 0.02σ | true-σ units (÷ z_std): mono 0.133 → 0.116; osc +0.01 | met |
| P2 | M1 flatness and moat no worse | flatness same in true-σ units (VAR-unit +2.7 % = the VAR change); moat −12.4σ → −6.0σ | met |
| P3 | z_std 1 ± 0.03 | every channel 0.988–1.003 (base 0.89–0.95) | met; on M1 neutral (1.00 → 1.02 on an independent mask) |
| P4 | η up on every seed | not adopted | — |
| P5 | tile peak within ±25 % of the model; M1 RSS inside the budget | model +9 % (OSC) / +11 % (mono) above the measured peak; M1 peak RSS 23.2 → 7.7 GiB, budget 20.9 GiB | met |
| M7 | coadd bytes identical on rerun | identical | met |

Also measured:
- **Speed:** M1 wall time 1046 → 848 s (−19 %, 12 workers). Simulator runs are 8–25 % faster and use half the RAM.
- **Bright-star rings on M1:**
  - median −0.38σ → −0.01σ;
  - 10th percentile −1.96σ → −0.80σ;
  - share below −5σ 3.5 % → 2.1 %;
  - χ²_ν 1.105 → 1.140. In the old VAR units that is 1.094: the rise is the 4 % smaller VAR, not a worse fit.
- **η_SNR:** mono 0.87 → 0.93 (beyond the seed spread). OSC is mixed:
  - osc R/G/B −0.04/−0.05/−0.02;
  - osc_bright R/G/B +0.14/−0.02/+0.04.

  The OSC changes are inside the ±5 % yardstick precision, apart from osc G, which is about 1.5 sd down,
  probably from the emission mask (no-mask variant: 0.85). Not claimed either way.

Not fixed, and still open:
- the osc_bright science-plane LSB (−8.5 %) and star-colour error;
- the possible η cost of the emission mask on OSC;
- faint stars carry some of their measured (noisy) colour where base rendered them grey;
- §4.3's covariance-based acceptance of the parallactic model.
