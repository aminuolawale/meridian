# Benchmark metrics (declared before the improved pipeline was scored)

Book §9.2: "Metrics and their aggregation should be declared before results are seen." These
definitions, and the acceptance criteria in `bench/PLAN.md`, were written after the *baseline* had been
measured and before any changed version was scored.

Code: `src/meridian/bench/metrics.py` (scoring), `src/meridian/bench/suite.py` (A/B runner).
Every version runs in its own process on the **same** simulated raw sessions (generated once). The
scoring code is the same for all versions and reads only the files a run writes.

## Scenarios (`suite.SCENARIOS`), seeds 11, 12, 13

| name | session |
|---|---|
| `mono` | 24 mono frames, 480×360, 450 stars, 4 nebula blobs, rotating sky gradient, CRs, a satellite trail |
| `osc` | 64 RGGB frames (Bayer drizzle), same scene model |
| `osc_bright` | as `osc` plus 12 stars of 5e5–5e6 e- that saturate |

Aggregation: mean ± sd over the three seeds, per metric and channel. A change counts as an
improvement only if the mean moves the right way by more than the larger of the two spreads, or
every seed moves the same way.

## The book's seven metrics (§2.1), as measured here

1. **M1 point-source SNR efficiency η_SNR** = σ_CRLB / σ_f. σ_CRLB from the truth (Eq. 2.1:
   every exposure's transparency, seeing, sky, dark, read noise; Bayer sampling fraction ¼, ½, ¼ for
   R, G, B). σ_f: spread of a matched-filter flux at random positions where the truth scene adds less
   than 3% of the filter noise, divided by the flux scale g from bright isolated stars. The filter
   is a Moffat fitted jointly to those stars, evaluated at each source's sub-pixel position. One
   global background level per image. **Validation:** single calibrated simulated frames score 1.03,
   1.01 (with ≥ 7 bright isolated stars) and 0.84 (with 5).
   Also `M1_faint_flux_bias_pct`: matched-filter flux / truth for isolated SNR 5–20 stars.
2. **M2 LSB bias** = Σ(coadd − truth nebula) / Σ truth nebula over pixels where the truth nebula is
   1–5 σ_pixel and stars add < 0.1 σ (coadd); `M2_blank_sky_offset_sigma`: median of blank sky
   in σ_pixel (truth: 0); `M2_bg_block_rms_sigma`: spread of 16×16 block medians of
   (coadd − truth nebula) on blank sky, in σ_pixel (white noise alone: ≈ 1.25/16 ≈ 0.08).
   `M3_science.lsb_bias_pct`: the same on each restored colour plane, against that plane's own
   star flux scale.
3. **M3 resolution and integrity** (restored science image at η = 0.5): FWHM of stacked bright
   stars (coadd and science), ellipticity, χ²_ν from the ledger, Gibbs troughs (deepest annulus
   1–5 FWHM below the local background, in that annulus' σ; median, and fraction of stars beyond
   3σ), flux change of isolated stars science/coadd in a 5-FWHM aperture.
4. **M4 astrometric residual**: RMS (raw px) of windowed centroids of bright isolated stars in the
   coadd about the affine map fitted from the truth catalogue (no Gaia offline).
5. **M5 colour**: channel-scale error of the coadd (g_R/g_G − 1, g_B/g_G − 1; the simulator's channels
   have equal response, so 0 is right); per-star colour error |log((R/G)_meas/(R/G)_true)| for
   isolated SNR > 30 stars; halo colour of saturated stars (2–4 FWHM annulus).
6. **M6 noise whiteness** of the coadd on blank sky: z = (coadd − truth nebula)/√VAR —
   robust sd (1 if VAR is right), lag-1 correlation in x and y, and the variance of 4×4 and 8×8 box
   sums over k² times the pixel variance (1 for white noise).
7. **M7 reproducibility**: the first scenario/seed is run twice per version; coadd bytes must be
   identical.

Display (what the user looks at): for bright isolated stars and saturated stars, star colour error
in the core (< 0.6 FWHM) and in a 1–2.5 FWHM ring of `display_eta0.5.tif` against truth (one white
balance removed); dark ring depth = deepest annulus mean below the local display background, in
‰ of full scale.

Engineering: wall time and peak RSS of the whole process tree (sampled every 0.2 s).

## Real data (M1, 220 of 285 frames, ASI585MC)

No truth, so only checks that need none:
- null-coadd RMS/lag-1 (ledger) and blank-sky z = sci/√VAR on the emission-masked sky;
- faint-nebula colour fidelity: R/G and B/G of the restored science planes against the linear coadd,
  in a smoothed region of the nebula at 2–20 σ (should agree: §7.3 ratio preservation);
- background flatness: spread of 64-px block medians of the emission-masked coadd, in σ_pixel;
- moat depth: lowest azimuthal mean of the coadd in rings 1.1–2 nebula radii around M1, in σ;
- χ²_ν, star FWHM in coadd and science, and wall time and peak RSS for the same `--workers`;
- the same crops of `display_eta0.5.tif` before and after;
- dark rings round bright stars: over the bright isolated stars of the first run's coadd, the lowest
  annulus mean of the restored luminance between 6 and 40 px against the level beyond 40 px, in σ of a
  30-pixel mean; reported as median, 10th percentile and the share below −5σ. *Added after scoring
  began*, because the first M1 run of the changed code showed a deeper ring on one star; it is applied
  to every run alike.

Unit note: `M2_bg_block_rms_sigma` (and the M1 flatness) divide by √VAR. A change that calibrates VAR
(P3: VAR fell by 5–11 % on the simulator) raises these numbers by the same factor with no change in the
image. Compare in true-σ units, value / `z_std`, when VAR differs between versions.
