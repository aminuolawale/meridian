# MERIDIAN

An autonomous deep-sky processing pipeline built from the design in
*Autonomous Deep-Space Astroprocessing* (Revised Edition), Chapters 8–9. See
`DESIGN.md` for the architecture and §12 there for the intended workflow.

You point it at a folder of raw frames and it infers its own parameters from
the data. It writes linear and display products, along with a record of every
inferred value and every quality check, and it states how far each part of
the result can be trusted.

## Install

```bash
source .venv/bin/activate
# fresh machine: python -m venv .venv && .venv/bin/pip install -e '.[dev]'
```

## Use

```bash
meridian run /path/to/session/ --out /path/to/out/ --eta 0.3,0.5,0.8
meridian inspect /path/to/out/science_eta0.5.fits
```

- **Input:** any folder of FITS files: lights, and optionally bias, darks,
  flats, or masters of those. It is searched recursively and doesn't need to
  be sorted. Frames are classified from `IMAGETYP`, `FILTER`, `BAYERPAT` and
  the file name. Stacked or master lights, and the output folders of other
  tools (`process/`, `registered/`, …), are skipped and listed in `run.json`.
- **Colour cameras** are stacked at the sensor's full resolution by Bayer
  drizzle. That needs dithering between frames. Without enough of it, the run
  falls back to half resolution (2×2 superpixels) and says why in the
  `bayer_dither_coverage` gate. `--superpixel` forces half resolution, which is
  faster and uses a quarter of the disk space.
- **η** (0–1) is the restoration's resolution gain: the output FWHM is the
  coadd's divided by 1 + η, but never below 2 px. Stars are fitted with the
  measured PSF before restoration, so bright stars don't dig troughs into
  nebulae. Each η value adds only a few seconds. Values above 0.5 are always
  labelled *not certified*.
- **Output:**

| File | Use it for |
|---|---|
| `coadd_linear.fits` | Measurement. Linear, background-subtracted, not deconvolved, e⁻ per reference exposure, with a VAR plane, mask, PSF, and WCS when the lights carry one |
| `science_eta<η>.fits` | Linear L (restored) plus colour planes. Also includes `RESID` (normalized residual), `SUPPORT` and the full ledger |
| `display_eta<η>.tif` | 16-bit stretched picture for viewing or finishing elsewhere |
| `run.json` | Options, frame table with per-frame accept/reject reasons, log, full provenance |

Other commands:

```bash
meridian replay out/run.json        # rerun from the record and compare with the archived products
meridian restore out/coadd_linear.fits --eta 0.3,0.5   # redo colour, PSF, restoration and display only
meridian simulate /tmp/sim --osc    # synthetic raw session with known truth in /tmp/sim/truth/
```

Useful flags for `run`: `--workers N`, `--mem 16GiB` (Pass-2 budget),
`--exclude DIR`, `--no-star-split`, `--keep-work`, and `--coadd-only` (write only
`coadd_linear.fits` and `run.json`; run `meridian restore` on it later for the rest).

## Reading the report

`meridian inspect` lists every quality check that did anything other than
accept. The ones to act on:

- **`background_model … fallback`**: the background did not follow the
  parallactic angle, so a per-frame quadratic was used instead. This is
  normal on short sessions.
- **`static_background … warn`**: a background that is fixed on the sky
  cannot be told apart from real faint emission. The stack surface removes
  it, along with any emission on the scale of the whole field.
- **`color_reference … warn`**: colour balance assumes the median star is
  white, because Gaia spectrophotometry isn't available offline.
- **`bayer_dither_coverage … fallback`**: the frames weren't dithered enough
  to put every colour on every pixel, so a colour camera's stack is at half
  resolution. Dither by a few pixels (not whole 2-pixel steps) between frames
  next time.
- **`psf_heldout … warn/fallback`**: the PSF measured from the stars doesn't
  predict stars that were held out of the fit, or couldn't be measured at all.
  Expect residuals around stars in the restored products.
- **`restoration_residual … warn`**: that η fails the residual test, or is
  above 0.5, or the PSF is undersampled. Don't trust fine detail there.
- **`frame_quality … fail`**: the frame was rejected (seeing, clouds,
  registration). The reason is in `run.json`.

## Tests

```bash
pytest -m "not slow"     # unit + end-to-end on a simulated session, ~10 s
pytest                   # also reruns the book's Appendix B reference (~1 min)
```
