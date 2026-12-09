# MERIDIAN — Software Design

*Implementation design for the pipeline specified in* Autonomous Deep-Space
Astroprocessing *(Revised Edition, Dec 2026), Chapters 8–9. Section and
equation numbers below refer to that book.*

Status: **end-to-end pipeline working** (`meridian run` on real OSC and mono
LRGB+Ha sessions; see README.md). Built so far: M0 contract/runner, the M1
simulator (`meridian simulate`, truth-checked end-to-end test), Pass 1
(calibration masters, PTC/header gain, star detection, triangle registration
with polynomial transforms, per-frame Moffat PSF, parallactic-or-quadratic
background with gate), Pass 2 (tile streaming, Tukey rejection with
substitution, Zackay–Ofek coadd with spline-resampling PSD, weight-balanced
null coadd), stack surface, starlet-SURE chroma denoising, multiresolution-
support FISTA restoration with η dial and FDR residual gate, star-ratio colour
calibration, SNR-gated render with PSF star split, `inspect`/`replay`.
Stages 3–4 can be rerun from an archived coadd (`meridian restore`).
Not built: Gaia plate solving and photometric colour (outputs are L0),
Radon streak detection, frame-chunked rejection when one tile exceeds memory,
GPU backend, `bench` (M8).

This document turns the book's paper
design (four-plane data contract, two-pass out-of-core execution, η dial) into a
buildable codebase, and orders the work so that each piece earns a higher
level of evidence (Table P.1) before the next one depends on it.

---

## 1. Goals and non-goals

**Goals**

1. A library-first Python package (`meridian`) with a thin CLI, implementing
   the Chapter 8 pipeline: raw FITS in → linear Science FITS cube + 16-bit
   display master out.
2. *Autonomy in the book's sense* (§8 intro): every stage **measures what it
   did**, and the next stage **acts on that measurement**. Gates and fallbacks
   are first-class code, not log messages.
3. Every number the pipeline infers is recorded (metric 7, §2.1): gain, read
   noise, weights, thresholds τⱼ*, η, χ²ᵥ, seeds, versions.
4. Every output carries its **evidence level** (L0–L5), so the software cannot
   claim more than the book does.
5. A simulation + benchmark harness that exists *before* the engines it judges
   (§9.2: "fix the benchmark design before software exists to bias it").

**Non-goals (for v1)**

- A GUI or interactive editor. The only user controls are η and output paths.
- Claiming parity with PixInsight/Siril. That is Phase 7 and needs the
  benchmark, not the engine.
- Joint forward restoration from raw pixels (Open Problem 1) and posterior
  sampling (Open Problem 2). The architecture leaves room; v1 does not build them.
- Camera-raw (CR2/NEF) ingestion and XISF write. XISF *read* is a stretch goal.

---

## 2. Guiding principles

| Principle | Consequence in code |
|---|---|
| The data contract is the API | Stages never pass bare arrays; they pass `Record` objects (§4). |
| A stage is only autonomous if it can say "I failed" | Every stage returns `Diagnostics`; a `Gate` decides accept / retry / fallback. |
| Model downside decides adoption (§9.1) | Each model-based method (parallactic background, color matrix) ships with its simpler baseline and a rule that picks between them on measured evidence. |
| Nothing is cached in Pass 2 (§8.2) | Re-running a stage recomputes from raw. A `--keep-intermediate` debug flag exists, but is off by default. |
| Evidence is data | `EvidenceLevel` is an enum on every product and every stage implementation. |
| Determinism | One root seed; every stochastic step derives its RNG from `(root_seed, stage, tile_id)`. |

---

## 3. System overview

```
            ┌──────────────────────── Pass 1: global profiling ────────────────────────┐
 raw FITS → │ 1a Ingest & classify → PTC (g, σrd) → master bias/dark/flat + variance    │
            │ 1b per frame (streamed once): Gaia quad solve + SIP-3 → zero-point Fm →   │
            │    star stamps → eigen-PSF → 32×32 superpixels → parallactic BG solve     │
            │    GATES: solve quality · BG conditioning/χ²td → fallback GCV-TPS          │
            └──────────────────────────────┬───────────────────────────────────────────┘
                                           │  GlobalModel (compact, in memory, persisted)
            ┌──────────────────────────────▼───────────────────────────────────────────┐
            │ Pass 2: fused out-of-core tile streaming (256² core + 32 px halo)         │
            │  per tile: read raw rects → calibrate (I,Σ,M) → subtract Bm → warp →      │
            │  Radon streaks → GESD/Tukey substitution → Zackay–Ofek coadd (with Nm(k)) │
            │  GATES: outlier fraction · whiteness of coadd noise                        │
            └──────────────────────────────┬───────────────────────────────────────────┘
                                           │  Linear proper coadd (per channel)  ──► archived
            ┌──────────────────────────────▼───────────────────────────────────────────┐
            │ Stage 3: Gaia color fit (linear) · chroma GAT-starlet denoise (SURE τⱼ*)  │
            │          luminance restoration, Gaussian data term, eigen-PSF, K(η)        │
            │          GATE: residual z_res with FDR control at each η                   │
            │ Stage 4a: apply color calibration, propagate covariance → Science cube    │
            │ Stage 4b: refit PSF, star/nebula split, SNR-gated ratio-capped stretch    │
            └───────────────────────────────────────────────────────────────────────────┘
```

---

## 4. The data contract

### 4.1 In memory: `Record`

```python
@dataclass(frozen=True)
class Record:
    sci:   Array          # float32 flux  (H, W) or (C, H, W)
    var:   Array          # float32 diagonal variance; (6, H, W) for matrix-calibrated RGB
    mask:  Array          # uint16 bitmask (MaskBit flags)
    psf:   PSFModel       # eigen-stamps ψⱼ + polynomial coeffs aⱼ(u,v)
    wcs:   WCS            # astropy WCS incl. SIP
    noise: NoiseModel     # off-diagonal part (§4.3) — absent from the book's six HDUs
    meta:  Provenance     # append-only ledger
    evidence: EvidenceLevel
```

`Array` is a backend-neutral alias (NumPy by default, CuPy optional, §8).

### 4.2 On disk: multi-extension FITS

The six HDUs from §8.1, plus the four the book says a complete contract needs
(§8.1 "Three limits…"):

| HDU | Type | Contents | Source |
|---|---|---|---|
| `SCI` | f32 image | calibrated linear flux | book |
| `VAR` | f32 image/cube | diagonal Σ, or 6 unique covariance planes for matrix RGB | book |
| `MASK` | u16 image | saturation, CR, Radon streak, substituted, edge coverage, … | book |
| `PSF` | bintable | eigen-PSF stamps + polynomial coefficients | book |
| `RESID` | f32 image | normalized forward residual z_res | book |
| `PROVENANCE` | bintable + JSON | inferred parameters, versions, seeds, gate decisions | book |
| `NOISEPSD` | bintable | per-tile noise power spectrum (resampling correlation) | added |
| `COMMONVAR` | bintable | common-mode variance of master dark/flat | added |
| `SUPPORT` | u8 cube | multiresolution support per scale | added |
| `BGDIAG` | bintable | background model choice, condition number, predicted error, χ²td | added |

Mask bits are fixed in `meridian.contract.MaskBit` and written to the header so
files are self-describing. A Zarr writer with the same schema is the
alternative for mosaics too large for one FITS file.

### 4.3 Noise model beyond the diagonal

Open Problem 3 says full covariance cannot be stored. v1 stores the compact
form the book proposes and makes it queryable:

```python
class NoiseModel:
    diag: Array                      # == VAR
    common_mode: dict[str, float]    # e.g. {"master_dark": σ², "master_flat": σ²}
    tile_psd: dict[TileId, Array]    # radially averaged noise PSD per tile
    def aperture_variance(self, aperture) -> float: ...   # what photometry actually needs
```

Downstream estimators (SURE, RESID normalization) take a `NoiseModel`, not a
variance array, so they can't silently assume whiteness. White-noise SURE on
correlated noise was biased by −108 % in the book's test (Table 9.1); this API
choice is the structural guard against that.

### 4.4 Provenance ledger

Append-only list of entries:

```python
@dataclass(frozen=True)
class LedgerEntry:
    stage: str             # "pass1.ptc", "pass2.coadd", ...
    impl: str              # implementation id + version
    evidence: EvidenceLevel
    params_in: dict        # user/config inputs (should be almost empty)
    params_inferred: dict  # g, σrd, (gm, qm), τⱼ*, η, K(η), χ²ᵥ, ...
    gate: GateDecision | None
    seed: int | None
    wall_time_s: float
```

Serialized to the `PROVENANCE` HDU and to a sidecar `run.json`. A run is
reproducible from `raw files + run.json`; a `meridian replay` command checks
that.

---

## 5. Stage framework

### 5.1 Interfaces

```python
class Stage(Protocol):
    name: str
    evidence: EvidenceLevel          # level of the *method*, from Table 8.1
    def run(self, ctx: RunContext, inp: StageInput) -> StageResult: ...

@dataclass
class StageResult:
    output: Any                      # Record, GlobalModel fragment, ...
    diagnostics: Diagnostics         # measurements the gate reads
    ledger: list[LedgerEntry]

class Gate(Protocol):
    def decide(self, d: Diagnostics) -> GateDecision   # ACCEPT | RETRY(params) | FALLBACK(stage) | FAIL
```

A `StageRunner` executes `stage → gate → (retry | fallback)` with a bounded
retry count and records every decision. Fallbacks are declared, not ad hoc:

```python
PIPELINE = [
    Step(PTCProfiler(),           gate=PTCSanity()),
    Step(PlateSolver(),           gate=SolveQuality(),      on_fail=DropFrame()),
    Step(EigenPSF(),              gate=HeldOutStarCheck()),
    Step(ParallacticBackground(), gate=BGConditioning(k=3), fallback=GcvTpsBackground()),
    ...
]
```

### 5.2 Gates from the book

| Gate | Measurement | Action | Ref |
|---|---|---|---|
| PTC sanity | g, σrd vs header; flat pair mean match | prefer measured; warn on >10 % disagreement | Eq. 8.2 |
| Solve quality | matched stars, RMS vs Gaia, SIP residual | reject frame | §3.1 |
| BG conditioning | cond(AᵀA), predicted gradient error vs noise floor, χ²td | fall back to GCV thin-plate spline; flag "static gradient undetectable" always | §4.3 |
| Outlier fraction | per-pixel rejection rate | > 12 %: flag tile, widen to Tukey, mark low confidence | Table 9.1 |
| Coadd whiteness | lag-1 correlation, PSD flatness | record; feed NoisePSD | §3.4 |
| Restoration residual | z_res with FDR control | cap η, mark fine detail "not certified" above threshold | §5.5 |
| Color model choice | emission-line fraction / narrowband filter | force diagonal; matrix only for continuum fields | §4.4, Table 4.2 |

Thresholds live in one versioned file (`meridian/gates/defaults.toml`) and are
themselves recorded in provenance. They are *not* user-tunable knobs in the CLI.

---

## 6. Execution model

### 6.1 Pass 1

- Streams each frame once; holds only compact products: `FrameProfile`
  (WCS, Fm, PSF coeffs, superpixel grid, quality stats). Roughly O(kB) per frame.
- Embarrassingly parallel per frame (process pool), then a global reduce for
  eigen-PSF (PCA across stamps) and the parallactic solve (O(M²·Nsub + M³)).
- Output: `GlobalModel`, persisted as `global.fits` so Pass 2 can restart
  without redoing Pass 1.

### 6.2 Pass 2 tile scheduler

```python
class TilePlan:      # 256² core, halo = max(32, 2·R_psf), output-sky grid
class TileScheduler:
    def concurrency(self, M: int, budget_bytes: int, headroom=0.25) -> int
        # bytes/tile = M · T_buf² · 10  +  work_arrays   (§8.3)
```

- The memory model of §8.3 becomes the scheduler's admission control. With
  M = 400 and 4 GiB it admits 7 tiles; at M = 1000, 3. If even one tile doesn't
  fit, the scheduler switches to **frame-chunked rejection** (two sub-passes:
  robust location/scale per pixel, then accumulate), and records that.
- Raw readers open rectangle sub-reads (`astropy.io.fits` section access,
  `fitsio` for compressed HDUs). A bounded file-handle LRU avoids the
  "M open files" cost the book flags as unmodelled.
- Tile results are cross-faded over the clean 16 px margin into the output
  mosaic, which is a memory-mapped FITS/Zarr array.
- **Known open problem:** seams where weights differ between tiles (§8.3 ex.).
  v1 measures seam amplitude as a diagnostic; it does not claim to remove it.

### 6.3 OSC handling

Bayer photosites become four sparse streams drizzled to the sky grid (§8.2).
The scheduler checks dither coverage per colour per output pixel first; if it is
incomplete, it falls back to 2×2 superpixels at half resolution (see §14).

### 6.4 Stages 3–4

Run on the full linear master (or tile-by-tile with PSF-radius halos for large
mosaics). Fixed ordering (§8.2):

1. Color fit on linear coadd (diagonal default, Ĉ optional).
2. Chroma: GAT → starlet → per-scale covariance-aware MC-SURE → inverse GAT.
3. Luminance: restoration with Gaussian data term, spatially varying eigen-PSF,
   positivity, multiresolution support; iterations K(η) = round(12 + 128·η^1.3).
4. Apply color, propagate Ĉ diag(Σ)Ĉᵀ to VAR.
5. Display: refit PSF on restored data, star split, SNR-gated stretch with ratio cap.

η is the *only* user parameter. The η-indexed products are cheap to emit at
several settings (restoration iterates are checkpoints), so the CLI accepts
`--eta 0.2,0.5,0.8` and writes all three.

---

## 7. Package layout

```
meridian/
  pyproject.toml
  DESIGN.md
  src/meridian/
    contract/        Record, MaskBit, NoiseModel, Provenance, EvidenceLevel, FITS/Zarr IO
    core/            Stage, Gate, StageRunner, RunContext, seeding, backend (numpy|cupy)
    ingest/          header parsing, frame classification, FITS/XISF readers
    calib/           PTC, masters, first-order variance, common-mode bookkeeping
    astrometry/      star detection, quad hashing, Gaia DR3 cache, SIP fit
    psf/             Moffat fits, stamps, eigen-PSF PCA, spatial polynomials, adjoint
    background/      parallactic solver, GCV-TPS, plane baseline, identifiability report
    resample/        kernels, drizzle, Bayer-lattice drizzle, noise-PSD propagation
    reject/          Radon streaks, GESD, Huber/Tukey IRLS, substitution
    coadd/           Zackay–Ofek tiled proper coaddition, scalar-weight baseline
    color/           Gaia SPCC diagonal, matrix Ĉ, narrowband palettes
    restore/         RL baseline, multires-support RL, Gaussian-likelihood solver, PnP-ADMM (later)
    denoise/         GAT, starlet, SURE variants (white, GAT, MC covariance-aware)
    render/          MidTF/Lupton/GHS baselines, SNR-gated stretch, star split
    pipeline/        Pass 1, TileScheduler, Pass 2, Stage 3/4 orchestration
    metrics/         the seven metrics of §2.1
    sim/             forward simulator (§9 Phase 2)
    bench/           benchmark harness, pre-registered metrics (Phase 7)
    cli.py           `meridian run | replay | simulate | bench | inspect`
  reference/
    meridian_engine.py   # Appendix B, verbatim, as a numerical oracle
  tests/
    unit/  l2_matched/  l2prime_stressed/  regression_vs_reference/
```

Every algorithm package ships the method **and its baseline** (e.g.
`coadd.scalar_weights` beside `coadd.zackay_ofek`), because the book's claims
are all relative to a baseline and the benchmark needs both.

**Dependencies:** numpy, scipy, astropy, (fitsio), numba for the tight loops
(GESD, Radon, IRLS), optional cupy. Gaia DR3 via a local, versioned catalogue
cache (astroquery to build it, never at run time; the pipeline must run offline
and reproducibly).

---

## 8. Compute backends

`meridian.core.backend` exposes `xp` (numpy or cupy) and an FFT shim. GPU is
optional and only used for Pass 2 tile FFTs and restoration. The scheduler adds
the separate VRAM budget from §8.3 (M · T_buf² · 8 bytes of complex64 per tile)
and batches frames when it is exceeded. CPU and GPU paths must agree to a
stated tolerance; a test enforces it.

---

## 9. Evidence and verification

This is what makes the codebase honest about what it can claim.

### 9.1 Evidence levels in code

```python
class EvidenceLevel(IntEnum):
    L0 = 0; L1 = 1; L2 = 2; L2P = 3; L3 = 4; L4 = 5; L5 = 6
```

- Each `Stage` implementation declares its level (initially copied from
  Table 8.1).
- A run's **output level is the minimum** across stages that touched the
  product, written to the FITS header (`MERIDEV = 'L2'`).
- Raising a stage's level requires a test in the matching tier (below) and a
  changelog entry. CI fails if a stage claims a level with no test at that tier.

### 9.2 Test tiers

| Tier | What it is | Example |
|---|---|---|
| unit | algebra and edge cases | PTC on Ex. 8.1 numbers; memory model on Ex. 8.4 |
| regression_vs_reference | each port reproduces `meridian_engine.py` | Table 9.1 numbers to stated tolerance |
| L2 matched | simulator draws from the method's own model, many seeds | proper coadd variance ≈ 1, lag-1 ≈ 0 over 20 seeds |
| L2′ stressed | simulator *violates* the model | rotated gradient 17° off-axis must be **flagged**; Hα with matrix colour must lose to diagonal |
| L3 real | real raws with injected sources | Phase 4+ |

L2′ tests check that the method **fails visibly**, not that it succeeds. They
are the code form of §9.1's "the size of the downside should decide."

### 9.3 Simulator (`meridian.sim`, Phase 2)

2-D forward model: scene (stars from a synthetic catalogue + extended
emission) → per-frame WCS with dither/rotation/field-rotation → spatially
varying Moffat PSF and seeing series → parallactic background (rotating,
static, cloud) → vignetting/PRNU → Poisson–Gaussian sensor with gain, read
noise, dark current, amp glow → cosmic rays, satellite trails → Bayer mosaic
→ FITS files with realistic headers. Every knob is a mismatch switch for L2′.
Ground truth is written alongside, so every metric of §2.1 is computable.

### 9.4 Benchmark harness (`meridian.bench`, Phase 7, designed now)

- Declarative suites (`bench/suites/*.toml`): dataset, injected-source recipe,
  metric definitions and aggregation, fixed **before** results exist.
- Adapters run external tools on identical inputs (Siril via `siril-cli`
  scripts, PixInsight via its scripting batch mode, GraXpert), each
  configuration file committed beside the results.
- Reports confidence intervals across fields and seeds; paired comparisons
  where possible (Ex. 9.2).
- **Built so far:** `meridian.bench.metrics` scores a run against the simulator's
  truth on the seven metrics of book §2.1, and `meridian.bench.suite` runs several
  versions of the pipeline on the same simulated sessions (A/B, three seeds).
  `meridian.bench.real` holds the checks that need no truth, for real sessions.
  The metrics are declared in `bench/METRICS.md`, and the plan they drove, with
  its reviews, is in `bench/PLAN.md`. External tools and injected sources in real
  frames are not built yet.

---

## 10. Build order

Aligned with Table 9.2 and the priorities in §9.2 (coaddition → background →
restoration; tone mapping and colour matrix wait).

| Milestone | Deliverable | Exit criterion | Phase |
|---|---|---|---|
| M0 | Repo skeleton, `contract`, `core`, provenance, FITS IO; Appendix B extracted into `reference/` | Round-trip a Record through FITS with all HDUs; `reference/` reproduces Table 9.1 | 1 |
| M1 | `sim` 2-D simulator + `metrics` | Generates a 50-frame session with ground truth; all 7 metrics computed on truth = 0 error | 2 |
| M2 | `calib`, `reject`, `coadd` on pre-registered (known-WCS) sim data | Proper coadd hits bound (L2), whiteness over 20 seeds; shared-dark variance excess reproduced (L2′) | 3 |
| M3 | `astrometry`, `psf`, `resample`, Pass 1 + TileScheduler + Pass 2 | End-to-end linear coadd from simulated raw FITS, tiles seamless within noise; memory under model; §12 workflow runs through `coadd_linear.fits` + `inspect` | 3/6 |
| M4 | `background` with gates + fallbacks | Matched: RMSE near floor; mismatched cases flagged or fall back as in Table 9.1 | 4 |
| M5 | `restore`, `denoise` with η and z_res FDR | Beats oracle-stopped RL over seeds and unseen scenes (paired CI); covariance-aware SURE bias < stated bound | 5 |
| M6 | `color`, `render`, Stage 4a/4b | Diagonal/matrix choice rule passes L2′; display master renders; full §12 workflow runs on simulated data | — |
| M7 | Real data: injected sources into public raws | First L3 claims, per stage | 6 |
| M8 | Benchmark run vs Siril/PixInsight | Pre-registered report | 7 |

M2 deliberately skips astrometry by giving the simulator's true WCS, so the
coadd engine (the book's top priority) is tested before the hardest
engineering subsystem exists.

---

## 11. CLI sketch

```
meridian run   ./session/ --out ./m42/ --eta 0.5 [--mem 8GiB] [--gpu] [--seed 1] [--coadd-only]
meridian replay ./m42/run.json            # recompute and diff against archived products
meridian inspect ./m42/science.fits       # print evidence level, gates fired, fallbacks, η certification
meridian simulate --recipe sims/rotating_gradient.toml --out ./sim01/
meridian bench  bench/suites/point_sources.toml
```

`inspect` is the user-facing form of the book's honesty: it says which
fallbacks fired, which tiles exceeded 12 % rejection, whether the background
static component is unanchored, and above which η fine detail isn't certified.

---

## 12. User workflow (target experience)

This is what using a working MERIDIAN should look like. It is the acceptance
script for M3 (linear products) and M6 (full products): a first-time user
should be able to follow it with no settings beyond η.

### 12.1 Capture so the pipeline can do its job

| Practice | What MERIDIAN uses it for | Ref |
|---|---|---|
| Dither every 1–2 frames | outlier rejection; required for Bayer-lattice drizzle on OSC | §3.3, §8.2 |
| Long session, ideally across the meridian | parallactic rotation separates sky-fixed signal from horizon-fixed gradients; a meridian flip helps anchor static components | §4.2–4.3, Open Problem 4 |
| ≥ 2 flats + ≥ 2 biases at identical settings | PTC measurement of g and σrd | Eq. 8.2 |
| Darks and flats as usual | calibration and common-mode variance bookkeeping | §1.2 |

### 12.2 Run

```
m42_2026-12-07/
  *.fits          # lights, darks, flats, biases; unsorted is fine

meridian run ./m42_2026-12-07/ --out ./m42/ --eta 0.3,0.5,0.8
```

η is the only decision. Several values cost little because restoration
iterates are checkpoints (§6.4).

### 12.3 Read the report before the image

`meridian inspect ./m42/science.fits` should print, in plain language:

```
Evidence level: L2
Frames: 212 in, 7 rejected (failed plate solve: clouds 23:40–23:55)
Gain 0.82 e-/ADU, read noise 1.6 e-  (measured from flats; header said 1.0, ignored)
Background: parallactic model ACCEPTED (condition OK, χ²td 1.03)
  ⚠ static sky-fixed gradient undetectable: no meridian flip in this session
Tiles: 3 of 480 exceeded 12% rejection (satellite cluster, NE corner)
Colour: diagonal calibration (emission nebula detected; matrix not used)
Restoration: η=0.3, 0.5 pass residual test; η=0.8 fine detail NOT CERTIFIED
```

What the user does with it:

- **Fallback fired**: inspect that product more closely.
- **Static-gradient warning**: add a meridian flip next session, or compare
  against survey imaging.
- **η not certified**: treat detail at that setting as possibly invented.

Every line maps to a `LedgerEntry` or `GateDecision` (§4.4, §5.2); `inspect`
adds no information of its own, it only renders the ledger.

### 12.4 Outputs

| File | Use |
|---|---|
| `coadd_linear.fits` | measurement: photometry, LSB flux; unrestored, unstretched, full noise model |
| `science_eta<η>.fits` | restored, colour-calibrated linear cube; for further processing in other tools |
| `display_eta<η>.tif` | 16-bit stretched, star-separated display master |
| `run.json` | full provenance |

Cropping, framing and artistic grading stay in the user's editor. MERIDIAN aims
to give a documented, physically faithful starting point, not to replace taste.

### 12.5 Later

- `meridian replay ./m42/run.json` recomputes and diffs (after an upgrade, or
  to verify a shared result).
- Adding nights: drop more frames in the folder and rerun. Nothing is cached
  (§8.2), so the stack is rebuilt from raw.

---

## 13. Open decisions

1. **Language for hot loops.** Numba keeps one language; Rust (PyO3) gives
   better control of memory in Pass 2. Proposal: numba until M3 profiling shows
   a need.
2. **Mosaic container.** FITS only vs FITS + Zarr from the start. Proposal:
   FITS for products under ~4 GiB, Zarr for the Pass 2 accumulator.
3. **Gaia catalogue scope.** Full DR3 cache is large; proposal is per-field
   cone extracts cached by HEALPix cell.
4. **Static-background anchor** (Open Problem 4). v1 flags it; a survey-anchor
   option (e.g. external photometry) is a candidate for after M4.
5. **Tile seams with varying weights.** Measured in v1, unsolved.
6. **Restoration uncertainty products** (Open Problem 2). The `Record` has room
   for an `UNCERT` HDU; nothing fills it in v1.

## 14. Implementation notes: where real data changed the design

These are the departures from the book's paper design that real sessions
(an OSC M76 run of 167 frames × 60 s, and a mono M51 run in L, R, G, B and Ha
with PixInsight masters) and the truth-checked simulator forced. Each one is
recorded in the provenance ledger as an implementation version.

- **Per-pixel noise** comes from the image minus the mean of each pixel's 8
  neighbours, not from residuals of a block background. Nebulae and star
  wings had inflated the old estimate by 30%, and every variance plane
  downstream with it.
- **Source shot noise** in VAR counts only signal above the frame's sky
  pedestal. Counting the sky twice had doubled VAR. Sky-plus-read noise is
  scaled by 1/flat per pixel.
- **The null coadd** gives frames alternating signs in order of weight, so
  that the signed weights cancel. With free random signs, nebulae leaked
  into the whiteness test. Source pixels are excluded from the test.
- **Rejection** adds a 3% term proportional to signal. Seeing and
  registration differences in bright galaxy cores are not outliers, and
  without the term they cut coverage below 50% there. Coverage is now
  geometric: all finite samples count, rejected or not.
- **Saturated cores**, and pixels masked in every frame, are filled with
  the saturated maximum or the masked-sample mean and flagged `SATURATED`
  or `LOW_CONFIDENCE`. Without the fill they rendered as black holes.
- **The stack surface** is always chosen by GCV up to degree 4. Both
  per-frame models fit only differences between frames, so a gradient
  shared by all frames reaches the stack whichever model the gate accepts.
- **The background fit** masks blocks holding sources (galaxies, nebulae)
  before fitting.
- **Masters stored as floats normalized to [0, 1]** are rescaled to ADU.
  A master dark whose median is below the bias level is taken as already
  bias-subtracted.
- **Gain**: a filter without enough frames to measure its own borrows the
  median gain of the camera's other filters.
- **Flux reference**: frames whose FWHM is implausibly small are not
  eligible. If the reference fails a gate, the scales are re-based on
  another frame. Star lists are matched in the global reference grid.
- **Restoration** follows §5.3–5.4 and §8.2 as written. An earlier full-residual FISTA, run with a
  Moffat-model PSF, ringed around every bright star on a real OSC session (M1, 220 × 120 s), so it was
  replaced:
  - **PSF**: an empirical eigen-PSF built from isolated, unsaturated star stamps on the coadd
    luminance (§5.2). Each stamp is normalized within 12 px. Wings are an SNR²-weighted profile
    with a power-law tail beyond 15 px and a circular taper. The kernel is projected onto
    non-negative, unit-sum values. The number of modes is chosen on held-out stars, and the held-out
    residual is reported. The Moffat model's wings were half the measured ones at 8–12 px.
  - **Stars first**: stars are fitted as point sources with that PSF before deconvolution, as §5.3
    prescribes ("protecting such troughs…"). The extended image (data minus stars) is what gets
    restored. Even with the exact PSF, the multiplicative iteration otherwise digs troughs: a
    200 ke⁻ star on a 280 e⁻ nebula left 14 e⁻.
  - **Iteration**: Eq. (5.8) carried over to the Gaussian data term. It is ISRA-type, with the
    residual filtered to its coarse plane plus significant coefficients (k = 3.5, dilated by 1 px)
    and a flat start. The pedestal c = 5σ is kept inside the forward model, so positivity acts on
    S + c (method Qb). The book's c = σ²/a_eff is about 2000σ on a deep stack, where the iteration
    barely moves. With S ≥ 0 instead, noisy sky came out biased by +0.25σ.
  - **η as a resolution gain**: the delivered image is S convolved with T_η, the PSF shrunk by
    g(η) = 1 + η (the 1–2 range of Fig. 5.3). g is capped so the output FWHM stays ≥ 2 px. Stars
    are drawn as a_s·T_η, because a point source restored alone collapses to one pixel within a
    few dozen iterations.
  - **Interpolated pixels**: where a star's model exceeds σ/0.03 (a 3% PSF error would exceed the
    noise), and in saturated cores, the extended image is interpolated rather than restored. Those
    pixels are flagged LOW_CONFIDENCE.
  - **Saturated stars** are kept as observed wherever their model exceeds 3σ (§7.3: separate
    treatment of saturated cores). Their halos differ from the PSF by tens of per cent.
- **Colour (Stage 4a/4b)**: each star gets one colour, from aperture photometry on the calibrated
  linear coadd (an annulus for saturated stars). Extended emission takes a smooth chroma map of the
  denoised colour coadds, with the fitted stars removed. Both are scaled by the restored luminance.
  Reading colour pixel by pixel had fringed every OSC star with the channels' different PSFs.
  Star cores blend toward white above 95% display luminance (§7.3).
- **Star/nebula split for display** (Eq. 7.10) is the restoration's own star layer, with
  P_rest = T_η. A separate Moffat refit on the restored image used to cut holes into the nebula.
- **White points (§7.2–7.3)**: with the star split, the nebula layer is normalized to its own white
  point. That is the 99.95th percentile of the nebula layer, floored at 150 σ_bg. Stars keep the
  99.98th-percentile luminance white. The book leaves the white point to judgment, and §7.3
  says the split is there so faint nebulae can be stretched without bloating stars. On M1 a single
  star-core white (1810 σ_bg) left the nebula mid-curve, grey and dim, next to PixInsight and Siril
  renderings of the same data. The floor sets the nebula white on M1 (150 σ_bg). Both values are
  recorded in the stage4b ledger entry.
- **Clip-filled pixels are SATURATED (Pass 2)**: a pixel with no unclipped sample is filled with the
  brightest clipped sample, a lower bound. It is now flagged SATURATED, not LOW_CONFIDENCE, so
  Stage 3 measures the star's colour in an annulus and renders the core white. Its value is the clip
  level times each colour's gain, so on M1 these cores read R:G:B ≈ 0.83:1:1.8 and gave bright
  stars a blue-magenta rim. Stage 3 applies the same rule to older coadds: a filled patch touching
  a saturated core counts as saturated. Dropping a clipping frame over the whole core, in every
  colour, was tried first. It did not change the colour and left speckled halos (too few samples
  per colour).
- **Saturated cores in the display**: they are blended to white with a soft edge (Gaussian, 0.35 FWHM),
  not painted with a hard step. In the kept-as-observed halos, pixels below 30 σ are blended toward a
  copy smoothed over 0.5 FWHM. Otherwise their raw per-pixel noise shows as a speckled ring where the
  restored, regularized image takes over.
- **Star colour in the chroma map (Stage 4a)**: where a star exceeds the noise, the extended image's
  colour is blended toward the star's own colour (weight P²/(P² + σ²)). The channels' PSFs differ
  (M1: FWHM R 7.05, G 7.23, B 7.53 px), so a single-PSF star model leaves rings of opposite sign
  in R and B. Those rendered as coloured fringes and crescents on bright stars.
- **EDGE** is geometric: few frames cover the pixel. A pixel the frames cover but whose samples
  were mostly masked (next to saturated cores) is LOW_CONFIDENCE. Flagging those as EDGE made
  Stage 3 treat them as empty, which drew a black ring around every bright star.
- **OSC: Bayer-lattice drizzle** (§8.2) is the default. The output is on the sensor's
  native grid. Each output pixel takes, from each frame, the photosite whose area contains it
  (point kernel, the pfrac → 0 limit). No photosite is shared, so per-frame noise stays white.
  Pass 1 still works on 2×2 superpixels, and registration, PSF and background are mapped to the
  native grid.
  - **Coverage check**: Pass 2 first checks that each colour reaches each output pixel in
    ≥ 5 frames on ≥ 99% of the field, and that no colour is locked to pixel parity (median share
    ≥ 0.5 of an even dither). Otherwise it falls back to **2×2 superpixels at half resolution**,
    not the VNG demosaicking §6.3 names. Superpixels add no covariance, and VNG is not built.
    `--superpixel` forces the fallback.
  - **Combination**: the sparse streams are combined in the pixel domain, as an
    inverse-variance weighted mean of each pixel's valid samples (Zackay–Ofek's equal-PSF limit).
    Zackay–Ofek needs complete frames with independent noise. A sparse stream whose gaps hold the
    common substituted location is neither. On a simulated session its Fourier combination gave
    z std 0.64 and lag-1 0.19, against 0.93 and 0.00 for the pixel-domain mean.
  - **Null coadd**: signs are paired within each pixel's own valid samples, because adjacent
    pixels get complementary subsets of frames.
  - **Gaps**: a pixel left without a colour is interpolated from its neighbours and flagged
    LOW_CONFIDENCE.
  - **Stage 3 radii**: the pixel radii (stamp size, normalization and tail radii, interpolation
    widths, block halo, starlet depth) scale with the measured FWHM above 3.4 px.
- **SURE**: the threshold search compared normalized with unnormalized risk, so τ stayed 0 on any
  real image and chroma denoising did nothing. Fixed and covered by a test.
- **The residual test** checks the background, where invented structure
  would show up. Under-fitting around sources is reported separately: at a
  given η that is missing detail, not invented detail. It allows a 3%
  PSF-model error and excludes a PSF-radius border. The finest wavelet
  scale is thresholded at 4σ.
- **The display** crops to the fully covered area (the crop is recorded)
  and renders fully saturated cores white.
- **Stack surface, emission-masked (Stage 2)**: book §4.1. The polynomial is fitted on 32-px block
  medians outside the extended emission found at 16 and 32 px scales on the previous fit's
  residual. Never more than 35% of the field is masked. The mask is one for all channels, found on
  their inverse-variance weighted residual: per-channel masks each caught their own noise, and the
  channels' backgrounds then differed (bench, osc: flatness +0.03–0.05σ, η −0.05 to −0.09). On M1 the
  mask halves the moat around the nebula (−12σ to −6σ); on the simulator it costs about +0.01σ of
  flatness, and η about 0.03, within the seed scatter. The degree is at most 2 after an accepted
  parallactic model, whose leftover is an error in the mean slope and curvature (Eq. 4.3), and at
  most 4 otherwise. The constant is re-anchored from the low quantiles of the star- and
  emission-free residual, μ = 2·q(15.87%) − q(2.28%). This is book §4.2's noise-corrected low
  quantile with σ read from the 16th percentile instead of second differences, which faint stars
  inflate (the anchor then over-corrects by about 0.06σ). Bench: blank sky went from −0.14…−0.21σ
  to within ±0.07σ, and faint-nebula flux from −4…−11% to about ±2%.
- **VAR calibration (Stage 2)**: the per-frame noise is measured on frames full of faint stars and
  comes out high, so VAR overstated the blank-sky noise by 5–11%. Each channel's VAR is scaled by
  the measured/predicted noise of the emission- and star-free sky (lower-tail spread of z), when that
  ratio is within [0.8, 1.25]; otherwise VAR is kept and the run warns. The null coadd cannot do this
  on drizzled data: there it reads ≈1.0 while the true ratio is ≈0.91.
- **Chroma without a neutral prior (Stage 4a)**: book §7.3. The extended emission's colour ratio is
  measured on Gaussian-smoothed planes. Each pixel uses the finest of five scales (1.5–24 px) at
  which the smoothed luminance reaches SNR 15 (colour noise ≈ √3/SNR ≈ 10%; at SNR 5 faint stars
  were speckled red and green on M1), and the ratio goes to neutral only where even the widest
  scale has SNR < 3. The former (c + 2σ)/(L + 2σ) took about 25% of R out of a faint red
  nebula in the science planes, which made M1 look grey.
- **Pass 2 memory**: rejection runs on blocks of 8192 pixels in float32, with a sort-based median.
  The scheduler admits tiles by a model measured on this implementation (`pass2_tile_bytes`:
  20 B per frame-pixel + 10 B per frame-channel-pixel + 24 MiB per tile), not by the book's 10 B
  frame-stack count. That count left the real peak 3–6× above the budget. The book's function is
  kept for Exercise 8.4.
- **Empirical PSF, common sky offset (Stage 3)**: the stamps assumed the stack's zero is exact. A
  residual level of a fraction of σ, summed over a 71×71 stamp, became PSF wing: on M1, +0.1σ moved
  1.5% of the encircled energy outside 16 px. The restoration then over-sharpened and drew dark rings
  round bright stars, and their depth depended on the sky level. One offset, the median outer-ring
  level over all PSF stars, is now removed before the stamps are cut (`stamp_sky_offset` in the
  ledger). On M1 the share of bright stars with a ring deeper than 5σ went from 3.5% (before this
  work) to 2.1%, and the median ring depth from −0.38σ to −0.01σ (`bench/results/m1_real.json`).
- **Not adopted**: flux scales from 2.5-FWHM apertures with local annuli. Their effect on the
  point-source SNR efficiency was within the benchmark's ±5% precision, with mixed signs across seeds.
