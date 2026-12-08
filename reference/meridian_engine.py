#!/usr/bin/env python3
"""
meridian_engine.py -- numerical reference and stress-test suite for
  "Autonomous Deep-Space Astroprocessing:
   From Photon Physics and Inverse Problems toward an
   Uncertainty-Tracked Pipeline" (revised edition)
Small 1D and compact-2D experiments that regenerate every simulated number,
table entry and figure curve in the book, including the stress tests of the
revised edition. This is NOT the pipeline of Chapter 8: it reads no FITS
files, solves no astrometry and performs no tiled 2D coaddition.
Uses only the Python 3 standard library (math, cmath, random, os,
statistics), so the results can be reproduced without external packages.
"""
import cmath
import math
import os
import random
import statistics
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)
def write_dat(filename, headers, rows):
    path = os.path.join(DATA_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(" ".join(headers) + "\n")
        for row in rows:
            f.write(" ".join(f"{val:.6g}" for val in row) + "\n")
    return path
# ---------------------------------------------------------------------------
# Linear Algebra, Wavelets & FFT Utilities (Pure Python 3 stdlib)
# ---------------------------------------------------------------------------
def solve_linear_system(A, b):
    """Gaussian elimination with partial pivoting for dense small systems."""
    n = len(b)
    M = [list(map(float, A[i])) + [float(b[i])] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-15:
            raise ValueError("Singular matrix encountered in solve_linear_system")
        M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= diag
        for r in range(n):
            if r != col:
                factor = M[r][col]
                if factor != 0.0:
                    for j in range(col, n + 1):
                        M[r][j] -= factor * M[col][j]
    return [M[i][n] for i in range(n)]
def fft1d(x, inverse=False):
    """Cooley-Tukey radix-2 FFT (len(x) must be a power of 2)."""
    n = len(x)
    if n == 1:
        return [complex(x[0])]
    even = fft1d(x[0::2], inverse=inverse)
    odd = fft1d(x[1::2], inverse=inverse)
    sign = 2.0 * math.pi / n if inverse else -2.0 * math.pi / n
    out = [0j] * n
    for k in range(n // 2):
        w = cmath.exp(1j * sign * k) * odd[k]
        out[k] = even[k] + w
        out[k + n // 2] = even[k] - w
    if inverse:
        return [v / 2.0 for v in out]
    return out
def convolve_circular_1d(signal, kernel):
    """Exact circular 1D convolution via radix-2 FFT."""
    n = len(signal)
    fs = fft1d(signal, inverse=False)
    fk = fft1d(kernel, inverse=False)
    prod = [fs[i] * fk[i] for i in range(n)]
    return [v.real for v in fft1d(prod, inverse=True)]
def correlate_circular_1d(signal, kernel):
    """Circular correlation (adjoint of circular convolution)."""
    n = len(signal)
    rev_k = [kernel[(-i) % n] for i in range(n)]
    return convolve_circular_1d(signal, rev_k)
def haar_dwt(vec, levels=4):
    """Orthonormal multi-level Haar discrete wavelet transform."""
    c = list(vec)
    details = []
    s2 = math.sqrt(2.0)
    for _ in range(levels):
        half = len(c) // 2
        nxt = [(c[2 * i] + c[2 * i + 1]) / s2 for i in range(half)]
        det = [(c[2 * i] - c[2 * i + 1]) / s2 for i in range(half)]
        details.append(det)
        c = nxt
    return c, details
def b3_starlet_1d(vec, levels=3):
    """1D isotropic undecimated B3-spline (a trous / starlet) transform."""
    n = len(vec)
    h = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0]
    c = list(vec)
    planes = []
    for j in range(levels):
        step = 1 << j
        c_next = [0.0] * n
        for i in range(n):
            acc = 0.0
            for m, hm in enumerate(h):
                acc += hm * c[(i + (m - 2) * step) % n]
            c_next[i] = acc
        planes.append([c[i] - c_next[i] for i in range(n)])
        c = c_next
    return c, planes
def bessel_j0(x):
    """Zeroth-order Bessel function J_0(x) accurate to about 1e-8 for x >= 0."""
    ax = abs(x)
    if ax <= 16.0:
        term = 1.0
        s = 1.0
        x2_4 = -0.25 * ax * ax
        for k in range(1, 60):
            term *= x2_4 / (k * k)
            s += term
            if abs(term) < 1e-15 * abs(s):
                break
        return s
    z = 8.0 / ax
    z2 = z * z
    p0 = 1.0 + z2 * (-0.1098628627e-2 + z2 * (0.2734510407e-4
         + z2 * (-0.2073370639e-5 + z2 * 0.2093887211e-6)))
    q0 = z * (-0.1562499995e-1 + z2 * (0.1430488765e-3
         + z2 * (-0.6911147651e-5 + z2 * (0.7621095161e-6 - z2 * 0.934945152e-7))))
    theta = ax - 0.7853981633974483 # pi/4
    return math.sqrt(2.0 / (math.pi * ax)) * (p0 * math.cos(theta) - q0 * math.sin(theta))
def bessel_j1(x):
    """First-order Bessel function J_1(x) accurate to about 1e-8 for x >= 0."""
    ax = abs(x)
    if ax < 1e-12:
        return 0.5 * x
    if ax <= 18.0:
        term = 0.5 * x
        s = term
        x2_4 = -0.25 * x * x
        for k in range(1, 65):
            term *= x2_4 / (k * (k + 1))
            s += term
            if abs(term) < 1e-15 * abs(s):
                break
        return s
    z = 8.0 / ax
    z2 = z * z
    p1 = 1.0 + z2 * (0.183105e-2 + z2 * (-0.3516396496e-4
         + z2 * (0.2457520174e-5 + z2 * (-0.240337019e-6))))
    q1 = z * (0.04687499995 + z2 * (-0.2002690873e-3
         + z2 * (0.8449199096e-5 + z2 * (-0.88228987e-6 + z2 * 0.105787412e-6))))
    theta = ax - 2.356194490192345 # 3*pi/4
    val = math.sqrt(2.0 / (math.pi * ax)) * (p1 * math.cos(theta) - q1 * math.sin(theta))
    return val if x >= 0 else -val
def sample_poisson(lam, rng):
    """Exact Poisson sampler via additive chunking of Knuth steps (exact for all lam)."""
    if lam <= 0.0:
        return 0
    total = 0
    rem = lam
    while rem > 0.0:
        chunk = min(rem, 30.0)
        L = math.exp(-chunk)
        k = 0
        p = 1.0
        while p > L:
            k += 1
            p *= rng.random()
        total += k - 1
        rem -= chunk
    return total
# ---------------------------------------------------------------------------
# Chapter 1: Sensor Physics, Photon Noise Budget, and PSF Profiles
# ---------------------------------------------------------------------------
def moffat_alpha(fwhm, beta):
    """Scale radius r_M for a Moffat profile of given FWHM and beta."""
    return fwhm / (2.0 * math.sqrt(2.0 ** (1.0 / beta) - 1.0))
def moffat_2d(r, fwhm, beta):
    """Normalized 2D Moffat PSF: integral_0^inf 2*pi*r*P(r) dr = 1."""
    rM = moffat_alpha(fwhm, beta)
    return ((beta - 1.0) / (math.pi * rM * rM)) * (1.0 + (r / rM) ** 2) ** (-beta)
def gaussian_2d(r, fwhm):
    """Normalized 2D Gaussian PSF of given FWHM."""
    sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    return (1.0 / (2.0 * math.pi * sigma * sigma)) * math.exp(-0.5 * (r / sigma) **2)
def airy_2d(r_arcsec, D_m=0.100, lam_m=550e-9):
    """Peak-normalized Airy disk profile at radius r_arcsec."""
    theta_rad = r_arcsec * (math.pi / (180.0 * 3600.0))
    u = math.pi * D_m * theta_rad / lam_m
    if abs(u) < 1e-12:
        return 1.0
    val = 2.0 * bessel_j1(u) / u
    return val * val
def run_chapter1():
    """Generate Ch. 1 PSF profile data and verify sensor photon budget."""
    fwhm = 2.5
    p0_g = gaussian_2d(0.0, fwhm)
    p0_m4 = moffat_2d(0.0, fwhm, 4.0)
    p0_m25 = moffat_2d(0.0, fwhm, 2.5)
    rows = []
    for i in range(201):
        r = 8.0 * i / 200.0
        g_norm = gaussian_2d(r, fwhm) / p0_g
        m4_norm = moffat_2d(r, fwhm, 4.0) / p0_m4
        m25_norm = moffat_2d(r, fwhm, 2.5) / p0_m25
        airy_norm = airy_2d(r, D_m=0.100, lam_m=550e-9)
        rows.append((
            r, g_norm, m4_norm, m25_norm, airy_norm,
            math.log10(max(g_norm, 1e-6)),
            math.log10(max(m4_norm, 1e-6)),
            math.log10(max(m25_norm, 1e-6)),
            math.log10(max(airy_norm, 1e-6)),
        ))
    write_dat(
        "ch1_psf_profiles.dat",
        ["r_arcsec", "gauss", "moffat4", "moffat25", "airy",
         "log_gauss", "log_m4", "log_m25", "log_airy"],
        rows,
    )
    D_m = 0.100
    f_m = 0.500
    pix_m = 3.76e-6
    plate_scale = (pix_m / f_m) * (180.0 * 3600.0 / math.pi)
    airy_first_null = 1.21967 * (550e-9 / D_m) * (180.0 * 3600.0 / math.pi)
    # Exact half-max root of (2 J_1(u) / u)^2 = 0.5 is u = 1.61634 -> 2u/pi = 1.02899
    airy_fwhm = 1.02899 * (550e-9 / D_m) * (180.0 * 3600.0 / math.pi)
    R_sky = 0.25
    sigma_rd = 1.5
    t_swamp_10 = 10.0 * sigma_rd**2 / R_sky
    t_5pct = sigma_rd**2 / (0.1025 * R_sky)
    r_test = 2.0 * fwhm
    ee_g = 1.0 - math.exp(-4.0 * math.log(2.0) * (r_test / fwhm) ** 2)
    rM_25 = moffat_alpha(fwhm, 2.5)
    ee_m25 = 1.0 - (1.0 + (r_test / rM_25) ** 2) ** (1.0 - 2.5)
    rM_40 = moffat_alpha(fwhm, 4.0)
    ee_m40 = 1.0 - (1.0 + (r_test / rM_40) ** 2) ** (1.0 - 4.0)
    sigma_g = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    neff_g = 4.0 * math.pi * sigma_g**2
    neff_m25 = math.pi * rM_25**2 * (2.0 * 2.5 - 1.0) / ((2.5 - 1.0) ** 2)
    neff_m40 = math.pi * rM_40**2 * (2.0 * 4.0 - 1.0) / ((4.0 - 1.0) ** 2)
    return {
        "plate_scale": plate_scale,
        "airy_first_null": airy_first_null,
        "airy_fwhm": airy_fwhm,
        "t_swamp_10": t_swamp_10,
        "t_5pct": t_5pct,
        "wing_m25_pct": 100.0 * (1.0 - ee_m25),
        "wing_m40_pct": 100.0 * (1.0 - ee_m40),
        "wing_g_pct": 100.0 * (1.0 - ee_g),
        "neff_g": neff_g,
        "neff_m25": neff_m25,
        "neff_m40": neff_m40,
        "rM_25": rM_25,
        "rM_40": rM_40,
    }
# ---------------------------------------------------------------------------
# Chapter 2 & 3: CRLB Stacking, Proper Coaddition, GESD & Robust IRLS
# ---------------------------------------------------------------------------
def gaussian_otf_1d(k, fwhm):
    """Fourier transform of normalized Gaussian PSF: exp(-2*pi^2*sigma^2*k^2)."""
    sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    return math.exp(-2.0 * (math.pi * sigma * k) ** 2)
def snr_2d_stack_for_weights(weights, fluxes, sigmas, fwhms):
    """Exact matched-filter SNR^2 for a 2D weighted stack via radial Fourier Simpson rule."""
    k_max = 3.0
    n_steps = 600
    dk = k_max / n_steps
    total = 0.0
    for i in range(n_steps + 1):
        k = i * dk
        coeff = 1.0 if (i == 0 or i == n_steps) else (4.0 if i % 2 == 1 else 2.0)
        p_eff = 0.0
        v_eff = 0.0
        for w, F, sig, fw in zip(weights, fluxes, sigmas, fwhms):
            p_eff += w * F * gaussian_otf_1d(k, fw)
            v_eff += (w * sig) ** 2
        total += coeff * (2.0 * math.pi * k * (p_eff * p_eff) / v_eff)
    return total * dk / 3.0
def exact_hankel_fwhm(mtf_fn):
    """
    Compute the exact 2D spatial FWHM of a circularly symmetric PSF from its
    radial MTF P_hat(k) via inverse Hankel transform:
      P(r) = int_0^inf 2*pi*k * P_hat(k) * J_0(2*pi*k*r) dk.
    """
    k_max = 2.0
    n_steps = 240
    dk = k_max / n_steps
    def psf_at_r(r):
        tot = 0.0
        for i in range(n_steps + 1):
            k = i * dk
            coeff = 1.0 if (i == 0 or i == n_steps) else (4.0 if i % 2 == 1 else 2.0)
            tot += coeff * (2.0 * math.pi * k * mtf_fn(k) * bessel_j0(2.0 * math.pi *k * r))
        return tot * dk / 3.0
    p0 = psf_at_r(0.0)
    lo, hi = 0.0, 3.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if psf_at_r(mid) > 0.5 * p0:
            lo = mid
        else:
            hi = mid
    return 2.0 * 0.5 * (lo + hi)
def t_quantile_approx(p, df):
    """
    Cornish-Fisher approximation for upper-tail Student-t critical value t_{p, df}
    (accurate to <0.002 for df >= 11 in GESD, and within 0.3% down to df = 4 in student_ci95).
    """
    # Inverse standard normal: Abramowitz & Stegun 26.2.23 rational approximation
    a = math.sqrt(-2.0 * math.log(1.0 - p))
    z = a - (2.515517 + 0.802853 * a + 0.010328 * a * a) / (
        1.0 + 1.432788 * a + 0.189269 * a * a + 0.001308 * a * a * a
    )
    g1 = (z**3 + z) / 4.0
    g2 = (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / 96.0
    g3 = (3.0 * z**7 + 19.0 * z**5 + 17.0 * z**3 - 15.0 * z) / 384.0
    return z + g1 / df + g2 / (df**2) + g3 / (df**3)
def gesd_mean(vals, max_outliers=8, alpha=0.05):
    """Rosner's (1983) Generalized Extreme Studentized Deviate (GESD) test mean."""
    cur = list(vals)
    n = len(cur)
    r_max = min(max_outliers, n - 3)
    R_stats = []
    lambdas = []
    removed_indices_order = []
    work = list(enumerate(cur))
    for i in range(1, r_max + 1):
        m_cur = len(work)
        mean_v = sum(v for _, v in work) / m_cur
        sd_v = math.sqrt(sum((v - mean_v) ** 2 for _, v in work) / (m_cur - 1))
        if sd_v < 1e-12:
            break
        worst_pos = max(range(m_cur), key=lambda idx: abs(work[idx][1] - mean_v))
        R_i = abs(work[worst_pos][1] - mean_v) / sd_v
        p_crit = 1.0 - alpha / (2.0 * (n - i + 1))
        df = n - i - 1
        t_val = t_quantile_approx(p_crit, df)
        lam_i = ((n - i) * t_val) / math.sqrt((n - i - 1 + t_val * t_val) * (n - i +1))
        R_stats.append(R_i)
        lambdas.append(lam_i)
        removed_indices_order.append(work[worst_pos][0])
        work.pop(worst_pos)
    # Largest i such that R_i > lambda_i
    k_reject = 0
    for i in range(len(R_stats)):
        if R_stats[i] > lambdas[i]:
            k_reject = i + 1
    rejected = set(removed_indices_order[:k_reject])
    kept = [cur[idx] for idx in range(n) if idx not in rejected]
    return sum(kept) / len(kept)
def homogenized_snr2(fluxes, sigmas, s_list):
    """
    Point-source SNR^2 (unit flux) of a PSF-homogenized stack of Gaussian-PSF
    frames. Frame m is blurred in software by a Gaussian of variance
    s_max^2 - s_m^2, which also colours its noise (PSD sigma_m^2 |K_m|^2). The
    blurred frames are summed with inverse-variance weights w_m = F_m / sigma_m^2
    and matched-filtered with the common PSF of width s_max.
    """
    s_max = max(s_list)
    w = [F / (sig * sig) for F, sig in zip(fluxes, sigmas)]
    signal = sum(wm * F for wm, F in zip(w, fluxes)) / (4.0 * math.pi * s_max *s_max)
    noise = sum(
        wm * wm * sig * sig / (4.0 * math.pi * (2.0 * s_max * s_max - sm * sm))
        for wm, sig, sm in zip(w, sigmas, s_list)
    )
    return signal * signal / noise
def run_chapter2_and_3():
    """Generate Ch. 2 CRLB stacking curves and Ch. 3 proper coadd + GESD/IRLS data."""
    M = 10
    rows_ch2 = []
    for idx in range(101):
        rho = 1.0 + 2.0 * idx / 100.0
        fwhms = [1.8 * (1.0 + (rho - 1.0) * (m / (M - 1))) for m in range(M)]
        sigmas = [1.0 + 0.6 * (m / (M - 1)) for m in range(M)]
        fluxes = [1.0 - 0.25 * (m / (M - 1)) for m in range(M)]
        snr2_crlb = sum(
            (F * F) / (4.0 * math.pi * sig * sig * (fw / (2.0 * math.sqrt(2.0 * math.log(2.0)))) ** 2)
            for F, sig, fw in zip(fluxes, sigmas, fwhms)
        )
        # True equal weights w_m = 1 on raw exposures (Eq. 2.2)
        w_arith = [1.0] * M
        w_ivar = [F / (sig * sig) for F, sig in zip(fluxes, sigmas)]
        w_psf = [F / (sig * sig * fw * fw) for F, sig, fw in zip(fluxes, sigmas, fwhms)]
        s_max = max(fwhms) / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        s_all = [fw / (2.0 * math.sqrt(2.0 * math.log(2.0))) for fw in fwhms]
        snr2_homog = homogenized_snr2(fluxes, sigmas, s_all)
        snr_crlb = math.sqrt(snr2_crlb)
        rows_ch2.append((
            rho,
            math.sqrt(snr_2d_stack_for_weights(w_arith, fluxes, sigmas, fwhms)) /snr_crlb,
            math.sqrt(snr_2d_stack_for_weights(w_ivar, fluxes, sigmas, fwhms)) /snr_crlb,
            math.sqrt(snr_2d_stack_for_weights(w_psf, fluxes, sigmas, fwhms)) /snr_crlb,
            math.sqrt(snr2_homog) / snr_crlb,
            1.0,
        ))
    write_dat(
        "ch2_crlb_stacking.dat",
        ["rho", "eff_arith", "eff_ivar", "eff_psf_scalar", "eff_homog", "eff_proper"],
        rows_ch2,
    )
    fwhms_ex = [1.8 + 2.4 * (m / 9.0) for m in range(10)]
    sigmas_ex = [1.0 + 0.8 * (m / 9.0) for m in range(10)]
    fluxes_ex = [1.0 - 0.25 * (m / 9.0) for m in range(10)]
    snr2_crlb_ex = sum(
        (F * F) / (4.0 * math.pi * sig * sig * (fw / (2.0 * math.sqrt(2.0 * math.log(2.0)))) ** 2)
        for F, sig, fw in zip(fluxes_ex, sigmas_ex, fwhms_ex)
    )
    w_arith_ex = [1.0] * 10
    w_ivar_ex = [F / (sig * sig) for F, sig in zip(fluxes_ex, sigmas_ex)]
    w_psf_ex = [F / (sig * sig * fw * fw) for F, sig, fw in zip(fluxes_ex, sigmas_ex, fwhms_ex)]
    snr2_arith_ex = snr_2d_stack_for_weights(w_arith_ex, fluxes_ex, sigmas_ex, fwhms_ex)
    snr2_ivar_ex = snr_2d_stack_for_weights(w_ivar_ex, fluxes_ex, sigmas_ex, fwhms_ex)
    snr2_psf_ex = snr_2d_stack_for_weights(w_psf_ex, fluxes_ex, sigmas_ex, fwhms_ex)
    F_R = math.sqrt(sum((F / sig) ** 2 for F, sig in zip(fluxes_ex, sigmas_ex)))
    denom_arith0 = sum(w * F for w, F in zip(w_arith_ex, fluxes_ex))
    denom_ivar0 = sum(w * F for w, F in zip(w_ivar_ex, fluxes_ex))
    denom_psf0 = sum(w * F for w, F in zip(w_psf_ex, fluxes_ex))
    def mtf_proper_fn(k):
        p_vals = [gaussian_otf_1d(k, fw) for fw in fwhms_ex]
        return math.sqrt(sum((F * F / (sig * sig)) * (p * p) for F, sig, p in zip(fluxes_ex, sigmas_ex, p_vals))) / F_R
    def mtf_linear_fn(weights, denom0):
        def fn(k):
            return sum(w * F * gaussian_otf_1d(k, fw) for w, F, fw in zip(weights, fluxes_ex, fwhms_ex)) / denom0
        return fn
    mtf_psf_fn = mtf_linear_fn(w_psf_ex, denom_psf0)
    mtf_ivar_fn = mtf_linear_fn(w_ivar_ex, denom_ivar0)
    mtf_arith_fn = mtf_linear_fn(w_arith_ex, denom_arith0)
    rows_ch3_mtf = []
    for i in range(151):
        k = 0.60 * i / 150.0
        rows_ch3_mtf.append((
            k,
            mtf_proper_fn(k),
            mtf_psf_fn(k),
            mtf_ivar_fn(k),
            mtf_arith_fn(k),
            gaussian_otf_1d(k, fwhms_ex[0]),
            gaussian_otf_1d(k, fwhms_ex[-1]),
        ))
    write_dat(
        "ch3_proper_coadd.dat",
        ["k", "mtf_proper", "mtf_psf", "mtf_ivar", "mtf_arith", "mtf_best", "mtf_worst"],
        rows_ch3_mtf,
    )
    # 2D spatial FWHMs via numerical inverse Hankel transform
    fwhm_proper_exact = exact_hankel_fwhm(mtf_proper_fn)
    fwhm_psf_exact = exact_hankel_fwhm(mtf_psf_fn)
    fwhm_ivar_exact = exact_hankel_fwhm(mtf_ivar_fn)
    fwhm_arith_exact = exact_hankel_fwhm(mtf_arith_fn)
    # Robust Outlier Rejection Monte Carlo (N=20 frames, 1500/12000 trials, +12*sigma impulses)
    rng = random.Random(20261206)
    n_frames = 20
    n_trials_lo, n_trials_hi = 1500, 12000 # hi: used from 10% contamination up
    ideal_se = 1.0 / math.sqrt(n_frames)
    def huber_irls(vals, c=1.345, iters=12):
        mu = statistics.median(vals)
        mad = statistics.median([abs(v - mu) for v in vals])
        s = max(1.4826 * mad, 1e-3)
        for _ in range(iters):
            w_sum = wx_sum = 0.0
            for v in vals:
                r = abs(v - mu) / s
                w = 1.0 if r <= c else c / r
                w_sum += w
                wx_sum += w * v
            mu = wx_sum / w_sum
        return mu
    def tukey_irls(vals, c=4.685, iters=12):
        mu = statistics.median(vals)
        mad = statistics.median([abs(v - mu) for v in vals])
        s = max(1.4826 * mad, 1e-3)
        for _ in range(iters):
            w_sum = wx_sum = 0.0
            for v in vals:
                u = (v - mu) / (c * s)
                w = (1.0 - u * u) ** 2 if abs(u) < 1.0 else 0.0
                w_sum += w
                wx_sum += w * v
            if w_sum > 1e-12:
                mu = wx_sum / w_sum
        return mu
    def sigma_clip_mean(vals, kappa=3.0, iters=5):
        cur = list(vals)
        for _ in range(iters):
            if len(cur) < 3:
                break
            m = sum(cur) / len(cur)
            sd = math.sqrt(sum((v - m) ** 2 for v in cur) / (len(cur) - 1))
            if sd < 1e-9:
                break
            nxt = [v for v in cur if abs(v - m) <= kappa * sd]
            if len(nxt) == len(cur) or not nxt:
                break
            cur = nxt
        return sum(cur) / len(cur)
    rows_ch3_rob = []
    for p_idx in range(16):
        p = 0.02 * p_idx
        # Above ~10% the error is set by rare samples with nine or more
        # outliers (GESD removes at most eight), so more trials are needed.
        n_trials = n_trials_hi if p_idx >= 5 else n_trials_lo
        err_mean = err_med = err_clip = err_gesd = err_huber = err_tukey = 0.0
        for _ in range(n_trials):
            sample = [
                rng.gauss(0.0, 1.0) + (12.0 if rng.random() < p else 0.0)
                for _m in range(n_frames)
            ]
            err_mean += (sum(sample) / n_frames) ** 2
            err_med += statistics.median(sample) ** 2
            err_clip += sigma_clip_mean(sample) ** 2
            err_gesd += gesd_mean(sample, max_outliers=8, alpha=0.05) ** 2
            err_huber += huber_irls(sample) ** 2
            err_tukey += tukey_irls(sample) ** 2
        rows_ch3_rob.append((
            100.0 * p,
            math.sqrt(err_mean / n_trials) / ideal_se,
            math.sqrt(err_med / n_trials) / ideal_se,
            math.sqrt(err_clip / n_trials) / ideal_se,
            math.sqrt(err_gesd / n_trials) / ideal_se,
            math.sqrt(err_huber / n_trials) / ideal_se,
            math.sqrt(err_tukey / n_trials) / ideal_se,
        ))
    write_dat(
        "ch3_outlier_efficiency.dat",
        ["contam_pct", "mean_rel_rmse", "med_rel_rmse", "clip_rel_rmse",
         "gesd_rel_rmse", "huber_rel_rmse", "tukey_rel_rmse"],
        rows_ch3_rob,
    )
    return {
        "ch2_rho3_arith": rows_ch2[-1][1],
        "ch2_rho3_ivar": rows_ch2[-1][2],
        "ch2_rho3_psf": rows_ch2[-1][3],
        "ch2_rho3_homog": rows_ch2[-1][4],
        "ex2_4_homog_over_crlb": math.sqrt(
            homogenized_snr2([1.0, 1.0], [1.0, 1.0], [1.0, 2.0]) / ((1.0 + 0.25) /(4.0 * math.pi))),
        "ch3_snr_crlb": math.sqrt(snr2_crlb_ex),
        "ch3_snr_arith": math.sqrt(snr2_arith_ex),
        "ch3_snr_ivar": math.sqrt(snr2_ivar_ex),
        "ch3_snr_psf": math.sqrt(snr2_psf_ex),
        "ch3_time_gain_vs_ivar_pct": 100.0 * (snr2_crlb_ex / snr2_ivar_ex - 1.0),
        "ch3_time_gain_vs_psf_pct": 100.0 * (snr2_crlb_ex / snr2_psf_ex - 1.0),
        "ch3_time_gain_vs_arith_pct": 100.0 * (snr2_crlb_ex / snr2_arith_ex - 1.0),
        "ch3_fwhm_proper": fwhm_proper_exact,
        "ch3_fwhm_psf": fwhm_psf_exact,
        "ch3_fwhm_ivar": fwhm_ivar_exact,
        "ch3_fwhm_arith": fwhm_arith_exact,
        "ch3_rob_0pct": rows_ch3_rob[0],
        "ch3_rob_10pct": rows_ch3_rob[5],
        "ch3_rob_12pct": rows_ch3_rob[6],
        "ch3_rob_14pct": rows_ch3_rob[7],
        "ch3_rob_16pct": rows_ch3_rob[8],
        "ch3_rob_20pct": rows_ch3_rob[10],
        "ch3_rob_trials_below_10pct_and_from_10pct": (n_trials_lo, n_trials_hi),
    }
# ---------------------------------------------------------------------------
# Chapter 4: Wide-Field 2D Rotating-Skyglow Separation & 3x3 SPCC Matrix
# ---------------------------------------------------------------------------
def run_chapter4():
    """
    2D (41x41) wide-field nebula benchmark comparing standard asymmetric-clipping
    2D quadratic ABE against MERIDIAN joint multi-frame parallactic separation.
    Because the nebula spans most of the field (like wide-field IFN/Cygnus
    emission), even asymmetric upper-tail-clipped ABE misattributes smooth
    nebula emission to the sky bowl, whereas parallactic separation cancels S(x,y).
    Also runs a full regularized 3x3 Gaia DR3 SPCC IRLS matrix fit vs. diagonal WB.
    """
    rng = random.Random(4242)
    G = 41
    coords = [-1.0 + 2.0 * i / (G - 1) for i in range(G)]
    Npix = G * G
    # Wide-field two-component emission complex spanning ~75% of the field
    nebula = []
    for y in coords:
        for x in coords:
            val = (
                42.0 * math.exp(-(((x - 0.05) / 0.68) ** 2 + ((y - 0.02) / 0.62) **2))
                + 18.0 * math.exp(-(((x + 0.40) / 0.45) ** 2 + ((y + 0.20) / 0.42) **2))
            )
            nebula.append(val)
    nebula_peak = max(nebula)
    M = 6
    thetas_deg = [-50.0, -28.0, -8.0, 14.0, 35.0, 55.0]
    thetas = [math.radians(d) for d in thetas_deg]
    c_true = [125.0, 118.0, 110.0, 112.0, 120.0, 132.0]
    g_true = [40.0, 32.0, 22.0, 26.0, 36.0, 46.0]
    q_true = [18.0, 14.0, 10.0, 11.0, 15.0, 20.0]
    sigma_n = 1.8
    u_frames, u2_frames, frames = [], [], []
    for m in range(M):
        ct, st = math.cos(thetas[m]), math.sin(thetas[m])
        um, u2m, obs = [], [], []
        idx = 0
        for y in coords:
            for x in coords:
                u = x * ct + y * st
                um.append(u)
                u2m.append(u * u)
                bg = c_true[m] + g_true[m] * u + q_true[m] * (u * u)
                obs.append(nebula[idx] + bg + rng.gauss(0.0, sigma_n))
                idx += 1
        u_frames.append(um)
        u2_frames.append(u2m)
        frames.append(obs)
    # Method 1: Standard Asymmetric-Clipping 2D Quadratic ABE (PixInsight/Siril style)
    # Iterative clipping: keep pixels with -3*MAD <= r - med <= +1.5*MAD
    stack = [sum(frames[m][i] for m in range(M)) / M for i in range(Npix)]
    basis = [(1.0, x, y, x * x, x * y, y * y) for y in coords for x in coords]
    keep = [1.0] * Npix
    coeffs_abe = [0.0] * 6
    for _ in range(12):
        AtA = [[0.0] * 6 for _ in range(6)]
        Atb = [0.0] * 6
        for i in range(Npix):
            wi = keep[i]
            if wi == 0.0:
                continue
            b_i = basis[i]
            si = stack[i]
            for a in range(6):
                Atb[a] += wi * b_i[a] * si
                for b in range(6):
                    AtA[a][b] += wi * b_i[a] * b_i[b]
        coeffs_abe = solve_linear_system(AtA, Atb)
        res = [stack[i] - sum(coeffs_abe[a] * basis[i][a] for a in range(6)) for i in range(Npix)]
        med_r = statistics.median(res)
        mad_r = max(1.4826 * statistics.median([abs(r - med_r) for r in res]), 0.5)
        keep = [1.0 if (-3.0 * mad_r <= (r - med_r) <= 1.5 * mad_r) else 0.0 for r in res]
    rec_abe = [stack[i] - sum(coeffs_abe[a] * basis[i][a] for a in range(6)) for i in range(Npix)]
    # Method 2: MERIDIAN Joint Multi-Frame Parallactic Separation
    n_params = 2 * M + (M - 1)
    AtA = [[0.0] * n_params for _ in range(n_params)]
    Atb = [0.0] * n_params
    invM = 1.0 / M
    for i in range(Npix):
        ybar = stack[i]
        uk_i = [u_frames[k][i] for k in range(M)]
        u2k_i = [u2_frames[k][i] for k in range(M)]
        for m in range(M):
            dy = frames[m][i] - ybar
            row = [0.0] * n_params
            for k in range(M):
                fac = (1.0 - invM) if k == m else -invM
                row[k] = fac * uk_i[k]
                row[M + k] = fac * u2k_i[k]
            for k in range(1, M):
                row[2 * M + (k - 1)] = (1.0 - invM) if k == m else -invM
            for a in range(n_params):
                ra = row[a]
                if ra != 0.0:
                    Atb[a] += ra * dy
                    for b in range(a, n_params):
                        AtA[a][b] += ra * row[b]
    for a in range(n_params):
        for b in range(a):
            AtA[a][b] = AtA[b][a]
    theta_hat = solve_linear_system(AtA, Atb)
    g_hat = theta_hat[0:M]
    q_hat = theta_hat[M:2 * M]
    dc_hat = [0.0] + theta_hat[2 * M:]
    cleaned_raw = [
        sum(
            frames[m][i] - (dc_hat[m] + g_hat[m] * u_frames[m][i] + q_hat[m] *u2_frames[m][i])
            for m in range(M)
        ) / M
        for i in range(Npix)
    ]
    # Estimate stack noise empirically from 2nd-order horizontal differences
    # (cancels smooth linear nebula gradients without using ground-truth sigma)
    diffs_emp = [
        cleaned_raw[r * G + c + 1] - 2.0 * cleaned_raw[r * G + c] + cleaned_raw[r *G + c - 1]
        for r in range(G)
        for c in range(1, G - 1)
    ]
    sig_stack_emp = 1.4826 * statistics.median([abs(d) for d in diffs_emp]) / math.sqrt(6.0)
    sorted_clean = sorted(cleaned_raw)
    # 2nd percentile anchor (-Phi^{-1}(0.02) = 2.05375) for wide-field nebula
    c0_hat = sorted_clean[int(0.02 * Npix)] + 2.05375 * sig_stack_emp
    rec_meridian = [v - c0_hat for v in cleaned_raw]
    true_flux = sum(nebula)
    abe_flux = sum(rec_abe)
    mer_flux = sum(rec_meridian)
    abe_rmse = math.sqrt(sum((rec_abe[i] - nebula[i]) ** 2 for i in range(Npix)) /Npix)
    mer_rmse = math.sqrt(sum((rec_meridian[i] - nebula[i]) ** 2 for i in range(Npix)) / Npix)
    mid_row = G // 2
    rows_ch4 = []
    for ix, x in enumerate(coords):
        idx = mid_row * G + ix
        rows_ch4.append((
            x, nebula[idx], rec_abe[idx], rec_meridian[idx],
            rec_abe[idx] - nebula[idx], rec_meridian[idx] - nebula[idx],
        ))
    write_dat(
        "ch4_background_bias.dat",
        ["x", "true_nebula", "rec_abe", "rec_meridian", "err_abe", "err_meridian"],
        rows_ch4,
    )
    # Full 3x3 Gaia DR3 SPCC Matrix IRLS Fit vs. Diagonal G2V White Balance
    # Using exact photon flux density Phi_phot(lam) ~ lam^(-4) / (exp(hc/lam k T) -1)
    M_cam = [
        [0.82, 0.16, 0.02],
        [0.10, 0.78, 0.12],
        [0.01, 0.14, 0.85],
    ]
    def planck_photon_rgb(T):
        lams = [620e-9, 540e-9, 460e-9]
        h, c, kB = 6.62607015e-34, 2.99792458e8, 1.380649e-23
        vals = [(1.0 / (lam ** 4)) / (math.exp(h * c / (lam * kB * T)) - 1.0) for lam in lams]
        return [v / vals[1] for v in vals]
    # Synthesize 30 noisy Gaia field stars (T in 3500..25000 K, 0.5% photometric noise)
    star_temps = [3500.0 + (21500.0 * k / 29.0) for k in range(30)]
    c_targets = [planck_photon_rgb(T) for T in star_temps]
    c_insts = []
    for tr in c_targets:
        cam = [sum(M_cam[r][c] * tr[c] for c in range(3)) for r in range(3)]
        noisy_cam = [cam[r] * (1.0 + rng.gauss(0.0, 0.005)) for r in range(3)]
        c_insts.append(noisy_cam)
    # Diagonal G2V white balance
    g2v_true = planck_photon_rgb(5778.0)
    g2v_cam = [sum(M_cam[r][c] * g2v_true[c] for c in range(3)) for r in range(3)]
    diag_gains = [g2v_true[r] / g2v_cam[r] for r in range(3)]
    # Fit regularized 3x3 matrix C_hat via weighted Huber IRLS matching Eq. (4.7)
    gamma_spcc = 1.0
    huber_delta = 1.345
    C_hat = [
        [diag_gains[r] if c == r else 0.0 for c in range(3)]
        for r in range(3)
    ]
    for _irls in range(10):
        star_weights = []
        for ci, ct in zip(c_insts, c_targets):
            sig_s = 0.005 * math.sqrt(sum(v * v for v in ci))
            pred = [sum(C_hat[r][c] * ci[c] for c in range(3)) for r in range(3)]
            res_norm = math.sqrt(sum((pred[r] - ct[r]) ** 2 for r in range(3))) / max(sig_s, 1e-9)
            w_huber = 1.0 if res_norm <= huber_delta else huber_delta / res_norm
            star_weights.append(w_huber / (sig_s * sig_s))
        C_next = []
        for row_idx in range(3):
            AtA_c = [[gamma_spcc if a == b else 0.0 for b in range(3)] for a in range(3)]
            Atb_c = [gamma_spcc * (diag_gains[row_idx] if a == row_idx else 0.0) for a in range(3)]
            for ci, ct, ws in zip(c_insts, c_targets, star_weights):
                for a in range(3):
                    Atb_c[a] += ws * ci[a] * ct[row_idx]
                    for b in range(3):
                        AtA_c[a][b] += ws * ci[a] * ci[b]
            C_next.append(solve_linear_system(AtA_c, Atb_c))
        C_hat = C_next
    def eval_spcc_err(T, mat=None, diag=None):
        tr = planck_photon_rgb(T)
        cam = [sum(M_cam[r][c] * tr[c] for c in range(3)) for r in range(3)]
        if mat is not None:
            cal = [sum(mat[r][c] * cam[c] for c in range(3)) for r in range(3)]
        else:
            cal = [diag[r] * cam[r] for r in range(3)]
        return (
            abs((cal[0] / cal[1]) / (tr[0] / tr[1]) - 1.0) * 100.0,
            abs((cal[2] / cal[1]) / (tr[2] / tr[1]) - 1.0) * 100.0,
        )
    g_rel_errs = [abs(g_hat[m] - g_true[m]) / g_true[m] * 100.0 for m in range(M)]
    q_rel_errs = [abs(q_hat[m] - q_true[m]) / q_true[m] * 100.0 for m in range(M)]
    return {
        "nebula_peak": nebula_peak,
        "abe_flux_bias_pct": 100.0 * (abe_flux - true_flux) / true_flux,
        "mer_flux_bias_pct": 100.0 * (mer_flux - true_flux) / true_flux,
        "abe_min_moat": min(rec_abe),
        "mer_min_moat": min(rec_meridian),
        "abe_rmse": abe_rmse,
        "mer_rmse": mer_rmse,
        "g_max_err": max(abs(g_hat[m] - g_true[m]) for m in range(M)),
        "g_max_rel_pct": max(g_rel_errs),
        "q_max_err": max(abs(q_hat[m] - q_true[m]) for m in range(M)),
        "q_max_rel_pct": max(q_rel_errs),
        "c0_hat": c0_hat,
        "c0_true": c_true[0],
        "sig_stack_emp": sig_stack_emp,
        "spcc_o5_diag_err_pct": eval_spcc_err(30000.0, diag=diag_gains),
        "spcc_m2_diag_err_pct": eval_spcc_err(3500.0, diag=diag_gains),
        "spcc_o5_mat_err_pct": eval_spcc_err(30000.0, mat=C_hat),
        "spcc_m2_mat_err_pct": eval_spcc_err(3500.0, mat=C_hat),
    }
# ---------------------------------------------------------------------------
# Chapter 5: Multiresolution-Support RL-MAP vs Unregularized RL & Tikhonov
# ---------------------------------------------------------------------------
def make_moffat_kernel_1d(n, fwhm, beta=3.0):
    rM = moffat_alpha(fwhm, beta)
    k = [0.0] * n
    for i in range(n):
        d = i if i <= n // 2 else i - n
        k[i] = (1.0 + (d / rM) ** 2) ** (-beta)
    s = sum(k)
    return [v / s for v in k]
def multires_support_1d(obs, plane_norms, k_sig=3.5, sigma_rd=2.0):
    """
    Significance support of Chapter 5: GAT, three starlet planes, threshold at
    k_sig * sigma_j, one-pixel dilation. Also returns |coefficient| / sigma_j,
    so that callers can see how far a feature lies from the threshold.
    """
    n = len(obs)
    gat_obs = [2.0 * math.sqrt(max(0.0, v + 0.375 + sigma_rd * sigma_rd)) for v in obs]
    _, obs_planes = b3_starlet_1d(gat_obs, levels=3)
    support, snr = [], []
    for j, pl in enumerate(obs_planes):
        thr = k_sig * plane_norms[j]
        raw_m = [1 if abs(pl[i]) > thr else 0 for i in range(n)]
        dil = [1 if (raw_m[(i - 1) % n] or raw_m[i] or raw_m[(i + 1) % n]) else 0 for i in range(n)]
        support.append(dil)
        snr.append([abs(v) / plane_norms[j] for v in pl])
    return support, snr
def run_multires_rl_1d(obs, psf, k_sig=3.5, n_iters=120, sigma_rd=2.0):
    """
    Starck-Murtagh / MERIDIAN GAT-Starlet Multiresolution-Support RL.
    Returns final reconstruction, full iteration history, and starlet noise norms.
    """
    n = len(obs)
    delta = [1.0] + [0.0] * (n - 1)
    _, imp_planes = b3_starlet_1d(delta, levels=3)
    plane_norms = [math.sqrt(sum(v * v for v in pl)) for pl in imp_planes]
    support = None
    if k_sig > 0.0:
        support, _ = multires_support_1d(obs, plane_norms, k_sig, sigma_rd)
    x = [sum(obs) / n] * n
    history = []
    for _ in range(n_iters):
        hx = convolve_circular_1d(x, psf)
        res = [obs[i] - hx[i] for i in range(n)]
        if support is None:
            r_filt = res
        else:
            c_r, r_planes = b3_starlet_1d(res, levels=3)
            r_filt = list(c_r)
            for j, pl in enumerate(r_planes):
                sup_j = support[j]
                for i in range(n):
                    if sup_j[i]:
                        r_filt[i] += pl[i]
        ratio = [max(0.05, (hx[i] + r_filt[i]) / max(hx[i], 1e-9)) for i in range(n)]
        corr = correlate_circular_1d(ratio, psf)
        x = [max(1e-3, x[i] * corr[i]) for i in range(n)]
        history.append(list(x))
    return x, history, plane_norms
def build_deconv_benchmark_scene(seed=5555):
    """Shared 1D test scene of Chapter 5: one exposure in photoelectrons (noise seed selectable)."""
    rng = random.Random(seed)
    n = 128
    bg = 25.0
    truth = [bg] * n
    for i in range(n):
        truth[i] += 35.0 * math.exp(-((i - 90.0) / 11.0) ** 2)
        truth[i] += 260.0 * math.exp(-((i - 42.0) / 0.65) ** 2)
        truth[i] += 195.0 * math.exp(-((i - 45.5) / 0.65) ** 2)
        truth[i] += 180.0 * math.exp(-((i - 18.0) / 0.65) ** 2)
    psf = make_moffat_kernel_1d(n, fwhm=2.6, beta=3.0)
    blurred = convolve_circular_1d(truth, psf)
    sigma_rd = 2.0
    obs = [max(1.0, sample_poisson(v, rng) + rng.gauss(0.0, sigma_rd)) for v in blurred]
    return truth, psf, obs, bg, sigma_rd
def run_chapter5():
    """Compare Unregularized RL, Oracle Tikhonov, and MERIDIAN Multiresolution RL-MAP."""
    truth, psf, obs, bg, sigma_rd = build_deconv_benchmark_scene()
    n = len(truth)
    fy = fft1d(obs)
    fh = fft1d(psf)
    best_tik_rmse = 1e9
    best_x_tik = obs
    for g_exp in range(-40, 5):
        gamma = 10.0 ** (g_exp / 10.0)
        fx = []
        for idx in range(n):
            freq = idx if idx <= n // 2 else idx - n
            w_reg = (2.0 * math.pi * freq / n) ** 2
            denom = (fh[idx].real ** 2 + fh[idx].imag ** 2) + gamma * w_reg
            fx.append(fh[idx].conjugate() * fy[idx] / denom)
        xt = [v.real for v in fft1d(fx, inverse=True)]
        r = math.sqrt(sum((xt[i] - truth[i]) ** 2 for i in range(n)) / n)
        if r < best_tik_rmse:
            best_tik_rmse = r
            best_x_tik = xt
    x_rl, hist_rl, plane_norms = run_multires_rl_1d(obs, psf, k_sig=0.0, n_iters=120, sigma_rd=sigma_rd)
    x_ms, hist_ms, _ = run_multires_rl_1d(obs, psf, k_sig=3.5, n_iters=120, sigma_rd=sigma_rd)
    rows_semi = []
    rl_best_iter = 0
    rl_best_rmse = 1e9
    rl_best_bg_std = 0.0
    for it in range(1, 121):
        xr = hist_rl[it - 1]
        xm = hist_ms[it - 1]
        rmse_rl = math.sqrt(sum((xr[i] - truth[i]) ** 2 for i in range(n)) / n)
        rmse_ms = math.sqrt(sum((xm[i] - truth[i]) ** 2 for i in range(n)) / n)
        bg_std_rl = statistics.stdev(xr[58:74])
        bg_std_ms = statistics.stdev(xm[58:74])
        if rmse_rl < rl_best_rmse:
            rl_best_rmse = rmse_rl
            rl_best_iter = it
            rl_best_bg_std = bg_std_rl
        rows_semi.append((it, rmse_rl, rmse_ms, best_tik_rmse, bg_std_rl, bg_std_ms))
    write_dat(
        "ch5_deconv_semiconvergence.dat",
        ["iter", "rmse_rl", "rmse_ms", "rmse_tik", "bg_std_rl", "bg_std_ms"],
        rows_semi,
    )
    rows_prof = []
    for i in range(30, 111):
        rows_prof.append((i, truth[i], obs[i], x_rl[i], x_ms[i], best_x_tik[i]))
    write_dat(
        "ch5_deconv_profiles.dat",
        ["pix", "truth", "obs", "rl120", "ms120", "tik"],
        rows_prof,
    )
    rmse_obs = math.sqrt(sum((obs[i] - truth[i]) ** 2 for i in range(n)) / n)
    flux_obs = sum(obs)
    hx_ms = convolve_circular_1d(x_ms, psf)
    chi2_ms = sum(((hx_ms[i] - obs[i]) ** 2) / (hx_ms[i] + sigma_rd ** 2) for i in range(n)) / n
    hx_rl = convolve_circular_1d(x_rl, psf)
    chi2_rl = sum(((hx_rl[i] - obs[i]) ** 2) / (hx_rl[i] + sigma_rd ** 2) for i in range(n)) / n
    return {
        "starlet_norm_lvl1": plane_norms[0],
        "rmse_obs": rmse_obs,
        "rl_best_iter": rl_best_iter,
        "rl_best_rmse": rl_best_rmse,
        "rl_best_bg_std": rl_best_bg_std,
        "rl_iter120_rmse": rows_semi[-1][1],
        "ms_iter120_rmse": rows_semi[-1][2],
        "ms_best_rmse": min(r[2] for r in rows_semi),
        "ms_best_iter": min(rows_semi, key=lambda r: r[2])[0],
        "tik_best_rmse": best_tik_rmse,
        "bg_std_obs": statistics.stdev(obs[58:74]),
        "bg_std_rl120": rows_semi[-1][4],
        "bg_std_ms120": rows_semi[-1][5],
        "flux_drift_rl_vs_obs_pct": 100.0 * (sum(x_rl) - flux_obs) / flux_obs,
        "flux_drift_ms_vs_obs_pct": 100.0 * (sum(x_ms) - flux_obs) / flux_obs,
        "min_rl_ring": min(x_rl[36:52]),
        "min_ms_ring": min(x_ms[36:52]),
        "min_tik_ring": min(best_x_tik[36:52]),
        "chi2_ms": chi2_ms,
        "chi2_rl": chi2_rl,
    }
# ---------------------------------------------------------------------------
# Chapter 6: Generalized Anscombe Transform (GAT) & SURE Auto-Regularization
# ---------------------------------------------------------------------------
def gat_forward(z, alpha=1.0, sigma=2.0):
    arg = alpha * z + 0.375 * alpha * alpha + sigma * sigma
    return (2.0 / alpha) * math.sqrt(max(0.0, arg))
def gat_inv_asymp(y, sigma=2.0):
    """Closed-form asymptotic unbiased inverse GAT for alpha=1 (accurate for lam >=5 e-)."""
    return (
        0.25 * y * y
        + 0.25 * math.sqrt(1.5) / y
        - (11.0 / 8.0) / (y * y)
        + 0.625 * math.sqrt(1.5) / (y ** 3)
        - 0.125
        - sigma * sigma
    )
def run_chapter6():
    """Verify GAT variance stabilization, GAT inverse regime, and global + per-scale SURE."""
    rng = random.Random(6060)
    sigma_rd = 2.0
    n_mc = 4000
    rows_gat = []
    for idx in range(41):
        lam = 0.2 * (1000.0 ** (idx / 40.0))
        raw_vals = [sample_poisson(lam, rng) + rng.gauss(0.0, sigma_rd) for _ in range(n_mc)]
        gat_vals = [gat_forward(z, alpha=1.0, sigma=sigma_rd) for z in raw_vals]
        naive_vals = [2.0 * math.sqrt(max(0.0, z + 0.375)) for z in raw_vals]
        rows_gat.append((
            lam,
            statistics.variance(raw_vals),
            statistics.variance(naive_vals),
            statistics.variance(gat_vals),
        ))
    write_dat(
        "ch6_gat_variance.dat",
        ["lam", "var_raw", "var_anscombe", "var_gat"],
        rows_gat,
    )
    # Check exact asymptotic inverse bias at lam = 1 e- vs lam = 10 e- (sigma_rd = 2 e-)
    # via deterministic Poisson-Gaussian quadrature (zero Monte Carlo noise)
    gat_bias = {}
    n_q = 121
    g_lo, g_hi = -6.0 * sigma_rd, 6.0 * sigma_rd
    dg = (g_hi - g_lo) / n_q
    g_nodes = [g_lo + (j + 0.5) * dg for j in range(n_q)]
    g_probs = [
        dg * math.exp(-0.5 * (g / sigma_rd) ** 2) / (math.sqrt(2.0 * math.pi) *sigma_rd)
        for g in g_nodes
    ]
    for lam_t in (1.0, 10.0):
        ey = 0.0
        p_k = math.exp(-lam_t)
        for k in range(65):
            if p_k > 1e-16:
                eg = sum(gp * gat_forward(k + g, 1.0, sigma_rd) for g, gp in zip(g_nodes, g_probs))
                ey += p_k * eg
            p_k *= lam_t / (k + 1)
        gat_bias[lam_t] = (gat_inv_asymp(ey, sigma_rd) - lam_t) / lam_t * 100.0
    # Exact (quadrature) GAT variance at a few of the plotted fluxes, to tell
    # the true residual of the stabilization from Monte Carlo scatter
    gat_var_exact = {}
    for idx in (0, 17, 20, 22, 23, 26):
        lam_t = rows_gat[idx][0]
        m1 = m2 = 0.0
        p_k = math.exp(-lam_t)
        for k in range(int(lam_t + 12.0 * math.sqrt(lam_t) + 25.0)):
            if p_k > 1e-18:
                for g, gp in zip(g_nodes, g_probs):
                    f = gat_forward(k + g, 1.0, sigma_rd)
                    m1 += p_k * gp * f
                    m2 += p_k * gp * f * f
            p_k *= lam_t / (k + 1)
        gat_var_exact[round(lam_t, 2)] = (round(rows_gat[idx][3], 3), round(m2 - m1* m1, 3))
    # Global and per-scale SURE verification on N=2048 Haar wavelet bands
    N = 2048
    clean = []
    for i in range(N):
        x = i / float(N)
        val = 12.0 * math.exp(-((x - 0.35) / 0.12) ** 2)
        val += 7.0 * math.exp(-((x - 0.68) / 0.08) ** 2)
        val += 28.0 * math.exp(-((x - 0.20) / 0.004) ** 2)
        val += 22.0 * math.exp(-((x - 0.52) / 0.004) ** 2)
        val += 18.0 * math.exp(-((x - 0.80) / 0.004) ** 2)
        clean.append(val)
    sigma = 1.0
    noisy = [clean[i] + rng.gauss(0.0, sigma) for i in range(N)]
    _, d_clean = haar_dwt(clean, levels=4)
    _, d_noisy = haar_dwt(noisy, levels=4)
    w_true = [v for det in d_clean for v in det]
    w_obs = [v for det in d_noisy for v in det]
    Nd = len(w_obs)
    b_vec = [rng.gauss(0.0, 1.0) for _ in range(Nd)]
    eps = 1e-3
    rows_sure = []
    best_oracle = (1e9, 0.0)
    best_sure = (1e9, 0.0)
    oracle_at_sure = 0.0
    for t_idx in range(1, 86):
        tau = 0.05 * t_idx
        w_hat = []
        active = 0
        for w in w_obs:
            if abs(w) > tau:
                w_hat.append(math.copysign(abs(w) - tau, w))
                active += 1
            else:
                w_hat.append(0.0)
        true_mse = sum((w_hat[i] - w_true[i]) ** 2 for i in range(Nd)) / Nd
        resid2 = sum((w_hat[i] - w_obs[i]) ** 2 for i in range(Nd)) / Nd
        sure_est = resid2 - sigma * sigma + (2.0 * sigma * sigma / Nd) * active
        div_mc = 0.0
        for i in range(Nd):
            wp = w_obs[i] + eps * b_vec[i]
            wh_p = math.copysign(abs(wp) - tau, wp) if abs(wp) > tau else 0.0
            div_mc += b_vec[i] * (wh_p - w_hat[i]) / eps
        mc_sure_est = resid2 - sigma * sigma + (2.0 * sigma * sigma / Nd) * div_mc
        rows_sure.append((tau, true_mse, sure_est, mc_sure_est))
        if true_mse < best_oracle[0]:
            best_oracle = (true_mse, tau)
        if sure_est < best_sure[0]:
            best_sure = (sure_est, tau)
            oracle_at_sure = true_mse
    write_dat(
        "ch6_sure_curve.dat",
        ["tau", "true_mse", "sure_est", "mc_sure_est"],
        rows_sure,
    )
    # Per-scale SureShrink optima across the 4 Haar levels
    per_scale_taus = []
    total_se_perscale = 0.0
    for dt_lvl, dn_lvl in zip(d_clean, d_noisy):
        nl = len(dn_lvl)
        best_s = (1e9, 0.0, 0.0)
        for t_idx in range(1, 86):
            tau = 0.05 * t_idx
            wh = [math.copysign(abs(w) - tau, w) if abs(w) > tau else 0.0 for w in dn_lvl]
            act = sum(1 for w in dn_lvl if abs(w) > tau)
            res2 = sum((wh[i] - dn_lvl[i]) ** 2 for i in range(nl)) / nl
            se_true = sum((wh[i] - dt_lvl[i]) ** 2 for i in range(nl))
            s_val = res2 - sigma * sigma + (2.0 * sigma * sigma / nl) * act
            if s_val < best_s[0]:
                best_s = (s_val, tau, se_true)
        per_scale_taus.append(round(best_s[1], 2))
        total_se_perscale += best_s[2]
    perscale_mse = total_se_perscale / Nd
    return {
        "gat_var_low": rows_gat[0][3],
        "gat_var_mid": rows_gat[20][3],
        "gat_var_high": rows_gat[-1][3],
        "raw_var_high": rows_gat[-1][1],
        "gat_var_mc_and_exact_by_lam": gat_var_exact,
        "gat_inv_bias_lam1_pct": gat_bias[1.0],
        "gat_inv_bias_lam10_pct": gat_bias[10.0],
        "oracle_tau": best_oracle[1],
        "oracle_mse": best_oracle[0],
        "sure_tau": best_sure[1],
        "oracle_mse_at_sure_tau": oracle_at_sure,
        "sure_penalty_pct": 100.0 * (oracle_at_sure / best_oracle[0] - 1.0),
        "perscale_taus": per_scale_taus,
        "perscale_mse": perscale_mse,
        "perscale_gain_pct": 100.0 * (1.0 - perscale_mse / oracle_at_sure),
    }
# ---------------------------------------------------------------------------
# Chapter 7: Dynamic Range Compression (analytical derivatives)
# ---------------------------------------------------------------------------
def mtf(x, m=0.002):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return ((m - 1.0) * x) / (((2.0 * m - 1.0) * x) - m)
def mtf_deriv(x, m=0.002):
    denom = (2.0 * m - 1.0) * x - m
    return m * (1.0 - m) / (denom * denom)
def lupton_asinh(x, Q=10.0, soft=0.002):
    return math.asinh(Q * x / soft) / math.asinh(Q / soft)
def lupton_asinh_deriv(x, Q=10.0, soft=0.002):
    scale = Q / soft
    return (scale / math.sqrt(1.0 + (scale * x) ** 2)) / math.asinh(scale)
def ghs_stretch(x, D=120.0, b=2.5, SP=0.001):
    """Generalized Hyperbolic Stretch (b > 0 branch, LP=0, HP=1, normalized to [0, 1])."""
    def raw(u):
        if u >= SP:
            return (1.0 - (1.0 + b * D * (u - SP)) ** (-1.0 / b)) / D
        return -(1.0 - (1.0 + b * D * (SP - u)) ** (-1.0 / b)) / D
    y0 = raw(0.0)
    y1 = raw(1.0)
    return (raw(x) - y0) / (y1 - y0)
def ghs_deriv(x, D=120.0, b=2.5, SP=0.001):
    """Exact analytical derivative of ghs_stretch for b > 0."""
    y0 = -(1.0 - (1.0 + b * D * SP) ** (-1.0 / b)) / D
    y1 = (1.0 - (1.0 + b * D * (1.0 - SP)) ** (-1.0 / b)) / D
    dy_raw = (1.0 + b * D * abs(x - SP)) ** (-1.0 / b - 1.0)
    return dy_raw / (y1 - y0)
def meridian_F_closed(x, sigma_bg=3.0e-4, c0=2.5):
    """
    Exact closed-form antiderivative of u^2 / ((u^2 + sigma^2)(u + c0*sigma)):
      F(x) = [c0^2*ln(1 + x/(c0*s)) + 0.5*ln(1 + x^2/s^2) - c0*atan(x/s)] / (1 + c0^2).
    """
    return (
        c0 * c0 * math.log(1.0 + x / (c0 * sigma_bg))
        + 0.5 * math.log(1.0 + (x / sigma_bg) ** 2)
        - c0 * math.atan(x / sigma_bg)
    ) / (1.0 + c0 * c0)
def meridian_stretch(x, sigma_bg=3.0e-4, c0=2.5):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return meridian_F_closed(x, sigma_bg, c0) / meridian_F_closed(1.0, sigma_bg, c0)
def meridian_stretch_deriv(x, sigma_bg=3.0e-4, c0=2.5):
    Z = meridian_F_closed(1.0, sigma_bg, c0)
    return ((x * x) / ((x * x + sigma_bg * sigma_bg) * (x + c0 * sigma_bg))) / Z
def run_chapter7():
    """Generate Ch. 7 exact analytical transfer curves, slopes, and chromaticity test."""
    sigma_bg = 3.0e-4
    c0 = 2.5
    # Verify the closed-form antiderivative: its central-difference derivative
    # must match the integrand to a relative accuracy of 1e-8
    for x_chk in (1e-4, 3e-4, 3e-3, 0.1, 0.8):
        h = x_chk * 1e-6
        num_d = (meridian_F_closed(x_chk + h, sigma_bg, c0) - meridian_F_closed(x_chk - h, sigma_bg, c0)) / (2.0 * h)
        ana_d = (x_chk * x_chk) / ((x_chk * x_chk + sigma_bg * sigma_bg) * (x_chk +c0 * sigma_bg))
        assert abs(num_d - ana_d) / ana_d < 1e-8, f"Antiderivative mismatch at x={x_chk}"
    rows_ch7 = []
    ln10 = math.log(10.0)
    for i in range(201):
        logx = -5.0 + 5.0 * i / 200.0
        x = 10.0 ** logx
        rows_ch7.append((
            logx,
            mtf(x, 0.002),
            lupton_asinh(x, 10.0, 0.002),
            ghs_stretch(x, 120.0, 2.5, 0.001),
            meridian_stretch(x, sigma_bg, c0),
            mtf_deriv(x, 0.002) * x * ln10,
            lupton_asinh_deriv(x, 10.0, 0.002) * x * ln10,
            ghs_deriv(x, 120.0, 2.5, 0.001) * x * ln10,
            meridian_stretch_deriv(x, sigma_bg, c0) * x * ln10,
        ))
    write_dat(
        "ch7_stretch_curves.dat",
        ["logx", "mtf", "asinh", "ghs", "meridian",
         "slope_mtf", "slope_asinh", "slope_ghs", "slope_meridian"],
        rows_ch7,
    )
    x_noise = 0.5 * sigma_bg
    x_neb = 10.0 * sigma_bg
    d_mtf_noise, d_mtf_neb = mtf_deriv(x_noise, 0.002), mtf_deriv(x_neb, 0.002)
    d_as_noise, d_as_neb = lupton_asinh_deriv(x_noise, 10.0, 0.002), lupton_asinh_deriv(x_neb, 10.0, 0.002)
    d_ghs_noise, d_ghs_neb = ghs_deriv(x_noise, 120.0, 2.5, 0.001), ghs_deriv(x_neb, 120.0, 2.5, 0.001)
    d_mer_noise, d_mer_neb = meridian_stretch_deriv(x_noise, sigma_bg, c0), meridian_stretch_deriv(x_neb, sigma_bg, c0)
    # Linear RGB-ratio test on a red giant (0.60, 0.30, 0.15) using the SNR-gated stretch
    rgb = (0.60, 0.30, 0.15)
    mtf_per_ch = tuple(mtf(c, 0.002) for c in rgb)
    I_lum = sum(rgb) / 3.0
    scale_asinh = lupton_asinh(I_lum, 10.0, 0.002) / I_lum
    lupton_clipped = tuple(min(1.0, c * scale_asinh) for c in rgb)
    scale_mer = min(meridian_stretch(I_lum, sigma_bg, c0) / I_lum, 1.0 / max(rgb))
    meridian_hue = tuple(c * scale_mer for c in rgb)
    # Display-space charcoal pedestal verification (preserves SNR gate at x=0)
    T0_ped = 0.06
    def meridian_display(x):
        s = 1.0 if x >= 0.0 else -1.0
        return max(0.0, T0_ped + (1.0 - T0_ped) * s * meridian_stretch(abs(x), sigma_bg, c0))
    disp_neg25 = meridian_display(-2.5 * sigma_bg)
    disp_zero = meridian_display(0.0)
    disp_pos25 = meridian_display(2.5 * sigma_bg)
    return {
        "ratio_neb_to_noise_mtf": d_mtf_neb / d_mtf_noise,
        "ratio_neb_to_noise_asinh": d_as_neb / d_as_noise,
        "ratio_neb_to_noise_ghs": d_ghs_neb / d_ghs_noise,
        "ratio_neb_to_noise_meridian": d_mer_neb / d_mer_noise,
        "mtf_noise_gain": d_mtf_noise * sigma_bg,
        "asinh_noise_gain": d_as_noise * sigma_bg,
        "ghs_noise_gain": d_ghs_noise * sigma_bg,
        "mer_noise_gain": d_mer_noise * sigma_bg,
        "mer_disp_neg25": disp_neg25,
        "mer_disp_zero": disp_zero,
        "mer_disp_pos25": disp_pos25,
        "rb_true": rgb[0] / rgb[2],
        "rb_mtf_per_channel": mtf_per_ch[0] / mtf_per_ch[2],
        "rb_lupton_clipped": lupton_clipped[0] / lupton_clipped[2],
        "rb_meridian_hue": meridian_hue[0] / meridian_hue[2],
        "rb_meridian_after_pedestal": (T0_ped + (1.0 - T0_ped) * meridian_hue[0])
                                      / (T0_ped + (1.0 - T0_ped) * meridian_hue[2]),
        "mer_noise_gain_with_pedestal": (1.0 - T0_ped) * d_mer_noise * sigma_bg,
    }
# ---------------------------------------------------------------------------
# Section 5.6: iteration budget against error (single Poisson frames; Fig. 5.3)
# ---------------------------------------------------------------------------
def run_budget_dial(n_seeds=24):
    """
    Restoration error, residual sky noise and star sharpening against the
    iteration budget, for multiresolution-support RL (k = 3.5) and plain RL.
    The budget is set by a dial eta in [0, 1]: K(eta) = round(12 + 128 * eta^1.3).
    Writes the worked-example realization and the mean over n_seeds noise seeds
    (the seeds of run_deconv_robustness_study). Single Poisson frames, not coadds.
    """
    etas = [0.0, 0.12, 0.22, 0.32, 0.42, 0.54, 0.66, 0.78, 0.90, 1.00]
    def measure_star_fwhm(vec, bg, center=18):
        peak = max(vec[center - 2:center + 3]) - bg
        half = bg + 0.5 * peak
        left = float(center)
        for j in range(center, center - 10, -1):
            if vec[j] <= half:
                left = j + (half - vec[j]) / max(vec[j + 1] - vec[j], 1e-9)
                break
        right = float(center)
        for j in range(center, center + 10):
            if vec[j] <= half:
                right = j - (half - vec[j]) / max(vec[j - 1] - vec[j], 1e-9)
                break
        return max(0.8, right - left)
    def trace(seed):
        truth, psf, obs, bg, sigma_rd = build_deconv_benchmark_scene(seed=seed)
        n = len(truth)
        fwhm_obs = measure_star_fwhm(obs, bg)
        _, hist_rl, _ = run_multires_rl_1d(obs, psf, k_sig=0.0, n_iters=140, sigma_rd=sigma_rd)
        _, hist_ms, _ = run_multires_rl_1d(obs, psf, k_sig=3.5, n_iters=140, sigma_rd=sigma_rd)
        rows = []
        for eta in etas:
            it = max(12, int(round(12 + 128 * (eta ** 1.3))))
            xr = hist_rl[it - 1]
            xm = hist_ms[it - 1]
            g_rl = fwhm_obs / measure_star_fwhm(xr, bg)
            r_rl = math.sqrt(sum((xr[i] - truth[i]) ** 2 for i in range(n)) / n)
            b_rl = statistics.stdev(xr[58:74])
            g_ms = fwhm_obs / measure_star_fwhm(xm, bg)
            r_ms = math.sqrt(sum((xm[i] - truth[i]) ** 2 for i in range(n)) / n)
            b_ms = statistics.stdev(xm[58:74])
            rows.append((eta, it, g_rl, r_rl, b_rl, g_ms, r_ms, b_ms))
        obs_rmse = math.sqrt(sum((obs[i] - truth[i]) ** 2 for i in range(n)) / n)
        return rows, fwhm_obs, obs_rmse, statistics.stdev(obs[58:74])
    rows_dial, fwhm_obs, obs_rmse, obs_bg = trace(5555)
    write_dat(
        "ch5_budget_dial.dat",
        ["eta", "iter", "gain_rl", "rmse_rl", "bg_rl", "gain_ms", "rmse_ms", "bg_ms"],
        rows_dial,
    )
    per_seed = [trace(6100 + sd) for sd in range(n_seeds)]
    rows_mean = []
    for e, eta in enumerate(etas):
        row = [eta, rows_dial[e][1]]
        for col in range(2, 8):
            m, ci = student_ci95([ps[0][e][col] for ps in per_seed])
            row.extend([m, ci])
        rows_mean.append(tuple(row))
    write_dat(
        "ch5_budget_dial_seeds.dat",
        ["eta", "iter", "gain_rl", "gain_rl_ci", "rmse_rl", "rmse_rl_ci", "bg_rl", "bg_rl_ci",
         "gain_ms", "gain_ms_ci", "rmse_ms", "rmse_ms_ci", "bg_ms", "bg_ms_ci"],
        rows_mean,
    )
    return {
        "fwhm_obs": fwhm_obs,
        "obs_rmse": obs_rmse,
        "obs_bg": obs_bg,
        "dial_rows": rows_dial,
        "n_seeds": n_seeds,
        "seed_mean_obs_rmse": student_ci95([ps[2] for ps in per_seed]),
        "seed_mean_obs_bg": student_ci95([ps[3] for ps in per_seed]),
        "seed_mean_rows": rows_mean,
    }
# ---------------------------------------------------------------------------
# Stress tests added in response to external critique. These deliberately
# attack the assumptions of the mechanism benchmarks above: neglected
# covariance, model mismatch (no inverse crime), likelihood consistency,
# risk-estimator bias, identifiability, and seed-to-seed spread.
# ---------------------------------------------------------------------------
def student_ci95(vals):
    """Mean and 95% confidence half-width (Student t) across independent seeds."""
    n = len(vals)
    m = sum(vals) / n
    if n < 2:
        return m, 0.0
    return m, t_quantile_approx(0.975, n - 1) * statistics.stdev(vals) / math.sqrt(n)
def symmetric_eigenvalues(A, sweeps=40):
    """Eigenvalues of a small real symmetric matrix by cyclic Jacobi rotations."""
    n = len(A)
    a = [row[:] for row in A]
    scale = sum(abs(a[i][i]) for i in range(n)) or 1.0
    for _ in range(sweeps):
        off = sum(a[i][j] ** 2 for i in range(n) for j in range(i + 1, n))
        if off < 1e-26 * scale * scale:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-300:
                    continue
                theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
                t = (1.0 if theta >= 0.0 else -1.0) / (abs(theta) + math.sqrt(theta *theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - s * aqk
                    a[q][k] = s * apk + c * aqk
    return sorted(a[i][i] for i in range(n))
def conv_fk(signal, fk):
    """Circular convolution with a kernel given by its (precomputed) FFT."""
    fs = fft1d(signal)
    return [v.real for v in fft1d([fs[i] * fk[i] for i in range(len(signal))], inverse=True)]
def corr_fk(signal, fk):
    """Circular correlation (adjoint of conv_fk): multiply by the conjugate OTF."""
    fs = fft1d(signal)
    return [v.real for v in fft1d([fs[i] * fk[i].conjugate() for i in range(len(signal))], inverse=True)]
def run_variance_audit():
    """
    Chapter 1 audit: how good is the first-order, diagonal variance estimate?
    (a) Nonlinearity of flat division, by deterministic Gaussian quadrature.
    (b) Covariance neglected by a per-frame diagonal: one master dark shared by
        every light frame of an undithered stack (analytic + Monte Carlo check).
    """
    out = {}
    mu, var_l = 400.0, 404.0
    for label, cy2 in (("flat_broadband", 1.0 / (20 * 25000.0)), ("flat_narrowband", 1.0 / (5 * 200.0))):
        sy = math.sqrt(cy2)
        n_q = 4001
        lo, hi = 1.0 - 8.0 * sy, 1.0 + 8.0 * sy
        dy = (hi - lo) / n_q
        e1 = e2 = wsum = 0.0
        for j in range(n_q):
            y = lo + (j + 0.5) * dy
            w = math.exp(-0.5 * ((y - 1.0) / sy) ** 2)
            wsum += w
            e1 += w / y
            e2 += w / (y * y)
        e1 /= wsum
        e2 /= wsum
        var_exact = (var_l + mu * mu) * e2 - (mu * e1) ** 2
        var_first = var_l + mu * mu * cy2
        out[label + "_first_order_err_pct"] = 100.0 * (var_first / var_exact - 1.0)
    # (b) shared master dark across M undithered lights (120 s subs, 20 darks)
    v_light = 30.0 + 0.24 + 2.25
    v_dark = (0.24 + 2.25) / 20.0
    out["shared_dark_corr"] = v_dark / (v_light + v_dark)
    for M in (50, 200):
        out[f"stack_var_ratio_M{M}"] = (v_light + M * v_dark) / (v_light + v_dark)
    rng = random.Random(1101)
    M_mc, trials = 50, 4000
    sl, sd = math.sqrt(v_light), math.sqrt(v_dark)
    acc = 0.0
    for _ in range(trials):
        dark_err = rng.gauss(0.0, sd)
        stack = sum(rng.gauss(0.0, sl) - dark_err for _m in range(M_mc)) / M_mc
        acc += stack * stack
    ratio_mc = (acc / trials) / ((v_light + v_dark) / M_mc)
    out["stack_var_ratio_M50_mc"] = ratio_mc
    # A variance estimated from n Gaussian trials has relative std sqrt(2/n)
    out["stack_var_ratio_M50_mc_ci95"] = 1.96 * math.sqrt(2.0 / trials) * ratio_mc
    out["stack_var_ratio_M50_mc_trials"] = trials
    return out
def parallactic_design(thetas, coords, lin_offset=0.0, free_azimuthal=False):
    """
    Design rows and normal matrix of the temporal-difference background model.
    lin_offset rotates the linear-gradient axis away from the local vertical by
    a fixed angle (one shared nonlinear parameter). free_azimuthal instead adds
    an unconstrained per-frame horizontal gradient, used only to exhibit the
    resulting rank deficiency.
    """
    M = len(thetas)
    invM = 1.0 / M
    n_par = (4 * M - 1) if free_azimuthal else (3 * M - 1)
    cs = [(math.cos(t), math.sin(t)) for t in thetas]
    cl = [(math.cos(t + lin_offset), math.sin(t + lin_offset)) for t in thetas]
    rows = []
    AtA = [[0.0] * n_par for _ in range(n_par)]
    for y in coords:
        for x in coords:
            uq = [x * c + y * s for c, s in cs]
            ul = [x * c + y * s for c, s in cl]
            for m in range(M):
                row = [0.0] * n_par
                for k in range(M):
                    fac = (1.0 - invM) if k == m else -invM
                    row[k] = fac * ul[k]
                    row[M + k] = fac * uq[k] * uq[k]
                    if k >= 1:
                        row[2 * M + k - 1] = fac
                    if free_azimuthal:
                        row[3 * M - 1 + k] = fac * (-x * cs[k][1] + y * cs[k][0])
                rows.append(row)
                for a in range(n_par):
                    ra = row[a]
                    tgt = AtA[a]
                    for b in range(a, n_par):
                        tgt[b] += ra * row[b]
    for a in range(n_par):
        for b in range(a):
            AtA[a][b] = AtA[b][a]
    return rows, AtA
def scaled_spectrum(AtA):
    """Eigenvalues of the unit-diagonal-scaled normal matrix (ascending)."""
    n = len(AtA)
    d = [math.sqrt(AtA[a][a]) for a in range(n)]
    return symmetric_eigenvalues([[AtA[a][b] / (d[a] * d[b]) for b in range(n)] for a in range(n)])
def parallactic_recover(frames, thetas, coords, rows, AtA, lin_offset=0.0, sigma_n=1.8, full=False):
    """
    Solve the model for (g_m, q_m, c_m - c_1). Returns the gradient-free stack,
    the fitted slopes and curvatures, and the reduced chi-square of the
    temporal-difference residuals (a truth-free misspecification diagnostic).
    """
    M = len(frames)
    npix = len(coords) ** 2
    n_par = 3 * M - 1
    Atb = [0.0] * n_par
    diffs = []
    r = 0
    for i in range(npix):
        ybar = sum(frames[m][i] for m in range(M)) / M
        for m in range(M):
            dy = frames[m][i] - ybar
            diffs.append(dy)
            row = rows[r]
            r += 1
            for a in range(n_par):
                Atb[a] += row[a] * dy
    sol = solve_linear_system(AtA, Atb)
    ssr = 0.0
    for dy, row in zip(diffs, rows):
        pred = sum(row[a] * sol[a] for a in range(n_par))
        ssr += (dy - pred) ** 2
    chi2 = ssr / (sigma_n ** 2 * (npix * (M - 1) - n_par))
    g, q, dc = sol[0:M], sol[M:2 * M], [0.0] + sol[2 * M:]
    cs = [(math.cos(t), math.sin(t)) for t in thetas]
    cl = [(math.cos(t + lin_offset), math.sin(t + lin_offset)) for t in thetas]
    cleaned = []
    i = 0
    for y in coords:
        for x in coords:
            acc = 0.0
            for m in range(M):
                uq = x * cs[m][0] + y * cs[m][1]
                ul = x * cl[m][0] + y * cl[m][1]
                acc += frames[m][i] - (dc[m] + g[m] * ul + q[m] * uq * uq)
            cleaned.append(acc / M)
            i += 1
    if full:
        return cleaned, g, q, chi2, dc
    return cleaned, g, q, chi2
PLANE_BASIS = (lambda a: 1.0, lambda a: a[0], lambda a: a[1])
PARALLACTIC_TRUTH = {
    "c": [125.0, 118.0, 110.0, 112.0, 120.0, 132.0],
    "g": [40.0, 32.0, 22.0, 26.0, 36.0, 46.0],
    "q": [18.0, 14.0, 10.0, 11.0, 15.0, 20.0],
    "flux_err": [0.030, -0.025, 0.035, -0.030, 0.020, -0.028],
}
def parallactic_sim(rng, thetas, coords, nebula, mismatch=None, sigma_n=1.8):
    """Simulate M frames; 'mismatch' injects physics the solver does not model."""
    tr = PARALLACTIC_TRUTH
    frames = []
    for m, th in enumerate(thetas):
        ct, st = math.cos(th), math.sin(th)
        obs = []
        i = 0
        for y in coords:
            for x in coords:
                u = x * ct + y * st
                bg = tr["c"][m] + tr["g"][m] * u + tr["q"][m] * u * u
                sky = nebula[i]
                if mismatch == "azimuthal_gradient":
                    bg += 0.3 * tr["g"][m] * (-x * st + y * ct)
                elif mismatch == "static_sensor_gradient":
                    bg += 6.0 * x + 4.0 * y
                elif mismatch == "cubic_airmass":
                    bg += 6.0 * u ** 3
                elif mismatch == "flux_norm_error":
                    sky *= 1.0 + tr["flux_err"][m]
                obs.append(sky + bg + rng.gauss(0.0, sigma_n))
                i += 1
        frames.append(obs)
    return frames
def parallactic_scene():
    """The 21 x 21 grid and two-lobed nebula used by the Chapter 4 studies."""
    G = 21
    coords = [-1.0 + 2.0 * i / (G - 1) for i in range(G)]
    nebula = [
        42.0 * math.exp(-(((x - 0.05) / 0.68) ** 2 + ((y - 0.02) / 0.62) ** 2))
        + 18.0 * math.exp(-(((x + 0.40) / 0.45) ** 2 + ((y + 0.20) / 0.42) ** 2))
        for y in coords for x in coords
    ]
    return G, coords, nebula
def parallactic_shape_rmse(cleaned, nebula):
    """RMS error after removing the best-fit constant (the pedestal is unidentifiable)."""
    err = [c - t for c, t in zip(cleaned, nebula)]
    mean_err = sum(err) / len(err)
    return math.sqrt(sum((e - mean_err) ** 2 for e in err) / len(err))
def run_identifiability_study():
    """
    Chapter 4 stress test on a 21x21 grid, M = 6 frames.
    (a) Conditioning and recovered-shape RMSE versus parallactic coverage.
    (b) Shape RMSE and temporal-difference chi-square when the true background
        violates the fitted model (no inverse crime).
    (c) Rank of the model if every frame may have a free 2D linear gradient.
    (d) Repair of the off-vertical gradient by profiling one shared angle.
    'Shape RMSE' removes the best-fit constant first, because the pedestal is
    unidentifiable by construction and is reported separately in Chapter 4.
    """
    G, coords, nebula = parallactic_scene()
    npix = G * G
    def shape_rmse(cleaned):
        return parallactic_shape_rmse(cleaned, nebula)
    rows_dat = []
    for cov in (5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 90.0, 105.0):
        thetas = [math.radians(-0.5 * cov + cov * m / 5.0) for m in range(6)]
        rows, AtA = parallactic_design(thetas, coords)
        ev = scaled_spectrum(AtA)
        cond = ev[-1] / max(ev[0], 1e-300)
        vals = []
        for seed in range(5):
            rng = random.Random(7000 + seed)
            frames = parallactic_sim(rng, thetas, coords, nebula)
            vals.append(shape_rmse(parallactic_recover(frames, thetas, coords, rows, AtA)[0]))
        m_r, ci_r = student_ci95(vals)
        rows_dat.append((cov, cond, math.log10(cond), m_r, ci_r, 1.8 / math.sqrt(6.0)))
    write_dat(
        "ch4_identifiability.dat",
        ["coverage_deg", "cond", "log10_cond", "shape_rmse", "shape_rmse_ci95", "noise_floor"],
        rows_dat,
    )
    thetas = [math.radians(dg) for dg in (-50.0, -28.0, -8.0, 14.0, 35.0, 55.0)]
    rows, AtA = parallactic_design(thetas, coords)
    mismatch = {}
    # Decision rule for the truth-free diagnostic: flag the model when the
    # reduced chi-square exceeds 1 by three of its standard deviations.
    dof = npix * (len(thetas) - 1) - (3 * len(thetas) - 1)
    chi2_flag = 1.0 + 3.0 * math.sqrt(2.0 / dof)
    for case in (None, "azimuthal_gradient", "static_sensor_gradient", "cubic_airmass", "flux_norm_error"):
        rm, ch, base = [], [], []
        for seed in range(8):
            rng = random.Random(7100 + seed)
            frames = parallactic_sim(rng, thetas, coords, nebula, mismatch=case)
            cleaned, _, _, chi2 = parallactic_recover(frames, thetas, coords, rows, AtA)
            rm.append(shape_rmse(cleaned))
            ch.append(chi2)
            # Simple single-stack baseline: subtract a least-squares plane
            stack = [sum(fr[i] for fr in frames) / len(frames) for i in range(npix)]
            xy = [(x, y) for y in coords for x in coords]
            A3 = [[sum(f(a) * g(a) for a in xy) for g in PLANE_BASIS] for f in PLANE_BASIS]
            b3 = [sum(f(a) * stack[i] for i, a in enumerate(xy)) for f in PLANE_BASIS]
            c0, cx, cy = solve_linear_system(A3, b3)
            base.append(shape_rmse([stack[i] - (c0 + cx * a[0] + cy * a[1]) for i, a in enumerate(xy)]))
        n_flag = sum(1 for c in ch if c > chi2_flag)
        mismatch[case or "nominal"] = (
            student_ci95(rm), student_ci95(ch), f"flagged {n_flag}/8",
            "plane-fit baseline", student_ci95(base))
    # (c) free per-frame azimuthal amplitudes: count numerically null directions
    ev_free = scaled_spectrum(parallactic_design(thetas, coords, free_azimuthal=True)[1])
    null_free = sum(1 for v in ev_free if v < 1e-9 * ev_free[-1])
    ev_nom = scaled_spectrum(AtA)
    null_nom = sum(1 for v in ev_nom if v < 1e-9 * ev_nom[-1])
    # (d) one shared off-vertical angle psi, chosen by minimum residual chi-square
    psis = [math.radians(-30.0 + 3.0 * k) for k in range(21)]
    designs = [parallactic_design(thetas, coords, lin_offset=p) for p in psis]
    rep_rm, rep_psi = [], []
    for seed in range(8):
        rng = random.Random(7100 + seed)
        frames = parallactic_sim(rng, thetas, coords, nebula, mismatch="azimuthal_gradient")
        best = None
        for p, (rws, ata) in zip(psis, designs):
            cleaned, _, _, chi2 = parallactic_recover(frames, thetas, coords, rws, ata, lin_offset=p)
            if best is None or chi2 < best[0]:
                best = (chi2, p, cleaned)
        rep_rm.append(shape_rmse(best[2]))
        rep_psi.append(math.degrees(best[1]))
    return {
        "coverage_rows": rows_dat,
        "mismatch": mismatch,
        "chi2_dof": dof,
        "chi2_flag_threshold": chi2_flag,
        "null_directions_nominal": null_nom,
        "null_directions_free_azimuthal": null_free,
        "psi_profile_rmse": student_ci95(rep_rm),
        "psi_profile_angle_deg": student_ci95(rep_psi),
        "psi_true_deg": math.degrees(math.atan(0.3)),
        "psi_grid_step_deg": 3.0,
    }
def run_rejection_background_chain(n_seeds=8, frac=0.02, amp_sigma=12.0, k_rej=4.0, sigma_n=1.8):
    """
    Exercise 9.4: outlier rejection chained with the parallactic background
    solver, on the scene, angles and seeds of run_identifiability_study().
    A fraction 'frac' of all samples is hit by impulses of +amp_sigma*sigma_n.
    Six frames are too few for GESD, and the frames differ by their
    backgrounds, so rejection has to follow a first background fit: at each
    pixel the six background-subtracted values are compared with their median,
    and a sample more than k_rej*sigma_n away is replaced by the median plus
    that frame's fitted background. The solver is then run again (one pass).
    For the matched model and two mismatches, reports the shape RMSE and the
    temporal-difference chi-square in four variants: clean frames; clean
    frames with the rejection step; impulses without rejection; impulses with
    rejection. Also reports the fraction of samples replaced.
    """
    G, coords, nebula = parallactic_scene()
    npix = G * G
    thetas = [math.radians(dg) for dg in (-50.0, -28.0, -8.0, 14.0, 35.0, 55.0)]
    M = len(thetas)
    rows, AtA = parallactic_design(thetas, coords)
    ev = scaled_spectrum(AtA)
    cs = [(math.cos(t), math.sin(t)) for t in thetas]
    us = [[x * c + y * sn for y in coords for x in coords] for c, sn in cs]
    dof = npix * (M - 1) - (3 * M - 1)
    chi2_flag = 1.0 + 3.0 * math.sqrt(2.0 / dof)
    def fit(frames):
        cleaned, _, _, chi2 = parallactic_recover(frames, thetas, coords, rows, AtA, sigma_n=sigma_n)
        return parallactic_shape_rmse(cleaned, nebula), chi2
    def reject_then_fit(frames):
        _, g, q, _, dc = parallactic_recover(frames, thetas, coords, rows, AtA, sigma_n=sigma_n, full=True)
        fixed = [list(fr) for fr in frames]
        n_rep = 0
        for i in range(npix):
            bgm = [dc[m] + g[m] * us[m][i] + q[m] * us[m][i] ** 2 for m in range(M)]
            vals = [frames[m][i] - bgm[m] for m in range(M)]
            med = statistics.median(vals)
            for m in range(M):
                if abs(vals[m] - med) > k_rej * sigma_n:
                    fixed[m][i] = med + bgm[m]
                    n_rep += 1
        rm, chi2 = fit(fixed)
        return rm, chi2, n_rep / float(M * npix)
    out = {
        "condition_number": ev[-1] / ev[0],
        "chi2_flag_threshold": chi2_flag,
        "impulse_fraction": frac,
        "rejection_threshold_sigma": k_rej,
    }
    for case in (None, "azimuthal_gradient", "static_sensor_gradient"):
        acc = {k: [] for k in ("clean_rmse", "clean_chi2", "clean_rej_rmse", "clean_rej_chi2",
                               "clean_rej_frac", "hit_rmse", "hit_chi2", "hit_rej_rmse",
                               "hit_rej_chi2", "hit_rej_frac")}
        for seed in range(n_seeds):
            rng = random.Random(7100 + seed)
            frames = parallactic_sim(rng, thetas, coords, nebula, mismatch=case, sigma_n=sigma_n)
            rm, ch = fit(frames)
            acc["clean_rmse"].append(rm)
            acc["clean_chi2"].append(ch)
            rm, ch, fr = reject_then_fit(frames)
            acc["clean_rej_rmse"].append(rm)
            acc["clean_rej_chi2"].append(ch)
            acc["clean_rej_frac"].append(fr)
            hit_rng = random.Random(7400 + seed)
            hit = [[v + (amp_sigma * sigma_n if hit_rng.random() < frac else 0.0) for v in fr_m]
                   for fr_m in frames]
            rm, ch = fit(hit)
            acc["hit_rmse"].append(rm)
            acc["hit_chi2"].append(ch)
            rm, ch, fr = reject_then_fit(hit)
            acc["hit_rej_rmse"].append(rm)
            acc["hit_rej_chi2"].append(ch)
            acc["hit_rej_frac"].append(fr)
        rep_case = {k: student_ci95(v) for k, v in acc.items()}
        for k in ("clean_chi2", "clean_rej_chi2", "hit_chi2", "hit_rej_chi2"):
            rep_case[k + "_flagged"] = "%d/%d" % (sum(1 for c in acc[k] if c >chi2_flag), n_seeds)
        out[case or "nominal"] = rep_case
    return out
def run_spectral_color_study():
    """
    Chapter 4 stress test: a 3x3 matrix fitted on reddened blackbody stars,
    evaluated on held-out stars and on emission-line spectra, using continuous
    spectral passbands (so the generating model is NOT a 3x3 matrix).
    Error metric: largest absolute chromaticity error among r, g, b (percentage
    points), with chromaticity r = R / (R + G + B) and so on.
    """
    rng = random.Random(3303)
    lam = [400.0 + 5.0 * i for i in range(61)]
    def band(center, width):
        return lambda l: math.exp(-0.5 * ((l - center) / width) ** 2)
    cam = [band(610.0, 45.0), band(535.0, 45.0), band(465.0, 40.0)]
    tgt = [band(600.0, 30.0), band(550.0, 30.0), band(450.0, 25.0)]
    h, c, kB = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    def star_colours(T, ebv):
        ci, ct = [0.0] * 3, [0.0] * 3
        for l in lam:
            lm = l * 1e-9
            photons = (1.0 / lm ** 4) / (math.exp(h * c / (lm * kB * T)) - 1.0)
            photons *= 10.0 ** (-0.4 * 3.1 * ebv * (550.0 / l))
            for k in range(3):
                ci[k] += photons * cam[k](l)
                ct[k] += photons * tgt[k](l)
        return [v / ct[1] for v in ci], [v / ct[1] for v in ct]
    def line_colours(lines):
        ci = [sum(f * l * cam[k](l) for l, f in lines) for k in range(3)]
        ct = [sum(f * l * tgt[k](l) for l, f in lines) for k in range(3)]
        return ci, ct
    def chroma(v):
        s = sum(v)
        return [x / s for x in v]
    def chroma_err(cal, true):
        a, b = chroma(cal), chroma(true)
        return 100.0 * max(abs(a[k] - b[k]) for k in range(3))
    def random_star():
        T = 3000.0 * (10.0 ** rng.uniform(0.0, 1.0))
        return star_colours(T, rng.uniform(0.0, 0.6))
    sun_i, sun_t = star_colours(5778.0, 0.0)
    diag = [sun_t[k] / sun_i[k] for k in range(3)]
    emitters = {
        "hii_region": [(656.3, 2.86), (486.1, 1.0), (500.7, 1.5), (495.9, 0.5)],
        "planetary_nebula": [(656.3, 2.86), (486.1, 1.0), (500.7, 10.0), (495.9, 3.3)],
        "pure_halpha": [(656.3, 1.0)],
    }
    acc = {"stars_matrix": [], "stars_diag": []}
    c_sum = [[0.0] * 3 for _ in range(3)]
    for name in emitters:
        acc[name + "_matrix"] = []
        acc[name + "_diag"] = []
    for _draw in range(20):
        train = [random_star() for _ in range(60)]
        C = []
        for k in range(3):
            AtA = [[sum(ci[a] * ci[b] for ci, _ in train) for b in range(3)] for a in range(3)]
            Atb = [sum(ci[a] * ct[k] for ci, ct in train) for a in range(3)]
            C.append(solve_linear_system(AtA, Atb))
        for a in range(3):
            for b in range(3):
                c_sum[a][b] += C[a][b] / 20.0
        held = [random_star() for _ in range(60)]
        e_mat = [chroma_err([sum(C[r][j] * ci[j] for j in range(3)) for r in range(3)], ct) for ci, ct in held]
        e_dia = [chroma_err([diag[r] * ci[r] for r in range(3)], ct) for ci, ct in held]
        acc["stars_matrix"].append(sum(e_mat) / len(e_mat))
        acc["stars_diag"].append(sum(e_dia) / len(e_dia))
        for name, lines in emitters.items():
            ci, ct = line_colours(lines)
            acc[name + "_matrix"].append(chroma_err([sum(C[r][j] * ci[j] for j in range(3)) for r in range(3)], ct))
            acc[name + "_diag"].append(chroma_err([diag[r] * ci[r] for r in range(3)], ct))
    out = {k: student_ci95(v) for k, v in acc.items()}
    out["mean_fitted_matrix"] = [[round(v, 3) for v in row] for row in c_sum]
    out["diagonal_gains"] = [round(v, 3) for v in diag]
    return out
def proper_coadd_1d(frames, fks, var_bg):
    """
    1D proper coadd (Eq. 3.8, conjugated OTFs, equal F_m and sigma_m^2 = var_bg).
    Returns R and den[k] = F_R * |P_R_hat(k)|, the real transfer function of A.
    """
    n = len(frames[0])
    den = [math.sqrt(sum(abs(fk[k]) ** 2 for fk in fks) / var_bg) for k in range(n)]
    num = [0j] * n
    for fk, fr in zip(fks, frames):
        ff = fft1d(fr)
        for k in range(n):
            num[k] += fk[k].conjugate() * ff[k] / var_bg
    R = [v.real for v in fft1d([num[k] / den[k] for k in range(n)], inverse=True)]
    return R, den
COADD_FWHMS = [2.0, 2.3, 2.6, 2.9, 3.2, 3.6]
def run_coadd_whiteness_check(n_seeds=20):
    """Blank-sky check of Property 1: variance and lag-1/lag-2 autocorrelation of R."""
    n, sky, sigma_rd = 128, 25.0, 2.0
    var_bg = sky + sigma_rd ** 2
    fks = [fft1d(make_moffat_kernel_1d(n, fw, 3.0)) for fw in COADD_FWHMS]
    v, l1, l2 = [], [], []
    for sd in range(n_seeds):
        rng = random.Random(9500 + sd)
        frames = [[sample_poisson(sky, rng) + rng.gauss(0.0, sigma_rd) - sky for _ in range(n)] for _ in fks]
        R, _ = proper_coadd_1d(frames, fks, var_bg)
        var = sum(x * x for x in R) / n
        v.append(var)
        l1.append(sum(R[i] * R[(i + 1) % n] for i in range(n)) / (n * var))
        l2.append(sum(R[i] * R[(i + 2) % n] for i in range(n)) / (n * var))
    return {"variance": student_ci95(v), "lag1_autocorr": student_ci95(l1), "lag2_autocorr": student_ci95(l2)}
def coadd_restoration_trial(seed, star_scale, n_iters=800):
    """
    One multi-frame restoration trial (Chapter 5 likelihood audit).
    Six background-subtracted frames of one scene (Moffat seeing 2.0-3.6 px,
    sky 25 e-, read noise 2 e-) are restored five ways, all unregularized and
    scored at their oracle-best iteration, so the data term (and, unavoidably,
    its natural iteration) is the only difference:
      G: Gaussian likelihood on the proper coadd R (FISTA non-negative LS),
      Gm: the same Gaussian objective minimized by the multiplicative ISRA
          iteration (to separate the data term from the iteration path),
      Q: moment-matched quasi-Poisson RL on the pedestal-shifted coadd,
      Qb: the same shifted data with the pedestal kept in the forward model,
          so that S >= 0 is enforced as it is for G and J,
      J: joint Poisson EM on the individual frames (shifted by sky + read var).
    """
    rng = random.Random(seed)
    n = 128
    src = [0.0] * n
    for i in range(n):
        src[i] += 35.0 * math.exp(-((i - 90.0) / 11.0) ** 2)
        src[i] += star_scale * 260.0 * math.exp(-((i - 42.0) / 0.65) ** 2)
        src[i] += star_scale * 195.0 * math.exp(-((i - 45.5) / 0.65) ** 2)
        src[i] += star_scale * 180.0 * math.exp(-((i - 18.0) / 0.65) ** 2)
    M = len(COADD_FWHMS)
    sky, sigma_rd = 25.0, 2.0
    var_bg = sky + sigma_rd ** 2
    fks = [fft1d(make_moffat_kernel_1d(n, fw, 3.0)) for fw in COADD_FWHMS]
    frames = []
    for fk in fks:
        mu = conv_fk(src, fk)
        frames.append([
            sample_poisson(max(mu[i], 0.0) + sky, rng) + rng.gauss(0.0, sigma_rd) -sky
            for i in range(n)
        ])
    R, den = proper_coadd_1d(frames, fks, var_bg)
    fA = [complex(v) for v in den]
    F_R = den[0]
    def score(est):
        rmse = math.sqrt(sum((est[i] - src[i]) ** 2 for i in range(n)) / n)
        star = sum(est[14:23]) / sum(src[14:23]) - 1.0
        neb = sum(est[70:111]) / sum(src[70:111]) - 1.0
        return rmse, 100.0 * star, 100.0 * neb
    def track(best, est, it):
        sc = score(est)
        return (sc, it) if sc[0] < best[0][0] else best
    start = ((1e30, 0.0, 0.0), 0)
    # G: FISTA on 0.5 * ||R - A S||^2 subject to S >= 0 (Gaussian, unit variance)
    L = F_R * F_R
    x = [0.0] * n
    z = [0.0] * n
    t = 1.0
    best_g = start
    for it in range(1, n_iters + 1):
        az = conv_fk(z, fA)
        grad = corr_fk([az[i] - R[i] for i in range(n)], fA)
        x_new = [max(0.0, z[i] - grad[i] / L) for i in range(n)]
        t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        z = [x_new[i] + ((t - 1.0) / t_new) * (x_new[i] - x[i]) for i in range(n)]
        x, t = x_new, t_new
        best_g = track(best_g, x, it)
    # Q: RL on y = R / a_eff + B0 with kernel P_R (first two moments matched only)
    a_eff = 1.0 / (F_R * var_bg)
    B0 = 1.0 / (a_eff * a_eff)
    gain = F_R / a_eff
    # Gm: ISRA for the same Gaussian objective. Least squares is invariant to
    # adding one constant to data and model, so shift both by 1/a_eff > 0.
    shift = 1.0 / a_eff
    aty = corr_fk([R[i] + shift for i in range(n)], fA)
    sm = [max(1.0, sum(R) / (n * F_R))] * n
    best_gm = start
    for it in range(1, n_iters + 1):
        asm = conv_fk(sm, fA)
        den_m = corr_fk([asm[i] + shift for i in range(n)], fA)
        sm = [max(1e-9, sm[i] * aty[i] / den_m[i]) for i in range(n)]
        best_gm = track(best_gm, sm, it)
    y = [max(1e-3, R[i] / a_eff + B0) for i in range(n)]
    fPR = [complex(v / F_R) for v in den]
    xt = [sum(y) / n] * n
    best_q = start
    for it in range(1, n_iters + 1):
        hx = conv_fk(xt, fPR)
        corr = corr_fk([y[i] / max(hx[i], 1e-9) for i in range(n)], fPR)
        xt = [max(1e-9, xt[i] * corr[i]) for i in range(n)]
        best_q = track(best_q, [(v - B0) / gain for v in xt], it)
    # Qb: identical data y, but model gain * (P_R * S) + B0 with S >= 0
    sb = [max(1.0, sum(y) / n - B0)] * n
    best_qb = start
    for it in range(1, n_iters + 1):
        hx = conv_fk(sb, fPR)
        corr = corr_fk([y[i] / (hx[i] + B0) for i in range(n)], fPR)
        sb = [max(1e-9, sb[i] * corr[i]) for i in range(n)]
        best_qb = track(best_qb, [v / gain for v in sb], it)
    # J: joint EM on the frames, Poisson model for d_m = y_m + sky + sigma_rd^2
    data = [[max(0.0, fr[i] + var_bg) for i in range(n)] for fr in frames]
    s = [max(1.0, sum(sum(fr) for fr in frames) / (M * n))] * n
    best_j = start
    for it in range(1, n_iters + 1):
        acc = [0.0] * n
        for fk, d in zip(fks, data):
            mu = conv_fk(s, fk)
            back = corr_fk([d[i] / (mu[i] + var_bg) for i in range(n)], fk)
            for i in range(n):
                acc[i] += back[i]
        s = [max(1e-9, s[i] * acc[i] / M) for i in range(n)]
        best_j = track(best_j, s, it)
    return {"G": best_g, "Gm": best_gm, "Q": best_q, "Qb": best_qb, "J": best_j}
def run_likelihood_audit(n_seeds=5, n_iters=800):
    """Aggregate coadd_restoration_trial over seeds for faint and bright stars."""
    out = {"whiteness": run_coadd_whiteness_check()}
    for label, scale in (("faint", 1.0), ("bright", 20.0)):
        trials = [coadd_restoration_trial(9000 + sd, scale, n_iters) for sd in range(n_seeds)]
        res = {}
        for meth in ("G", "Gm", "Q", "Qb", "J"):
            res[meth + "_rmse"] = student_ci95([tr[meth][0][0] for tr in trials])
            res[meth + "_star_bias_pct"] = student_ci95([tr[meth][0][1] for tr in trials])
            res[meth + "_neb_bias_pct"] = student_ci95([tr[meth][0][2] for tr in trials])
            res[meth + "_best_iter"] = sum(tr[meth][1] for tr in trials) / len(trials)
            res[meth + "_runs_at_cap"] = sum(1 for tr in trials if tr[meth][1] >=n_iters)
        res["paired_Gm_over_G"] = student_ci95([tr["Gm"][0][0] / tr["G"][0][0] for tr in trials])
        res["paired_Q_over_G"] = student_ci95([tr["Q"][0][0] / tr["G"][0][0] for tr in trials])
        res["paired_Qb_over_Gm"] = student_ci95([tr["Qb"][0][0] / tr["Gm"][0][0] for tr in trials])
        res["paired_J_over_Gm"] = student_ci95([tr["J"][0][0] / tr["Gm"][0][0] for tr in trials])
        res["paired_Q_over_Qb"] = student_ci95([tr["Q"][0][0] / tr["Qb"][0][0] for tr in trials])
        res["paired_Qb_over_G"] = student_ci95([tr["Qb"][0][0] / tr["G"][0][0] for tr in trials])
        res["paired_J_over_G"] = student_ci95([tr["J"][0][0] / tr["G"][0][0] for tr in trials])
        out[label] = res
    return out
def run_deconv_robustness_study(n_seeds=24, n_mismatch=6, n_iters=120):
    """
    Chapter 5 robustness of the single-frame benchmark.
    (a) Seed spread: the headline scene with fresh noise seeds; multiresolution
        RL at a fixed iteration count versus plain RL at its oracle-best one.
    (b) PSF mismatch (no inverse crime): data blurred by a Moffat (FWHM 2.6 px,
        beta 3) restored with deliberately wrong PSF models; paired differences
        against the correct model on the same seeds, plus the reduced chi-square
        computed with the *assumed* PSF and a noiseless systematic-error run.
    """
    n = 128
    sg = 2.6 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    gk = [math.exp(-0.5 * ((i if i <= n // 2 else i - n) / sg) ** 2) for i in range(n)]
    gs = sum(gk)
    wrong = {
        "gaussian_same_fwhm": [v / gs for v in gk],
        "moffat_fwhm_plus15pct": make_moffat_kernel_1d(n, 2.6 * 1.15, 3.0),
        "moffat_fwhm_minus13pct": make_moffat_kernel_1d(n, 2.6 * 0.87, 3.0),
        "moffat_beta_4p5": make_moffat_kernel_1d(n, 2.6, 4.5),
    }
    def rmse(est, truth):
        return math.sqrt(sum((est[i] - truth[i]) ** 2 for i in range(n)) / n)
    def chi2(est, psf, obs, sigma_rd):
        hx = convolve_circular_1d(est, psf)
        return sum((hx[i] - obs[i]) ** 2 / (hx[i] + sigma_rd ** 2) for i in range(n)) / n
    ms, rl_oracle, ratio, chi_ok, wins = [], [], [], [], 0
    star_px = (17, 18, 19, 41, 42, 43, 45, 46) # cores of the three stars
    peak_ratio, admitted = [], []
    d_rmse = {k: [] for k in wrong}
    d_chi = {k: [] for k in wrong}
    for sd in range(n_seeds):
        truth, psf, obs, _, sigma_rd = build_deconv_benchmark_scene(seed=6100 + sd)
        x_ms, _, norms = run_multires_rl_1d(obs, psf, k_sig=3.5, n_iters=n_iters, sigma_rd=sigma_rd)
        _, hist, _ = run_multires_rl_1d(obs, psf, k_sig=0.0, n_iters=n_iters, sigma_rd=sigma_rd)
        r_ms = rmse(x_ms, truth)
        # restored height of the brighter binary component, and whether any
        # star core exceeded the threshold at the finest starlet scale
        peak_ratio.append(max(x_ms[40:44]) / max(truth[40:44]))
        _, snr = multires_support_1d(obs, norms, 3.5, sigma_rd)
        admitted.append(any(snr[0][i] > 3.5 for i in star_px))
        r_rl = min(rmse(h, truth) for h in hist)
        c_ms = chi2(x_ms, psf, obs, sigma_rd)
        ms.append(r_ms)
        rl_oracle.append(r_rl)
        ratio.append(r_ms / r_rl)
        chi_ok.append(c_ms)
        wins += 1 if r_ms < r_rl else 0
        if sd >= n_mismatch:
            continue
        for name, wpsf in wrong.items():
            xw, _, _ = run_multires_rl_1d(obs, wpsf, k_sig=3.5, n_iters=n_iters, sigma_rd=sigma_rd)
            d_rmse[name].append(rmse(xw, truth) - r_ms)
            d_chi[name].append(chi2(xw, wpsf, obs, sigma_rd) - c_ms)
    # Noiseless data isolate the systematic error of each PSF model
    truth, psf, _, _, sigma_rd = build_deconv_benchmark_scene()
    clean_obs = convolve_circular_1d(truth, psf)
    noiseless = {}
    for name, wpsf in [("correct", psf)] + list(wrong.items()):
        xw, _, _ = run_multires_rl_1d(clean_obs, wpsf, k_sig=3.5, n_iters=n_iters, sigma_rd=sigma_rd)
        noiseless[name] = (rmse(xw, truth), max(xw[40:44]) / max(truth[40:44]))
    sup0, snr0 = multires_support_1d(clean_obs, norms, 3.5, sigma_rd)
    x_plain, _, _ = run_multires_rl_1d(clean_obs, psf, k_sig=0.0, n_iters=n_iters, sigma_rd=sigma_rd)
    noiseless["plain_rl_correct_psf"] = (rmse(x_plain, truth), max(x_plain[40:44]) /max(truth[40:44]))
    # the worked-example realization carried on to 300 iterations
    _, _, obs_h, _, _ = build_deconv_benchmark_scene()
    x300, _, _ = run_multires_rl_1d(obs_h, psf, k_sig=3.5, n_iters=300, sigma_rd=sigma_rd)
    x120, _, _ = run_multires_rl_1d(obs_h, psf, k_sig=3.5, n_iters=n_iters, sigma_rd=sigma_rd)
    ms_in = [r for r, a in zip(ms, admitted) if a]
    ms_out = [r for r, a in zip(ms, admitted) if not a]
    return {
        "seed_ms_rmse": student_ci95(ms),
        "seed_oracle_rl_rmse": student_ci95(rl_oracle),
        "seed_ratio_ms_over_oracle_rl": student_ci95(ratio),
        "seed_ms_wins": (wins, n_seeds),
        "n_seeds": n_seeds,
        "seed_ms_sd": statistics.stdev(ms),
        "seed_oracle_rl_sd": statistics.stdev(rl_oracle),
        "seed_chi2_sd": statistics.stdev(chi_ok),
        "first_six_pairs_ms_rl": [(round(a, 2), round(b, 2)) for a, b in zip(ms[:6], rl_oracle[:6])],
        "first_six_paired_ratio": student_ci95([a / b for a, b in zip(ms[:6], rl_oracle[:6])]),
        "first_six_ms": student_ci95(ms[:6]),
        "first_six_rl": student_ci95(rl_oracle[:6]),
        "headline_seed_ms_rmse_at_300_iters": rmse(x300, truth),
        "headline_seed_peak_ratio": max(x120[40:44]) / max(truth[40:44]),
        "seed_peak_ratio_min_mean_max_sd": (min(peak_ratio), sum(peak_ratio) /n_seeds,
                                            max(peak_ratio), statistics.stdev(peak_ratio)),
        "seeds_with_a_star_core_in_finest_support": (sum(admitted), n_seeds),
        "mean_ms_rmse_with_and_without_star_in_finest_support": (
            sum(ms_in) / max(len(ms_in), 1), sum(ms_out) / max(len(ms_out), 1)),
        "noiseless_star_core_finest_coeff_sigma": (
            max(snr0[0][17:20]), max(snr0[0][41:44]), max(snr0[0][45:47])),
        "noiseless_support_sizes_by_scale": [sum(pl) for pl in sup0],
        "seed_ms_chi2": student_ci95(chi_ok),
        "paired_delta_rmse": {k: student_ci95(v) for k, v in d_rmse.items()},
        "paired_delta_chi2": {k: student_ci95(v) for k, v in d_chi.items()},
        "noiseless_rmse_and_peak_ratio": noiseless,
    }
def run_heldout_scene_study(n_scenes=8):
    """
    Chapter 5 generalization check: random scenes (3-5 stars, one nebula) never
    used to choose k_sig or the iteration count. Compares multiresolution RL at
    a fixed 120 iterations against plain RL stopped at its oracle-best iteration.
    """
    n = 128
    psf = make_moffat_kernel_1d(n, 2.6, 3.0)
    ratios, wins = [], 0
    ms_all, rl_all = [], []
    for sc in range(n_scenes):
        rng = random.Random(8200 + sc)
        truth = [25.0] * n
        for _ in range(rng.randint(3, 5)):
            pos, amp = rng.uniform(10.0, 118.0), rng.uniform(80.0, 400.0)
            for i in range(n):
                truth[i] += amp * math.exp(-((i - pos) / 0.65) ** 2)
        pos, wid, amp = rng.uniform(30.0, 98.0), rng.uniform(6.0, 14.0), rng.uniform(20.0, 60.0)
        for i in range(n):
            truth[i] += amp * math.exp(-((i - pos) / wid) ** 2)
        blurred = convolve_circular_1d(truth, psf)
        obs = [max(1.0, sample_poisson(v, rng) + rng.gauss(0.0, 2.0)) for v in blurred]
        x_ms, _, _ = run_multires_rl_1d(obs, psf, k_sig=3.5, n_iters=120, sigma_rd=2.0)
        _, hist_rl, _ = run_multires_rl_1d(obs, psf, k_sig=0.0, n_iters=120, sigma_rd=2.0)
        rm_ms = math.sqrt(sum((x_ms[i] - truth[i]) ** 2 for i in range(n)) / n)
        rm_rl = min(math.sqrt(sum((xr[i] - truth[i]) ** 2 for i in range(n)) / n)for xr in hist_rl)
        ms_all.append(rm_ms)
        rl_all.append(rm_rl)
        ratios.append(rm_ms / rm_rl)
        wins += 1 if rm_ms < rm_rl else 0
    return {
        "ms_rmse": student_ci95(ms_all), "oracle_rl_rmse": student_ci95(rl_all),
        "ratio_ms_over_oracle_rl": student_ci95(ratios), "ms_wins": wins, "n_scenes": n_scenes,
    }
def run_nullspace_demo():
    """
    Chapter 5: a reconstruction plus a Nyquist ripple h with H h ~ 0 fits the
    data almost equally well, so the forward residual cannot certify features.
    Also counts chance exceedances of |z| > 3 on a 60-megapixel frame.
    """
    truth, psf, obs, _, sigma_rd = build_deconv_benchmark_scene()
    n = len(truth)
    x, _, _ = run_multires_rl_1d(obs, psf, k_sig=3.5, n_iters=120, sigma_rd=sigma_rd)
    amp = 8.0
    xh = [x[i] + amp * (1.0 if i % 2 == 0 else -1.0) for i in range(n)]
    def chi2(est):
        hx = convolve_circular_1d(est, psf)
        return sum((hx[i] - obs[i]) ** 2 / (hx[i] + sigma_rd ** 2) for i in range(n)) / n
    def rmse(est):
        return math.sqrt(sum((est[i] - truth[i]) ** 2 for i in range(n)) / n)
    otf_nyq = abs(sum(psf[i] * (1.0 if i % 2 == 0 else -1.0) for i in range(n)))
    p3 = math.erfc(3.0 / math.sqrt(2.0))
    return {
        "otf_at_nyquist": otf_nyq,
        "chi2_base": chi2(x), "chi2_with_ripple": chi2(xh),
        "rmse_base": rmse(x), "rmse_with_ripple": rmse(xh),
        "chance_3sigma_per_60Mpx": 60.0e6 * p3,
        "bonferroni_z_60Mpx": t_quantile_approx(1.0 - 0.05 / (2.0 * 60.0e6), 1e9),
    }
def run_sure_bias_audit(n_seeds=300):
    """
    Chapter 6 audit: bias of three different 'SURE' risk estimates on 4-level
    Haar soft-thresholding (N = 1024), relative to the true detail-band MSE.
      exact : white Gaussian noise of known variance (Stein's theorem).
      gat_* : Poisson-Gaussian counts after the GAT, Gaussian SURE with
                    sigma = 1 assumed (approximate: variance != 1, heavy-tailed).
      *_gauss_control: Gaussian noise with the same per-pixel variances as the
                    GAT data, isolating the variance error from the non-Gaussian
                    shape of the transformed noise.
      *_symmetrized: the GAT data with skewness removed (signs randomized).
      exact_on_gat_scene: unit Gaussian noise on the GAT scene (Stein exact).
      corr_naive : correlated Gaussian noise, white-noise SURE (wrong).
      corr_aware : same data, covariance-aware SURE with tr(Sigma J).
    Returns relative bias (%) at tau = 1.5 and the excess true risk (%) of the
    tau each estimator selects, both with 95% confidence half-widths.
    """
    N, levels = 1024, 4
    taus = [0.25 * k for k in range(1, 18)]
    def details(vec):
        _, d = haar_dwt(vec, levels=levels)
        return d
    def soft(w, tau):
        return math.copysign(abs(w) - tau, w) if abs(w) > tau else 0.0
    def evaluate(d_obs, d_true, level_var):
        """Per tau: (true MSE, SURE using level_var as the noise variance model)."""
        ncoef = sum(len(d) for d in d_obs)
        mean_v = sum(level_var[j] * len(d_obs[j]) for j in range(levels)) / ncoef
        res = []
        for tau in taus:
            mse = resid = pen = 0.0
            nsurv = 0
            for j in range(levels):
                vj = level_var[j]
                for wo, wt in zip(d_obs[j], d_true[j]):
                    wh = soft(wo, tau)
                    mse += (wh - wt) ** 2
                    resid += (wh - wo) ** 2
                    if wh != 0.0:
                        pen += vj
                        nsurv += 1
            res.append((mse / ncoef, resid / ncoef - mean_v + 2.0 * pen / ncoef, nsurv / ncoef))
        return res
    def summarize(runs):
        i15 = taus.index(1.5)
        mean_mse = sum(r[i15][0] for r in runs) / len(runs)
        bias = [100.0 * (r[i15][1] - r[i15][0]) / mean_mse for r in runs]
        excess = []
        for r in runs:
            pick = min(range(len(taus)), key=lambda k: r[k][1])
            excess.append(100.0 * (r[pick][0] / min(v[0] for v in r) - 1.0))
        return student_ci95(bias), student_ci95(excess)
    clean = []
    for i in range(N):
        xx = i / float(N)
        clean.append(
            12.0 * math.exp(-((xx - 0.35) / 0.12) ** 2) + 7.0 * math.exp(-((xx -0.68) / 0.08) ** 2)
            + 28.0 * math.exp(-((xx - 0.20) / 0.008) ** 2) + 22.0 * math.exp(-((xx -0.52) / 0.008) ** 2)
        )
    d_clean = details(clean)
    white = [1.0] * levels
    out = {}
    runs = []
    for sd in range(n_seeds):
        rng = random.Random(6600 + sd)
        runs.append(evaluate(details([v + rng.gauss(0.0, 1.0) for v in clean]), d_clean, white))
    out["exact"] = summarize(runs)
    # Correlated noise: white noise through [1, 2, 1]/4, rescaled to unit variance
    acov = {0: 1.0, 1: 2.0 / 3.0, 2: 1.0 / 6.0}
    corr_var = []
    for j in range(1, levels + 1):
        half = 1 << (j - 1)
        g = [1.0] * half + [-1.0] * half
        v = sum(g[a] * g[b] * acov.get(abs(a - b), 0.0) for a in range(2 * half) for b in range(2 * half))
        corr_var.append(v / (2 * half))
    runs_naive, runs_aware = [], []
    norm = math.sqrt(0.375)
    for sd in range(n_seeds):
        rng = random.Random(6700 + sd)
        wn = [rng.gauss(0.0, 1.0) for _ in range(N)]
        noise = [(0.25 * wn[i - 1] + 0.5 * wn[i] + 0.25 * wn[(i + 1) % N]) / norm for i in range(N)]
        d_obs = details([clean[i] + noise[i] for i in range(N)])
        runs_naive.append(evaluate(d_obs, d_clean, white))
        runs_aware.append(evaluate(d_obs, d_clean, corr_var))
    out["corr_naive"] = summarize(runs_naive)
    out["corr_aware"] = summarize(runs_aware)
    out["corr_level_var"] = corr_var
    # GAT domain: piecewise-constant faint scene, target is E[f_GAT(z)] per level
    lam_levels = [0.2 + 5.8 * (k / 15.0) ** 2 for k in range(16)]
    for label, sigma_rd, scale in (("gat_faint_rd2", 2.0, 1.0), ("gat_faint_rd0p5", 0.5, 1.0), ("gat_bright_rd2", 2.0, 40.0)):
        n_q = 81
        dg = 12.0 * sigma_rd / n_q
        nodes = [-6.0 * sigma_rd + (j + 0.5) * dg for j in range(n_q)]
        probs = [dg * math.exp(-0.5 * (g / sigma_rd) ** 2) / (math.sqrt(2.0 * math.pi) * sigma_rd) for g in nodes]
        targets, variances = [], []
        for lam0 in lam_levels:
            lam_t = lam0 * scale
            kmax = int(lam_t + 12.0 * math.sqrt(lam_t) + 25.0)
            pk = math.exp(-lam_t)
            m1 = m2 = m3 = m4 = clamp = 0.0
            for k in range(kmax):
                if pk > 1e-18:
                    for g, gp in zip(nodes, probs):
                        f = gat_forward(k + g, 1.0, sigma_rd)
                        m1 += pk * gp * f
                        m2 += pk * gp * f * f
                        m3 += pk * gp * f ** 3
                        m4 += pk * gp * f ** 4
                    # probability that the argument of the square root is clipped at zero
                    clamp += pk * 0.5 * math.erfc((k + 0.375 + sigma_rd ** 2) / (sigma_rd * math.sqrt(2.0)))
                pk *= lam_t / (k + 1)
            targets.append(m1)
            var = m2 - m1 * m1
            variances.append(var)
            if lam0 == lam_levels[0] and scale == 1.0:
                c3 = m3 - 3.0 * m1 * m2 + 2.0 * m1 ** 3
                c4 = m4 - 4.0 * m1 * m3 + 6.0 * m1 * m1 * m2 - 3.0 * m1 ** 4
                out[label + "_moments_at_lam0p2"] = {
                    "variance": var, "skewness": c3 / var ** 1.5, "excess_kurtosis":c4 / (var * var) - 3.0,
                    "clamped_fraction": clamp}
        idx_map, k, pos = [], 0, 0
        block = (5, 7, 9)
        while len(idx_map) < N:
            idx_map.extend([k % 16] * block[pos % 3])
            k += 5
            pos += 1
        idx_map = idx_map[:N]
        d_target = details([targets[k] for k in idx_map])
        runs = []
        for sd in range(n_seeds):
            rng = random.Random(6800 + sd)
            y = [gat_forward(sample_poisson(lam_levels[k] * scale, rng) + rng.gauss(0.0, sigma_rd), 1.0, sigma_rd)
                 for k in idx_map]
            runs.append(evaluate(details(y), d_target, white))
        out[label] = summarize(runs)
        out[label + "_mean_var"] = sum(variances[k] for k in idx_map) / N
        if scale == 1.0:
            runs_c = []
            for sd in range(n_seeds):
                rng = random.Random(6900 + sd)
                y = [targets[k] + rng.gauss(0.0, math.sqrt(variances[k])) for k in idx_map]
                runs_c.append(evaluate(details(y), d_target, white))
            out[label + "_gauss_control"] = summarize(runs_c)
            i15 = taus.index(1.5)
            mse15 = sum(r[i15][0] for r in runs_c) / len(runs_c)
            f15 = sum(r[i15][2] for r in runs_c) / len(runs_c)
            mv = out[label + "_mean_var"]
            out[label + "_gauss_control_at_tau1p5"] = {
                "true_mse": mse15, "surviving_fraction": f15,
                "predicted_bias_pct": 100.0 * (mv - 1.0) * (1.0 - 2.0 * f15) / mse15}
            if label == "gat_faint_rd2":
                # Same GAT data with the sign of each pixel's deviation from its
                # mean randomized: skewness removed, variance and kurtosis kept.
                runs_s, runs_e = [], []
                for sd in range(n_seeds):
                    rng = random.Random(6800 + sd)
                    y = [gat_forward(sample_poisson(lam_levels[k] * scale, rng) + rng.gauss(0.0, sigma_rd), 1.0, sigma_rd)
                         for k in idx_map]
                    rs = random.Random(7900 + sd)
                    ys = [targets[k] + (yy - targets[k]) * (1.0 if rs.random() < 0.5 else -1.0)
                          for yy, k in zip(y, idx_map)]
                    runs_s.append(evaluate(details(ys), d_target, white))
                    re = random.Random(7950 + sd)
                    runs_e.append(evaluate(details([targets[k] + re.gauss(0.0, 1.0)for k in idx_map]), d_target, white))
                out[label + "_symmetrized"] = summarize(runs_s)
                out["exact_on_gat_scene"] = summarize(runs_e)
    return out
def run_memory_model(M=400, tile=320, n_psf=5):
    """
    Chapter 8 peak host-memory model for one coaddition tile (bytes -> MiB).
    The pixel stack is needed for per-pixel outlier rejection; FFT work arrays
    are transient but must coexist with it at the peak.
    """
    px = tile * tile
    stack = M * px * (4 + 4 + 2) # float32 flux + float32 variance + uint16 mask
    fft_work = px * (16 + 16) # one frame: complex128 image FFT + complex128 OTF
    accum = px * (16 + 8) # complex128 numerator + float64 denominator
    psf = n_psf * 33 * 33 * 4 + n_psf * px * 4 # eigen-PSF stamps + coefficient maps
    bg_cov = px * (4 + 4 + 2) # background model, coverage, output mask
    total = stack + fft_work + accum + psf + bg_cov
    mib = 1024.0 * 1024.0
    budget = 4.0 * 1024.0 * mib
    return {
        "stack_MiB": stack / mib, "work_MiB": (total - stack) / mib, "tile_total_MiB": total / mib,
        "tiles_in_4GiB_no_headroom": int(budget // total),
        "tiles_in_4GiB_25pct_headroom": int((0.75 * budget) // total),
        "flux_var_only_MiB": M * px * 8 / mib,
        "gpu_batched_fft_complex64_MiB": M * px * 8 / mib,
    }
def run_adjoint_check_2d(n=24, n_modes=3):
    """
    Chapter 5 / Exercise 5.8: adjoint identity <H S, r> = <S, H^T r> for a
    spatially varying PSF H S = sum_j a_j (psi_j * S) on an n x n periodic
    grid, by direct summation with random kernels, coefficient maps and data.
    """
    rng = random.Random(4242)
    half = 2
    offs = [(dy, dx) for dy in range(-half, half + 1) for dx in range(-half, half +1)]
    psis = [{o: rng.uniform(-1.0, 1.0) for o in offs} for _ in range(n_modes)]
    amaps = [[[rng.uniform(-1.0, 1.0) for _ in range(n)] for _ in range(n)] for _ in range(n_modes)]
    S = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]
    r = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]
    def conv(psi, img, flip):
        out = [[0.0] * n for _ in range(n)]
        sgn = -1 if flip else 1
        for y in range(n):
            for x in range(n):
                acc = 0.0
                for (dy, dx), w in psi.items():
                    acc += w * img[(y - sgn * dy) % n][(x - sgn * dx) % n]
                out[y][x] = acc
        return out
    HS = [[0.0] * n for _ in range(n)]
    HTr = [[0.0] * n for _ in range(n)]
    for psi, a in zip(psis, amaps):
        c = conv(psi, S, flip=False)
        ar = [[a[y][x] * r[y][x] for x in range(n)] for y in range(n)]
        ct = conv(psi, ar, flip=True)
        for y in range(n):
            for x in range(n):
                HS[y][x] += a[y][x] * c[y][x]
                HTr[y][x] += ct[y][x]
    lhs = sum(HS[y][x] * r[y][x] for y in range(n) for x in range(n))
    rhs = sum(S[y][x] * HTr[y][x] for y in range(n) for x in range(n))
    return {"lhs": lhs, "rhs": rhs, "relative_difference": abs(lhs - rhs) / abs(lhs)}
def run_stress_tests():
    """Run every critique-driven stress test and return a nested report dict."""
    return {
        "variance_audit": run_variance_audit(),
        "identifiability": run_identifiability_study(),
        "rejection_background_chain": run_rejection_background_chain(),
        "spectral_color": run_spectral_color_study(),
        "likelihood_audit": run_likelihood_audit(),
        "deconv_robustness": run_deconv_robustness_study(),
        "heldout_scenes": run_heldout_scene_study(),
        "nullspace": run_nullspace_demo(),
        "sure_bias": run_sure_bias_audit(),
        "adjoint_2d": run_adjoint_check_2d(),
        "memory_model": run_memory_model(),
        "memory_model_M1000": run_memory_model(M=1000),
    }
def main():
    ensure_data_dir()
    print("=== MERIDIAN Textbook Numerical Verification Report ===\n")
    r1 = run_chapter1()
    print("[Chapter 1: Sensor & PSF Physics]")
    for k, v in r1.items():
        print(f" {k:24s} = {v:.6g}")
    r23 = run_chapter2_and_3()
    print("\n[Chapters 2 & 3: CRLB, Proper Coaddition, GESD & Robust IRLS]")
    for k, v in r23.items():
        print(f" {k:34s} = {v}")
    r4 = run_chapter4()
    print("\n[Chapter 4: Wide-Field 2D Rotating-Skyglow Separation & 3x3 SPCC]")
    for k, v in r4.items():
        print(f" {k:24s} = {v}")
    r5 = run_chapter5()
    print("\n[Chapter 5: Multiresolution RL-MAP vs Unregularized RL]")
    for k, v in r5.items():
        print(f" {k:26s} = {v:.6g}")
    r6 = run_chapter6()
    print("\n[Chapter 6: GAT Variance Stabilization & Global/Per-Scale SURE]")
    for k, v in r6.items():
        print(f" {k:26s} = {v}")
    r7 = run_chapter7()
    print("\n[Chapter 7: Dynamic Range & SNR-Gated Stretch]")
    for k, v in r7.items():
        print(f" {k:28s} = {v:.6g}")
    rd = run_budget_dial()
    print("\n[Section 5.6: iteration budget against error (single Poisson frames;Fig. 5.3)]")
    print(" worked-example realization:")
    print(f" fwhm_obs = {rd['fwhm_obs']:.4f} px, obs_rmse = {rd['obs_rmse']:.4f}, obs_bg = {rd['obs_bg']:.4f}")
    for row in rd["dial_rows"]:
        print(f" eta={row[0]:.2f} it={row[1]:3d} | plain RL: gain={row[2]:.2f}x rmse={row[3]:.2f} bg={row[4]:.2f} | multires RL: gain={row[5]:.2f}x rmse={row[6]:.2f} bg={row[7]:.2f}")
    print(f" mean over {rd['n_seeds']} seeds (95% half-widths in brackets):")
    print(f" obs_rmse = {rd['seed_mean_obs_rmse'][0]:.2f} [{rd['seed_mean_obs_rmse'][1]:.2f}], obs_bg = {rd['seed_mean_obs_bg'][0]:.2f} [{rd['seed_mean_obs_bg'][1]:.2f}]")
    for row in rd["seed_mean_rows"]:
        print(f" eta={row[0]:.2f} it={row[1]:3d} | plain RL: gain={row[2]:.2f}[{row[3]:.2f}] rmse={row[4]:.2f}[{row[5]:.2f}] bg={row[6]:.2f}[{row[7]:.2f}]"
              f" | multires RL: gain={row[8]:.2f}[{row[9]:.2f}] rmse={row[10]:.2f}[{row[11]:.2f}] bg={row[12]:.2f}[{row[13]:.2f}]")
    print("\n[Stress tests: covariance, mismatch, likelihood, risk-estimator bias]")
    stress = run_stress_tests()
    for section, report in stress.items():
        print(f" -- {section}")
        for k, v in report.items():
            if k == "coverage_rows":
                for row in v:
                    print(f" coverage={row[0]:5.1f} deg cond={row[1]:.3g} shape_rmse={row[3]:.3f} +/- {row[4]:.3f}")
            elif isinstance(v, dict):
                for kk, vv in v.items():
                    print(f" {k}.{kk} = {vv}")
            else:
                print(f" {k} = {v}")
    print("\nAll data files written to:", DATA_DIR)
if __name__ == "__main__":
    main()
