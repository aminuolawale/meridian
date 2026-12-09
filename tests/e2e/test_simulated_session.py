"""End-to-end: `meridian simulate` -> `meridian run` -> compare with the simulator's truth (DESIGN §9.3).

This is the M3/M6 acceptance path of DESIGN §12 on data whose answer is known."""

import json
import os

import numpy as np
import pytest
from astropy.io import fits

from meridian.cli import main
from meridian.contract import read_record
from meridian.pipeline.pass1 import aperture_flux
from meridian.sim.session import SimConfig, simulate


@pytest.fixture(scope="module")
def mono_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("sim")
    raw, out = str(root / "raw"), str(root / "out")
    simulate(SimConfig(n_frames=10, seed=5), raw)
    assert main(["run", raw, "--out", out, "--eta", "0.3,0.8", "--workers", "4"]) == 0
    return raw, out


def test_products_exist(mono_run):
    _, out = mono_run
    for name in ("coadd_linear.fits", "science_eta0.3.fits", "science_eta0.8.fits", "display_eta0.3.tif",
                 "run.json"):
        assert os.path.exists(os.path.join(out, name)), name


def test_photometry_and_noise_match_truth(mono_run):
    raw, out = mono_run
    tr = fits.open(os.path.join(raw, "truth", "truth.fits"))
    truth = tr["TRUE_L"].data.astype(float)
    stars = tr["STARS"].data
    co = read_record(os.path.join(out, "coadd_linear.fits"))
    img, sd = co.sci[0].astype(float), np.sqrt(co.var[0])
    H, W = img.shape
    x, y = stars["X"], stars["Y"]
    from scipy.spatial import cKDTree
    d, _ = cKDTree(np.column_stack([x, y])).query(np.column_stack([x, y]), k=2)
    ok = (x > 20) & (x < W - 20) & (y > 20) & (y < H - 20) & (d[:, 1] > 15)
    t_ap = aperture_flux(truth, x[ok], y[ok], 10.0)
    m_ap = aperture_flux(img, x[ok], y[ok], 10.0)
    bright = t_ap / (np.sqrt(np.pi * 100) * np.median(sd)) > 20
    ratio = m_ap[bright] / t_ap[bright]
    assert bright.sum() >= 10
    assert abs(np.median(ratio) - 1) < 0.05
    # VAR is a calibrated noise estimate on blank sky
    blank = truth < 0.5 * np.median(sd)
    z = (img - truth)[blank] / sd[blank]
    assert 0.94 < np.std(z) < 1.06          # VAR calibrated on the blank sky (bench P3; baseline 0.95)
    assert abs(np.mean(z)) < 0.15


def test_gates_and_evidence_are_honest(mono_run):
    _, out = mono_run
    rj = json.load(open(os.path.join(out, "run.json")))
    entries = rj["provenance"]["entries"]
    coadd = [e for e in entries if e["stage"].startswith("pass2.coadd")][0]
    null = coadd["params_inferred"]["null_coadd"]["L"]
    assert abs(null["null_lag1_median"]) < 0.05 and abs(null["null_rms_norm_median"] - 1) < 0.15
    s8 = read_record(os.path.join(out, "science_eta0.8.fits"))
    r8 = [e for e in s8.meta.entries if e.stage == "stage3.restore[eta=0.8]"][0]
    assert r8.gate.action.value == "warn" and "NOT CERTIFIED" in r8.gate.reason
    # no Gaia, no plate solve: nothing can claim more than L0 overall
    assert rj["evidence"] == "L0"


def test_inspect_reads_the_science_cube(mono_run, capsys):
    _, out = mono_run
    assert main(["inspect", os.path.join(out, "science_eta0.3.fits")]) == 0
    text = capsys.readouterr().out
    assert "Evidence level:  L0" in text and "stage3.restore" in text


def test_multi_filter_session_keeps_every_frame(tmp_path):
    """Second filter's flux reference is not the global reference frame (regression: all but one
    R frame were rejected as 'flux scale undetermined')."""
    raw, out = str(tmp_path / "raw"), str(tmp_path / "out")
    simulate(SimConfig(n_frames=6, filters=("L", "R"), seed=9, width=400, height=300), raw)
    assert main(["run", raw, "--out", out, "--eta", "0.3", "--workers", "4"]) == 0
    rj = json.load(open(os.path.join(out, "run.json")))
    for g in ("L", "R"):
        bad = [f["reason"] for f in rj["frames"][g] if not f["ok"]]
        assert not bad, (g, bad)
    co = read_record(os.path.join(out, "coadd_linear.fits"))
    assert co.channels == ["L", "R"]


def test_restore_command_reruns_stages_3_4(mono_run, tmp_path):
    """`meridian restore` repeats colour, PSF, restoration and display from an archived coadd."""
    _, out = mono_run
    o2 = str(tmp_path / "re")
    assert main(["restore", os.path.join(out, "coadd_linear.fits"), "--out", o2, "--eta", "0.5"]) == 0
    for name in ("science_eta0.5.fits", "display_eta0.5.tif", "restore.json"):
        assert os.path.exists(os.path.join(o2, name)), name
    sc = read_record(os.path.join(o2, "science_eta0.5.fits"))
    stages = [e.stage for e in sc.meta.entries]
    assert "stage3.psf" in stages and "stage3.restore[eta=0.5]" in stages
    assert stages.count("stage3.psf") == 1          # earlier Stage 3 entries are not duplicated
    r = [e for e in sc.meta.entries if e.stage == "stage3.restore[eta=0.5]"][0]
    assert 0.5 < r.params_inferred["chi2_nu"] < 2.0


def test_coadd_only_writes_just_the_coadd(mono_run, tmp_path):
    """`--coadd-only` stops after coadd_linear.fits; its pixels equal a full run's coadd."""
    raw, full = mono_run
    out = str(tmp_path / "co")
    assert main(["run", raw, "--out", out, "--coadd-only", "--workers", "4"]) == 0
    assert sorted(os.listdir(out)) == ["coadd_linear.fits", "run.json"]
    a = fits.getdata(os.path.join(out, "coadd_linear.fits"), "SCI")
    b = fits.getdata(os.path.join(full, "coadd_linear.fits"), "SCI")
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6 * float(np.nanmax(np.abs(b))))
    rj = json.load(open(os.path.join(out, "run.json")))
    assert rj["options"]["coadd_only"] and rj["outputs"]["science"] == {}


@pytest.fixture(scope="module")
def osc_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("sim_osc")
    raw, out = str(root / "raw"), str(root / "out")
    simulate(SimConfig(n_frames=64, seed=7, osc=True), raw)
    assert main(["run", raw, "--out", out, "--eta", "0.5", "--workers", "4"]) == 0
    return raw, out


def test_osc_bayer_drizzle_full_resolution_white_noise(osc_run):
    """Book §8.2: OSC photosites drizzled onto the native grid, without demosaicking. The coadd has the
    sensor's size, its noise is white and matches VAR, and the null coadd passes."""
    from scipy import ndimage
    from meridian.pipeline.stage34 import coadd_masks
    raw, out = osc_run
    co = read_record(os.path.join(out, "coadd_linear.fits"))
    assert co.sci.shape == (3, 360, 480)
    stages = {e.stage: e for e in co.meta.entries}
    s = stages["pass2.osc_sampling[OSC]"]
    assert s.gate.action.value == "accept" and s.impl.startswith("bayer-drizzle")
    null = stages["pass2.coadd[OSC]"].params_inferred["null_coadd"]
    for c in "RGB":
        assert abs(null[c]["null_lag1_median"]) < 0.05 and abs(null[c]["null_rms_norm_median"] - 1) < 0.15
    valid, _, _ = coadd_masks(co.mask)
    for i in range(3):
        x, sd = co.sci[i].astype(float), np.sqrt(co.var[i])
        z = (x - ndimage.median_filter(x, 9)) / sd
        q = valid & (np.abs(ndimage.gaussian_filter(x, 2)) < 0.5 * np.median(sd))
        mad = 1.4826 * np.median(np.abs(z[q] - np.median(z[q])))
        zn = np.where(q, z, 0)
        lag = (zn[:, 1:] * zn[:, :-1]).sum() / (zn * zn).sum()
        assert 0.85 < mad < 1.1 and abs(lag) < 0.05, (i, mad, lag)
    sc = read_record(os.path.join(out, "science_eta0.5.fits"))
    r = [e for e in sc.meta.entries if e.stage == "stage3.restore[eta=0.5]"][0]
    assert 0.7 < r.params_inferred["chi2_nu"] < 1.5
