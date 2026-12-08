import numpy as np
import pytest
from astropy.wcs import WCS

from meridian.contract import (
    EvidenceLevel, GateAction, GateDecision, LedgerEntry, MaskBit, NoiseModel, PSFModel,
    Provenance, Record, read_record, read_summary, write_record,
)
from meridian.contract.mask import read_bit_definitions
from meridian.contract.psf import n_poly_terms


def sip_wcs() -> WCS:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"]
    w.wcs.crval = [83.82, -5.39]
    w.wcs.crpix = [32.5, 24.5]
    w.wcs.cd = np.array([[-4.3e-4, 1.0e-6], [1.2e-6, 4.3e-4]])
    from astropy.wcs import Sip
    a = np.zeros((4, 4)); b = np.zeros((4, 4))
    a[2, 0] = 1.5e-6; a[0, 3] = -2e-8; b[1, 1] = 3e-7; b[3, 0] = 1e-9
    w.sip = Sip(a, b, None, None, w.wcs.crpix)
    return w


def full_record(rng=np.random.default_rng(1)) -> Record:
    h, w = 48, 64
    sci = rng.normal(100, 5, (3, h, w))
    order = 2
    prov = Provenance(root_seed=7, versions={"meridian": "test"})
    prov.append(LedgerEntry("pass1.ptc", "ptc/0.1", EvidenceLevel.L1,
                            params_inferred={"gain": np.float64(0.82), "read_noise": 1.6}))
    prov.append(LedgerEntry(
        "pass1.background", "gcv-tps/0.1", EvidenceLevel.L2P,
        params_inferred={"condition": 1.9e3},
        gate=GateDecision("bg_conditioning", GateAction.FALLBACK, "cond 1.9e3 > limit",
                          {"cond": np.float32(1900.0)}),
        seed=12345, wall_time_s=0.5))
    return Record(
        sci=sci,
        var=rng.uniform(1, 2, (6, h, w)),
        mask=np.full((h, w), MaskBit.EDGE | MaskBit.STREAK, dtype=np.uint16),
        psf=PSFModel(rng.normal(size=(3, 15, 15)), rng.normal(size=(3, n_poly_terms(order))), order),
        wcs=sip_wcs(),
        noise=NoiseModel(common_mode={"master_dark": 0.12, "master_flat": 0.03},
                         tile_psd={(0, 0): np.linspace(1, 2, 8), (0, 1): np.ones(8)}),
        meta=prov,
        resid=rng.normal(size=(3, h, w)),
        support=rng.integers(0, 2, (4, h, w)),
        bg_diag={"model": "gcv_tps", "condition": np.float64(1.9e3), "chi2_td": 1.03},
    )


def test_full_round_trip(tmp_path):
    rec = full_record()
    path = tmp_path / "science.fits"
    write_record(rec, path)
    back = read_record(path)

    for name in ("sci", "var", "mask", "resid", "support"):
        a, b = getattr(rec, name), getattr(back, name)
        assert a.dtype == b.dtype, name
        assert np.array_equal(a, b), name
    assert back.psf == rec.psf
    assert back.noise == rec.noise
    assert back.bg_diag == {"model": "gcv_tps", "condition": 1.9e3, "chi2_td": 1.03}
    assert back.meta.to_dict() == Provenance.from_json(rec.meta.to_json()).to_dict()
    assert back.meta.root_seed == 7
    assert back.evidence is EvidenceLevel.L1
    assert back.has_full_rgb_covariance

    px = np.array([[0.0, 0.0], [63.0, 47.0], [10.5, 30.25]])
    assert back.wcs.sip is not None
    assert np.allclose(back.wcs.all_pix2world(px, 0), rec.wcs.all_pix2world(px, 0), rtol=0, atol=1e-10)


def test_minimal_round_trip(tmp_path):
    rec = Record(sci=np.zeros((4, 5)), var=np.ones((4, 5)), mask=np.zeros((4, 5)))
    write_record(rec, tmp_path / "m.fits")
    back = read_record(tmp_path / "m.fits")
    assert back.psf is None and back.wcs is None and back.resid is None and back.support is None
    assert back.noise.is_white and back.meta.entries == [] and back.meta.root_seed is None
    assert back.evidence is EvidenceLevel.L0


def test_header_summary_and_mask_bits(tmp_path):
    path = tmp_path / "s.fits"
    write_record(full_record(), path)
    s = read_summary(path)
    assert s["evidence"] is EvidenceLevel.L1
    assert s["hdus"] == ["SCI", "VAR", "MASK", "PSF", "RESID", "PROVENANCE",
                         "NOISEPSD", "COMMONVAR", "SUPPORT", "BGDIAG"]
    from astropy.io import fits
    defs = read_bit_definitions(fits.getheader(path, "MASK"))
    assert defs == {b.name: int(b) for b in MaskBit}


@pytest.mark.parametrize("kwargs, msg", [
    ({"var": np.ones((4, 4))}, "var shape"),
    ({"mask": np.zeros((3, 3))}, "mask shape"),
    ({"resid": np.zeros((5, 5))}, "resid shape"),
    ({"support": np.zeros((4, 5))}, "support"),
])
def test_record_validation(kwargs, msg):
    base = {"sci": np.zeros((4, 5)), "var": np.ones((4, 5)), "mask": np.zeros((4, 5))}
    with pytest.raises(ValueError, match=msg):
        Record(**{**base, **kwargs})


def test_evidence_order_and_labels():
    L = EvidenceLevel
    assert L.L2 < L.L2P < L.L3
    assert L.combine([L.L2P, L.L1, L.L2]) is L.L1
    assert L.combine([]) is L.L0
    assert L.from_label("L2'") is L.L2P and L.L2P.label == "L2'"


def test_psf_evaluate_is_linear_in_modes():
    stamps = np.stack([np.eye(5), np.ones((5, 5))])
    coeffs = np.array([[1.0, 0.5, 0.0], [0.0, 0.0, 2.0]])  # a0 = 1 + 0.5u, a1 = 2v
    p = PSFModel(stamps, coeffs, order=1)
    assert np.allclose(p.evaluate(0.4, -0.25), 1.2 * np.eye(5) - 0.5 * np.ones((5, 5)))
    with pytest.raises(ValueError):
        PSFModel(stamps, np.zeros((2, 6)), order=1)
