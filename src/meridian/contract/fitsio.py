"""Multi-extension FITS serialization of a Record (DESIGN §4.2).

HDU order: empty primary (summary keywords), SCI, VAR, MASK, then PSF, RESID,
PROVENANCE, NOISEPSD, COMMONVAR, SUPPORT, BGDIAG when present. PROVENANCE is
always written.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from .. import __version__
from .evidence import EvidenceLevel
from .mask import write_bit_definitions
from .noise import NoiseModel
from .provenance import Provenance, _plain
from .psf import PSFModel
from .record import Record

FORMAT_VERSION = 1


def write_record(record: Record, path: str | os.PathLike, overwrite: bool = False) -> None:
    primary = fits.PrimaryHDU()
    ph = primary.header
    ph["MERFMT"] = (FORMAT_VERSION, "MERIDIAN file format version")
    ph["MERVERS"] = (__version__, "meridian package version")
    ph["MERIDEV"] = (record.evidence.label, "evidence level of this product (Table P.1)")
    ph["NGATEEV"] = (len(record.meta.gate_events()), "gate decisions other than accept")

    wcs_header = record.wcs.to_header(relax=True) if record.wcs is not None else fits.Header()

    sci = fits.ImageHDU(record.sci, header=wcs_header.copy(), name="SCI")
    sci.header["BUNIT"] = (record.bunit, "linear calibrated flux")
    if record.channels:
        sci.header["CHANNELS"] = (",".join(record.channels), "names of the planes along axis 3")
    var = fits.ImageHDU(record.var, header=wcs_header.copy(), name="VAR")
    var.header["VARKIND"] = ("RGBCOV6" if record.has_full_rgb_covariance else "DIAG",
                             "DIAG or 6 unique planes RR,RG,RB,GG,GB,BB")
    mask = fits.ImageHDU(record.mask, header=wcs_header.copy(), name="MASK")
    write_bit_definitions(mask.header)

    hdus: list[fits.hdu.base.ExtensionHDU] = [sci, var, mask]

    if record.psf is not None:
        p = record.psf
        t = Table({"STAMP": p.stamps.reshape(p.n_modes, -1), "COEFF": p.coeffs})
        h = fits.table_to_hdu(t)
        h.name = "PSF"
        h.header["POLYORD"] = (p.order, "polynomial order of a_j(u, v)")
        h.header["STAMPSZ"] = (p.stamps.shape[1], "eigen-PSF stamp side, pixels")
        hdus.append(h)

    if record.resid is not None:
        hdus.append(fits.ImageHDU(record.resid, header=wcs_header.copy(), name="RESID"))

    prov = fits.table_to_hdu(Table({
        "STAGE": [e.stage for e in record.meta.entries] or [""],
        "EVIDENCE": [e.evidence.label for e in record.meta.entries] or [""],
        "ENTRY": [json.dumps(e.to_dict(), sort_keys=True) for e in record.meta.entries] or [""],
    }))
    prov.name = "PROVENANCE"
    prov.header["NENTRY"] = len(record.meta.entries)
    prov.header["ROOTSEED"] = (record.meta.root_seed if record.meta.root_seed is not None else -1)
    prov.header["VERSIONS"] = json.dumps(record.meta.versions, sort_keys=True)
    hdus.append(prov)

    if record.noise.tile_psd:
        keys = sorted(record.noise.tile_psd)
        t = Table({
            "TY": [k[0] for k in keys],
            "TX": [k[1] for k in keys],
            "PSD": np.stack([record.noise.tile_psd[k] for k in keys]),
        })
        h = fits.table_to_hdu(t)
        h.name = "NOISEPSD"
        hdus.append(h)

    if record.noise.common_mode:
        names = sorted(record.noise.common_mode)
        h = fits.table_to_hdu(Table({
            "NAME": names, "VARIANCE": [record.noise.common_mode[n] for n in names]}))
        h.name = "COMMONVAR"
        hdus.append(h)

    if record.support is not None:
        hdus.append(fits.ImageHDU(record.support, header=wcs_header.copy(), name="SUPPORT"))

    if record.bg_diag:
        h = fits.table_to_hdu(Table({"JSON": [json.dumps(_plain(record.bg_diag), sort_keys=True)]}))
        h.name = "BGDIAG"
        hdus.append(h)

    fits.HDUList([primary, *hdus]).writeto(path, overwrite=overwrite)


def read_record(path: str | os.PathLike) -> Record:
    with fits.open(path, memmap=False) as hdul:
        names = {h.name for h in hdul}
        fmt = hdul[0].header.get("MERFMT")
        if fmt != FORMAT_VERSION:
            raise ValueError(f"{path}: not a MERIDIAN v{FORMAT_VERSION} file (MERFMT={fmt!r})")

        sci_h = hdul["SCI"].header
        # Celestial axes only: on a (C, H, W) cube NAXIS is 3 but the WCS (with SIP) is 2-D.
        wcs = WCS(sci_h, naxis=2, relax=True) if "CTYPE1" in sci_h else None

        psf = None
        if "PSF" in names:
            h = hdul["PSF"]
            s = h.header["STAMPSZ"]
            stamps = np.asarray(h.data["STAMP"]).reshape(-1, s, s)
            psf = PSFModel(stamps, np.asarray(h.data["COEFF"]), h.header["POLYORD"])

        ph = hdul["PROVENANCE"]
        n = ph.header["NENTRY"]
        seed = ph.header["ROOTSEED"]
        meta = Provenance.from_dict({
            "entries": [json.loads(s) for s in ph.data["ENTRY"][:n]],
            "versions": json.loads(ph.header["VERSIONS"]),
            "root_seed": None if seed == -1 else seed,
        })

        noise = NoiseModel()
        if "NOISEPSD" in names:
            d = hdul["NOISEPSD"].data
            noise.tile_psd = {(int(y), int(x)): np.asarray(p) for y, x, p in zip(d["TY"], d["TX"], d["PSD"])}
        if "COMMONVAR" in names:
            d = hdul["COMMONVAR"].data
            noise.common_mode = {str(nm): float(v) for nm, v in zip(d["NAME"], d["VARIANCE"])}

        return Record(
            sci=np.array(hdul["SCI"].data),
            var=np.array(hdul["VAR"].data),
            mask=np.array(hdul["MASK"].data),
            psf=psf,
            wcs=wcs,
            noise=noise,
            meta=meta,
            resid=np.array(hdul["RESID"].data) if "RESID" in names else None,
            support=np.array(hdul["SUPPORT"].data) if "SUPPORT" in names else None,
            bg_diag=json.loads(hdul["BGDIAG"].data["JSON"][0]) if "BGDIAG" in names else {},
            channels=[c for c in str(sci_h.get("CHANNELS", "")).split(",") if c],
            bunit=str(sci_h.get("BUNIT", "e-")),
        )


def read_summary(path: str | os.PathLike) -> dict[str, Any]:
    """Cheap header-only summary for `meridian inspect`."""
    with fits.open(path) as hdul:
        ph = hdul[0].header
        return {
            "evidence": EvidenceLevel.from_label(ph["MERIDEV"]),
            "version": ph.get("MERVERS"),
            "hdus": [h.name for h in hdul[1:]],
        }

