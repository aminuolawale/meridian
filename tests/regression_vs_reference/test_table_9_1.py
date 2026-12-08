"""The reference script extracted from Appendix B must reproduce the book's Table 9.1.

reference/meridian_engine.py was rebuilt from the PDF listing (indentation from
glyph positions, wrapped lines rejoined). This test is the check that the
rebuild is faithful, and it is the oracle later ports are compared with.
`expected_report.txt` is a saved run; the slow test reruns the script.
"""

import ast
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REF = Path(__file__).resolve().parents[2] / "reference"


def parse_report(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        m = re.match(r"^\s*([\w.]+)\s*=\s*(.+)$", line)
        if m:
            try:
                out[m.group(1)] = ast.literal_eval(m.group(2).strip())
            except (ValueError, SyntaxError):
                out[m.group(1)] = m.group(2).strip()
    return out


def check_table_9_1(r: dict) -> None:
    approx = pytest.approx
    # Coaddition, 10 frames of varying seeing
    assert r["ch3_snr_psf"] == approx(0.589, abs=5e-4)
    assert r["ch3_snr_crlb"] == approx(0.611, abs=5e-4)
    assert r["whiteness.variance"][0] == approx(1.02, abs=5e-3)
    assert r["whiteness.variance"][1] == approx(0.07, abs=5e-3)
    assert r["whiteness.lag1_autocorr"][0] == approx(0.01, abs=5e-3)
    assert r["stack_var_ratio_M50"] == approx(1.19, abs=5e-3)
    assert r["stack_var_ratio_M200"] == approx(1.76, abs=5e-3)
    assert r["stack_var_ratio_M50_mc"] == approx(1.17, abs=5e-3)
    # Outlier rejection: (pct, mean, median, 3-sigma clip, GESD, Huber, Tukey)
    rob10, rob16 = r["ch3_rob_10pct"], r["ch3_rob_16pct"]
    assert (rob10[3], rob10[4], rob10[6]) == (approx(6.14, abs=5e-3), approx(1.11, abs=5e-3), approx(1.13, abs=5e-3))
    assert (rob16[4], rob16[6]) == (approx(1.47, abs=5e-3), approx(1.61, abs=5e-3))
    # Background
    assert r["abe_rmse"] == approx(14.75, abs=5e-3)
    assert r["mer_rmse"] == approx(2.28, abs=5e-3)
    assert r["mer_flux_bias_pct"] == approx(-14.4, abs=0.05)
    assert r["mismatch.nominal"][0][0] == approx(0.75, abs=5e-3)
    assert r["mismatch.azimuthal_gradient"][0][0] == approx(6.98, abs=5e-3)
    assert r["mismatch.azimuthal_gradient"][2] == "flagged 8/8"
    assert r["mismatch.static_sensor_gradient"][0][0] == approx(4.43, abs=5e-3)
    assert r["mismatch.static_sensor_gradient"][2] == "flagged 0/8"
    assert r["mismatch.nominal"][4][0] == approx(3.67, abs=5e-3)
    # Colour
    assert min(r["spcc_o5_diag_err_pct"] + r["spcc_m2_diag_err_pct"]) == approx(5.8, abs=0.05)
    assert max(r["spcc_o5_diag_err_pct"] + r["spcc_m2_diag_err_pct"]) == approx(11.8, abs=0.05)
    assert min(r["spcc_o5_mat_err_pct"] + r["spcc_m2_mat_err_pct"]) == approx(0.49, abs=5e-3)
    assert max(r["spcc_o5_mat_err_pct"] + r["spcc_m2_mat_err_pct"]) == approx(1.18, abs=5e-3)
    assert r["stars_matrix"][0] == approx(0.015, abs=5e-4)
    assert r["stars_diag"][0] == approx(2.08, abs=5e-3)
    assert r["pure_halpha_matrix"][0] == approx(13.6, abs=0.05)
    assert r["pure_halpha_diag"][0] == approx(3.2, abs=0.05)
    # Deconvolution
    assert r["rl_best_rmse"] == approx(14.26, abs=5e-3)
    assert r["ms_iter120_rmse"] == approx(10.95, abs=5e-3)
    assert r["seed_ms_rmse"] == (approx(15.5, abs=0.05), approx(1.1, abs=0.05))
    assert r["seed_oracle_rl_rmse"] == (approx(18.5, abs=0.05), approx(0.7, abs=0.05))
    assert r["seed_ratio_ms_over_oracle_rl"] == (approx(0.84, abs=5e-3), approx(0.04, abs=5e-3))
    assert r["ratio_ms_over_oracle_rl"] == (approx(0.89, abs=5e-3), approx(0.11, abs=5e-3))
    assert r["paired_delta_chi2.moffat_fwhm_plus15pct"][0] == approx(0.03, abs=5e-3)
    # Threshold selection
    assert r["oracle_mse"] == approx(0.1288, abs=5e-5)
    assert r["perscale_mse"] == approx(0.1154, abs=5e-5)
    assert r["corr_naive"][0][0] == approx(-108, abs=0.5)
    assert r["gat_faint_rd0p5"][0][0] == approx(-10, abs=0.5)
    # Tone curve
    assert r["ghs_noise_gain"] == approx(0.0263, abs=5e-5)
    assert r["mer_noise_gain"] == approx(0.0098, abs=5e-5)
    # Memory model (section 8.3)
    assert r["tile_total_MiB"] == approx(984.98, abs=0.01)  # last block printed is M=1000
    assert r["tiles_in_4GiB_25pct_headroom"] == 3


def test_saved_report_matches_table_9_1():
    check_table_9_1(parse_report((REF / "expected_report.txt").read_text()))


@pytest.mark.slow
def test_rerun_reference_script(tmp_path):
    script = tmp_path / "meridian_engine.py"
    shutil.copy(REF / "meridian_engine.py", script)
    proc = subprocess.run([sys.executable, "-I", str(script)], capture_output=True, text=True,
                          cwd=tmp_path, timeout=900)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout == (REF / "expected_report.txt").read_text().replace(
        str(REF / "data"), str(tmp_path / "data"))
    check_table_9_1(parse_report(proc.stdout))
