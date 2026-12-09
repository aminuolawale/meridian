import numpy as np
import pytest

from meridian.cli import main
from meridian.contract import (
    EvidenceLevel, GateAction, GateDecision, LedgerEntry, Provenance, Record, write_record,
)
from meridian.pipeline.memory import (
    GIB, MIB, TileGeometry, max_concurrent_tiles, tile_gpu_fft_bytes, tile_host_bytes,
)


def test_memory_model_matches_book_section_8_3():
    assert tile_host_bytes(400) / MIB == pytest.approx(399.044, abs=1e-3)
    assert max_concurrent_tiles(400, 4 * GIB, headroom=0.0) == 10
    assert max_concurrent_tiles(400, 4 * GIB) == 7
    assert max_concurrent_tiles(1000, 4 * GIB) == 3
    assert tile_gpu_fft_bytes(400) / MIB == pytest.approx(312.5)


def test_exercise_8_3_and_8_4():
    g = TileGeometry.for_psf_radius(16)
    assert g.buffered == 320 and g.fft_area_overhead == pytest.approx(0.5625)
    assert (600 * 320 ** 2 * 10) / MIB == pytest.approx(585.94, abs=0.01)
    assert max_concurrent_tiles(600, 4 * GIB) == 5
    assert tile_gpu_fft_bytes(600) / MIB == pytest.approx(468.75)


def test_one_tile_too_big_signals_chunked_mode():
    assert max_concurrent_tiles(5000, 4 * GIB) == 0


def test_inspect_prints_evidence_and_gate_events(tmp_path, capsys):
    prov = Provenance()
    prov.append(LedgerEntry("pass1.ptc", "ptc/0.1", EvidenceLevel.L1, params_inferred={"gain": 0.82}))
    prov.append(LedgerEntry("pass1.background", "gcv-tps/0.1", EvidenceLevel.L2P,
                            gate=GateDecision("bg_conditioning", GateAction.FALLBACK, "cond 1.9e3 > 1e3")))
    path = tmp_path / "p.fits"
    write_record(Record(np.zeros((2, 2)), np.ones((2, 2)), np.zeros((2, 2)), meta=prov), path)
    assert main(["inspect", str(path)]) == 0
    out = capsys.readouterr().out
    assert "Evidence level:  L1" in out
    assert "⚠ pass1.background [bg_conditioning] fallback: cond 1.9e3 > 1e3" in out
    assert "gain=0.82" in out
    assert "diagonal only" in out


def test_unimplemented_commands_say_which_milestone(capsys):
    assert main(["bench"]) == 2
    assert "M8" in capsys.readouterr().err


def test_run_rejects_eta_outside_unit_interval(capsys, tmp_path):
    assert main(["run", str(tmp_path), "--eta", "1.5"]) == 2
    assert "[0, 1]" in capsys.readouterr().err


def test_pass2_scheduler_model_bounds_measured_tile_peaks():
    """The scheduler's model must not undercount what a tile really holds (measured with tracemalloc:
    mono 24 frames 85 MiB, OSC drizzle 64 frames x 3 colours 308 MiB, 320 px tiles)."""
    from meridian.pipeline.memory import pass2_tile_bytes, pass2_concurrent_tiles
    assert pass2_tile_bytes(24, 1) >= 85 * MIB
    assert pass2_tile_bytes(64, 3) >= 308 * MIB
    assert pass2_tile_bytes(64, 3) <= 1.3 * 308 * MIB         # and is not wildly conservative
    # M1-like session, 220 frames x 3 colours, 360 px buffered tiles, 27 GiB budget
    g = TileGeometry(core=256, halo=52)
    assert pass2_concurrent_tiles(220, 3, 27 * GIB, geom=g) * pass2_tile_bytes(220, 3, g) <= 0.75 * 27 * GIB
