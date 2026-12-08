from dataclasses import dataclass

import numpy as np
import pytest

from meridian.contract import EvidenceLevel, GateAction, GateDecision
from meridian.core import GateFailure, RunContext, StageResult, StageRunner, Step


# --- seeding ---------------------------------------------------------------

def test_seeds_are_deterministic_and_order_independent():
    a, b = RunContext(root_seed=1), RunContext(root_seed=1)
    tiles = [(0, 0), (0, 1), (1, 0)]
    fwd = [a.seed_for("pass2.reject", *t) for t in tiles]
    rev = [b.seed_for("pass2.reject", *t) for t in reversed(tiles)][::-1]
    assert fwd == rev
    assert len(set(fwd)) == 3
    assert RunContext(root_seed=2).seed_for("pass2.reject", 0, 0) != fwd[0]
    assert a.seed_for("pass2.coadd", 0, 0) != fwd[0]
    assert np.array_equal(a.rng("s", 3).normal(size=4), b.rng("s", 3).normal(size=4))


def test_context_records_versions_and_seed():
    ctx = RunContext(root_seed=42)
    assert ctx.provenance.root_seed == 42
    assert "numpy" in ctx.provenance.versions and "meridian" in ctx.provenance.versions


# --- stage runner ----------------------------------------------------------

@dataclass
class Fit:
    name: str = "pass1.background"
    impl: str = "parallactic/0.1"
    evidence: EvidenceLevel = EvidenceLevel.L2P
    cond_by_reg: dict | None = None

    def run(self, ctx, inp, reg=0.0, **_):
        cond = (self.cond_by_reg or {}).get(reg, 1e5)
        return StageResult(output=("fit", reg), diagnostics={"cond": cond},
                           params_inferred={"cond": cond}, seed=ctx.seed_for(self.name))


@dataclass
class Plain:
    name: str = "pass1.background"
    impl: str = "gcv-tps/0.1"
    evidence: EvidenceLevel = EvidenceLevel.L1

    def run(self, ctx, inp, **_):
        return StageResult(output="tps", diagnostics={"ok": True})


class CondGate:
    name = "bg_conditioning"

    def __init__(self, limit=1e3, can_retry=True):
        self.limit, self.can_retry = limit, can_retry

    def decide(self, d, attempt):
        if d["cond"] <= self.limit:
            return GateDecision(self.name, GateAction.ACCEPT)
        if self.can_retry:
            return GateDecision(self.name, GateAction.RETRY, "ill-conditioned", {"reg": 0.1 * (attempt + 1)})
        return GateDecision(self.name, GateAction.FALLBACK, "ill-conditioned")


def test_accept_first_try():
    ctx = RunContext()
    res = StageRunner(ctx).run(Step(Fit(cond_by_reg={0.0: 10}), CondGate()), None)
    assert res.output == ("fit", 0.0)
    [e] = ctx.provenance.entries
    assert e.gate.action is GateAction.ACCEPT and e.seed == ctx.seed_for("pass1.background")


def test_retry_with_gate_params_then_accept():
    ctx = RunContext()
    step = Step(Fit(cond_by_reg={0.1: 1e4, 0.2: 50}), CondGate())
    res = StageRunner(ctx).run(step, None)
    assert res.output == ("fit", 0.2)
    actions = [e.gate.action for e in ctx.provenance.entries]
    assert actions == [GateAction.RETRY, GateAction.RETRY, GateAction.ACCEPT]
    assert [e.params_in.get("reg", 0.0) for e in ctx.provenance.entries] == [0.0, 0.1, 0.2]


def test_exhausted_retries_fall_back_and_lower_evidence_is_recorded():
    ctx = RunContext()
    step = Step(Fit(), CondGate(), fallback=Step(Plain()), max_retries=1)
    res = StageRunner(ctx).run(step, None)
    assert res.output == "tps"
    entries = ctx.provenance.entries
    assert [e.impl for e in entries] == ["parallactic/0.1", "parallactic/0.1", "gcv-tps/0.1"]
    assert entries[1].gate.action is GateAction.FALLBACK and "retries exhausted" in entries[1].gate.reason
    assert ctx.provenance.evidence() is EvidenceLevel.L1
    assert len(ctx.provenance.gate_events()) == 2


def test_direct_fallback_and_failure_without_fallback():
    ctx = RunContext()
    res = StageRunner(ctx).run(Step(Fit(), CondGate(can_retry=False), fallback=Step(Plain())), None)
    assert res.output == "tps"
    with pytest.raises(GateFailure, match="bg_conditioning"):
        StageRunner(RunContext()).run(Step(Fit(), CondGate(), max_retries=0), None)
