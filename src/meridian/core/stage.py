"""Stages, gates and the runner that connects them (DESIGN §5).

A pipeline is autonomous, in the book's sense, only if each stage measures what
it did and the next step acts on that measurement. Here that loop is explicit:
a Stage returns Diagnostics, a Gate turns them into a GateDecision, and the
StageRunner accepts, retries with new parameters, switches to a declared
fallback, or fails. Every attempt is written to the ledger.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, runtime_checkable

from ..contract.evidence import EvidenceLevel
from ..contract.provenance import GateAction, GateDecision, LedgerEntry
from .context import RunContext

Diagnostics = Mapping[str, Any]


@dataclass
class StageResult:
    output: Any
    diagnostics: Diagnostics = field(default_factory=dict)
    params_inferred: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None


@runtime_checkable
class Stage(Protocol):
    name: str            # pipeline position, e.g. "pass1.background"
    impl: str            # implementation id, e.g. "parallactic/0.1"
    evidence: EvidenceLevel

    def run(self, ctx: RunContext, inp: Any, **params: Any) -> StageResult: ...


class Gate(Protocol):
    name: str

    def decide(self, diagnostics: Diagnostics, attempt: int) -> GateDecision: ...


class GateFailure(RuntimeError):
    def __init__(self, step: "Step", decision: GateDecision):
        super().__init__(f"{step.stage.name}: gate {decision.gate} failed: {decision.reason}")
        self.decision = decision


@dataclass
class Step:
    stage: Stage
    gate: Gate | None = None
    fallback: "Step | None" = None   # declared, not ad hoc; it has its own gate
    max_retries: int = 2
    params: dict[str, Any] = field(default_factory=dict)


class StageRunner:
    def __init__(self, ctx: RunContext):
        self.ctx = ctx

    def run(self, step: Step, inp: Any) -> StageResult:
        params = dict(step.params)
        for attempt in range(step.max_retries + 1):
            t0 = time.perf_counter()
            result = step.stage.run(self.ctx, inp, **params)
            dt = time.perf_counter() - t0

            decision = step.gate.decide(result.diagnostics, attempt) if step.gate else None
            if decision is not None and decision.action is GateAction.RETRY and attempt == step.max_retries:
                decision = GateDecision(decision.gate, GateAction.FAIL if step.fallback is None
                                        else GateAction.FALLBACK,
                                        f"retries exhausted ({attempt}); last: {decision.reason}",
                                        decision.params)
            self._record(step, params, result, decision, dt)

            if decision is None or decision.action is GateAction.ACCEPT:
                return result
            if decision.action is GateAction.RETRY:
                params = {**params, **decision.params}
                continue
            if decision.action is GateAction.FALLBACK:
                if step.fallback is None:
                    raise GateFailure(step, decision)
                return self.run(step.fallback, inp)
            raise GateFailure(step, decision)
        raise AssertionError("unreachable")

    def _record(self, step: Step, params: dict[str, Any], result: StageResult,
                decision: GateDecision | None, dt: float) -> None:
        self.ctx.provenance.append(LedgerEntry(
            stage=step.stage.name,
            impl=step.stage.impl,
            evidence=step.stage.evidence,
            params_in=params,
            params_inferred=result.params_inferred,
            gate=decision,
            seed=result.seed,
            wall_time_s=round(dt, 6),
        ))
