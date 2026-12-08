"""Append-only provenance ledger (DESIGN §4.4, book metric 7)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from .evidence import EvidenceLevel


class GateAction(str, Enum):
    ACCEPT = "accept"
    WARN = "warn"          # accepted, but the user should know something the check could not rule out
    RETRY = "retry"
    FALLBACK = "fallback"
    FAIL = "fail"


@dataclass(frozen=True)
class GateDecision:
    gate: str
    action: GateAction
    reason: str = ""
    params: dict[str, Any] = field(default_factory=dict)  # retry overrides or measured values

    def to_dict(self) -> dict[str, Any]:
        return {"gate": self.gate, "action": self.action.value, "reason": self.reason,
                "params": _plain(self.params)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GateDecision":
        return cls(d["gate"], GateAction(d["action"]), d.get("reason", ""), d.get("params", {}))


@dataclass(frozen=True)
class LedgerEntry:
    stage: str                 # e.g. "pass1.ptc"
    impl: str                  # implementation id and version
    evidence: EvidenceLevel
    params_in: dict[str, Any] = field(default_factory=dict)        # given by the user or config
    params_inferred: dict[str, Any] = field(default_factory=dict)  # estimated from the data
    gate: GateDecision | None = None
    seed: int | None = None
    wall_time_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["evidence"] = self.evidence.label
        d["params_in"] = _plain(self.params_in)
        d["params_inferred"] = _plain(self.params_inferred)
        d["gate"] = self.gate.to_dict() if self.gate else None
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LedgerEntry":
        return cls(
            stage=d["stage"],
            impl=d["impl"],
            evidence=EvidenceLevel.from_label(d["evidence"]),
            params_in=d.get("params_in", {}),
            params_inferred=d.get("params_inferred", {}),
            gate=GateDecision.from_dict(d["gate"]) if d.get("gate") else None,
            seed=d.get("seed"),
            wall_time_s=d.get("wall_time_s", 0.0),
        )


@dataclass
class Provenance:
    entries: list[LedgerEntry] = field(default_factory=list)
    versions: dict[str, str] = field(default_factory=dict)
    root_seed: int | None = None

    def append(self, entry: LedgerEntry) -> None:
        self.entries.append(entry)

    def evidence(self) -> EvidenceLevel:
        return EvidenceLevel.combine(e.evidence for e in self.entries)

    def gate_events(self) -> list[LedgerEntry]:
        """Entries where a gate did anything other than accept: what `meridian inspect` shows first."""
        return [e for e in self.entries if e.gate and e.gate.action is not GateAction.ACCEPT]

    def to_dict(self) -> dict[str, Any]:
        return {"versions": self.versions, "root_seed": self.root_seed,
                "entries": [e.to_dict() for e in self.entries]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Provenance":
        return cls([LedgerEntry.from_dict(e) for e in d.get("entries", [])],
                   dict(d.get("versions", {})), d.get("root_seed"))

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, s: str) -> "Provenance":
        return cls.from_dict(json.loads(s))


def _plain(obj: Any) -> Any:
    """Convert numpy scalars/arrays and tuples so a ledger is JSON-serializable and round-trips."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Enum):
        return obj.value
    return obj
