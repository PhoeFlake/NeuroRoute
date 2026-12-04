"""Budget controller and duplicate-call loop guard for Stage 1 orchestration."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from .schemas import BudgetEvent, LoopGuardEvent, WorkerSpec

_WS_RE = re.compile(r"\s+")


def _normalize_value(val: Any) -> Any:
    if isinstance(val, str):
        return _WS_RE.sub(" ", val.strip().lower())
    if isinstance(val, dict):
        return {str(k).strip().lower(): _normalize_value(v) for k, v in sorted(val.items())}
    if isinstance(val, list):
        return [_normalize_value(v) for v in val]
    return val


class LoopGuard:
    """Prevents repeated identical worker invocations by hashing (worker_name, normalized_inputs)."""

    def __init__(self) -> None:
        self._seen: Dict[str, str] = {}
        self.events: List[LoopGuardEvent] = []

    @staticmethod
    def signature(worker_name: str, instruction: str, inputs: Dict[str, Any]) -> str:
        canonical = {
            "worker": worker_name.strip().lower(),
            "instruction": _normalize_value(instruction),
            "inputs": _normalize_value(inputs or {}),
        }
        raw = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def check_and_register(
        self,
        subtask_id: str,
        worker_name: str,
        instruction: str,
        inputs: Dict[str, Any],
    ) -> Tuple[bool, Optional[str]]:
        sig = self.signature(worker_name, instruction, inputs)
        if sig in self._seen:
            first_id = self._seen[sig]
            reason = (
                f"Loop guard blocked duplicate call to '{worker_name}' "
                f"(matches earlier subtask '{first_id}', sig={sig})."
            )
            self.events.append(
                LoopGuardEvent(
                    subtask_id=subtask_id,
                    worker_name=worker_name,
                    signature=sig,
                    reason=reason,
                )
            )
            return False, reason
        self._seen[sig] = subtask_id
        return True, None


class BudgetController:
    """Enforces max_cost_usd, max_latency_ms, max_subtasks (<=5), and max_depth (<=3)."""

    def __init__(
        self,
        max_cost_usd: float,
        max_latency_ms: float,
        max_subtasks: int = 5,
        max_depth: int = 3,
    ) -> None:
        self.max_cost_usd = float(max_cost_usd)
        self.max_latency_ms = float(max_latency_ms)
        self.max_subtasks = max(1, min(5, int(max_subtasks)))
        self.max_depth = max(1, min(3, int(max_depth)))
        self.spent_cost_usd: float = 0.0
        self.elapsed_latency_ms: float = 0.0
        self.executed_subtasks: int = 0
        self.events: List[BudgetEvent] = []

    def record_overhead(self, cost_usd: float, latency_ms: float) -> None:
        """Charge non-worker overhead (such as planner calls) against the shared run budget."""
        self.spent_cost_usd = round(self.spent_cost_usd + max(0.0, cost_usd), 6)
        self.elapsed_latency_ms = round(self.elapsed_latency_ms + max(0.0, latency_ms), 2)

    def can_execute(self, subtask_id: str, worker_spec: WorkerSpec) -> Tuple[bool, Optional[str]]:
        if self.executed_subtasks >= self.max_subtasks:
            return self._deny(
                subtask_id,
                worker_spec.name,
                f"Subtask cap reached ({self.executed_subtasks}/{self.max_subtasks}).",
            )
        if self.spent_cost_usd >= self.max_cost_usd:
            return self._deny(
                subtask_id,
                worker_spec.name,
                f"Cost budget exhausted (${self.spent_cost_usd:.6f} >= ${self.max_cost_usd:.6f}).",
            )
        if self.elapsed_latency_ms >= self.max_latency_ms:
            return self._deny(
                subtask_id,
                worker_spec.name,
                f"Latency budget exhausted ({self.elapsed_latency_ms:.0f}ms >= {self.max_latency_ms:.0f}ms).",
            )
        return True, None

    def record_wave(self, wave_costs: List[float], wave_latencies: List[float], count: int) -> None:
        """Record cost (sum of all calls) and wall-clock critical path latency (max of parallel wave)."""
        self.spent_cost_usd = round(self.spent_cost_usd + sum(max(0.0, c) for c in wave_costs), 6)
        if wave_latencies:
            self.elapsed_latency_ms = round(
                self.elapsed_latency_ms + max(max(0.0, l) for l in wave_latencies), 2
            )
        self.executed_subtasks += count

    def _deny(self, subtask_id: str, worker_name: str, reason: str) -> Tuple[bool, str]:
        self.events.append(
            BudgetEvent(
                subtask_id=subtask_id,
                worker_name=worker_name,
                reason=reason,
                spent_cost_usd=self.spent_cost_usd,
                max_cost_usd=self.max_cost_usd,
                elapsed_latency_ms=self.elapsed_latency_ms,
                max_latency_ms=self.max_latency_ms,
            )
        )
        return False, reason
