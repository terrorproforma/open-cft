"""Explicit base-plus-residual multi-fidelity surrogate composition.

Bridges GraPHIC's natural fidelity ladder without anonymous data blending:
  ``tier0_2d`` (fast 2D-rz) -> ``tier1_3d3v`` (high-res 3D3V spokes) -> ``tier2_exp`` (LIF / thrust stand).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor, nn

from .contracts import SurrogateBatch, SurrogateMode, SurrogateOutput


@dataclass(frozen=True, slots=True)
class FidelitySpec:
    fidelity_id: str
    parent_id: str | None = None

    def __post_init__(self) -> None:
        if not self.fidelity_id:
            raise ValueError("fidelity_id must be non-empty")
        if self.parent_id == self.fidelity_id:
            raise ValueError("a fidelity cannot be its own parent")


class MultiFidelitySurrogate(nn.Module):
    """Composes a base surrogate with additive residual models along a DAG chain."""

    def __init__(
        self,
        base_model: nn.Module,
        *,
        base_fidelity: str = "tier0_2d",
        residual_models: Mapping[str, nn.Module] | None = None,
        specs: Mapping[str, FidelitySpec] | None = None,
    ) -> None:
        super().__init__()
        residual_models = dict(residual_models or {})
        specs = dict(specs or {})
        if set(residual_models) != set(specs):
            raise ValueError("residual_models and specs must have identical fidelity IDs")
        self.base_model = base_model
        self.base_fidelity = base_fidelity
        self.residual_models = nn.ModuleDict(residual_models)
        self.specs = specs
        self._validate_graph()

    def _validate_graph(self) -> None:
        valid = {self.base_fidelity, *self.specs}
        for fid, spec in self.specs.items():
            if spec.parent_id not in valid:
                raise ValueError(f"Unknown parent fidelity {spec.parent_id!r} for {fid!r}")
            seen = {fid}
            cur = spec.parent_id
            while cur != self.base_fidelity:
                if cur is None or cur not in self.specs:
                    raise ValueError(f"Fidelity {fid!r} does not reach base {self.base_fidelity!r}")
                if cur in seen:
                    raise ValueError("Fidelity graph contains a cycle")
                seen.add(cur)
                cur = self.specs[cur].parent_id

    def chain(self, fidelity_id: str) -> tuple[str, ...]:
        if fidelity_id == self.base_fidelity:
            return ()
        if fidelity_id not in self.specs:
            raise KeyError(f"Unknown fidelity_id: {fidelity_id!r}")
        rev: list[str] = []
        cur: str | None = fidelity_id
        while cur != self.base_fidelity:
            assert cur is not None
            rev.append(cur)
            cur = self.specs[cur].parent_id
        return tuple(reversed(rev))

    @staticmethod
    def _combine_logvar(a: Tensor | None, b: Tensor | None) -> Tensor | None:
        if a is None:
            return b
        if b is None:
            return a
        return torch.logaddexp(a, b)

    def forward(
        self,
        batch: SurrogateBatch,
        *,
        fidelity_id: str | None = None,
        mode: SurrogateMode = "full_field",
    ) -> SurrogateOutput:
        target_fid = fidelity_id or batch.fidelity_id or self.base_fidelity
        out: SurrogateOutput = self.base_model(batch, mode=mode)
        for fid in self.chain(target_fid):
            delta: SurrogateOutput = self.residual_models[fid](batch, mode=mode)
            out = SurrogateOutput(
                field_mean=None if out.field_mean is None else out.field_mean + delta.field_mean,
                field_logvar=self._combine_logvar(out.field_logvar, delta.field_logvar),
                objective_mean=(
                    None if out.objective_mean is None else out.objective_mean + delta.objective_mean
                ),
                objective_logvar=self._combine_logvar(out.objective_logvar, delta.objective_logvar),
                mode=mode,
                metadata={**out.metadata, "fidelity_id": target_fid},
            )
        return out
