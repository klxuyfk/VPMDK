"""Möbius calculator adapter."""

from __future__ import annotations

import sys
from typing import Any, Mapping, Sequence

from ase import Atoms
from ase.calculators.calculator import Calculator, PropertyNotImplementedError, all_changes

from ..backend_common import _declare_species, _import_optional_calculator


def _get_mobius_calculator_builder() -> Any:
    return _import_optional_calculator("MOBIUS", "rune.mobius.plugin", "build_calculator", "rune-mlff")


class _MobiusCalculator(Calculator):
    """Batch ASE properties while preserving the upstream state checks."""

    _vpmdk_periodic_translation_invariant = True

    def __init__(self, calculator: Calculator) -> None:
        self.calculator = calculator
        super().__init__()
        self.implemented_properties = calculator.implemented_properties

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "calculator"), name)

    def check_state(self, atoms: Atoms, tol: float = 1e-15) -> list[str]:
        return self.calculator.check_state(atoms, tol=tol)

    def reset(self) -> None:
        super().reset()
        self.calculator.reset()

    def calculate(
        self, atoms: Atoms | None = None, properties: Sequence[str] = ("energy",),
        system_changes: Sequence[str] = all_changes,
    ) -> None:
        evaluation_atoms = self.atoms if atoms is None else atoms
        requested = ["energy", "forces"]
        if (
            "stress" in self.implemented_properties
            and evaluation_atoms is not None
            and evaluation_atoms.cell.volume > 0
        ):
            requested.append("stress")
        elif "stress" in (properties or ()):
            raise PropertyNotImplementedError("Möbius stress requires a positive cell volume and stress support.")
        super().calculate(evaluation_atoms, requested, system_changes)
        self.calculator.calculate(self.atoms, requested, system_changes)
        # Share the upstream snapshot so VPMDK's periodic wrapping updates
        # the positions used by the delegated check_state as well.
        self.atoms = self.calculator.atoms
        self.results = self.calculator.results


def _build_mobius_calculator(tags: Mapping[str, str]) -> Any:
    root = sys.modules["vpmdk_core"]
    model = root._resolve_backend_model_reference("MOBIUS", tags.get("MODEL"))
    build = root._get_mobius_calculator_builder()
    calculator = _MobiusCalculator(build(model.value, device=root._resolve_device(tags.get("DEVICE") or None)))
    # RUNE 7f2a36c exposes the checkpoint species on its ASE batch builder.
    # _declare_species skips the check if that interface changes or is absent.
    _declare_species(calculator, lambda: calculator.batch_builder.elements)
    return calculator
