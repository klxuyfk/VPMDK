"""AtomicFlow-F ASE calculator adapter."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from typing import Any

import numpy as np
from ase.data import chemical_symbols

from ..backend_common import _declare_species, _import_optional_calculator


def _get_atomicflow_calculator_cls() -> Any:
    return _import_optional_calculator(
        "ATOMICFLOW", "prophet_flow.calculator", "AtomicFlowCalculator", "atomicflow-f",
    )


def _atomicflow_atomic_numbers(calculator: Any) -> np.ndarray:
    # AtomicFlow-F d5941de stores negative sentinel values for unsupported
    # elements. _declare_species skips the check if this optional data is absent.
    mapping = calculator.pes_model.z2species
    if hasattr(mapping, "detach"):
        mapping = mapping.detach().cpu()
    mapping = np.asarray(mapping)
    if mapping.ndim != 1 or mapping.dtype.kind not in "iu":
        return np.empty(0, dtype=int)
    return np.flatnonzero(mapping[1:len(chemical_symbols)] >= 0) + 1


def _build_atomicflow_calculator(tags: Mapping[str, str]) -> Any:
    root = sys.modules["vpmdk_core"]
    model = root._resolve_backend_model_reference("ATOMICFLOW", tags.get("MODEL"))
    build = root._get_atomicflow_calculator_cls()
    calculator = build(
        checkpoint_path=model.value,
        device=root._resolve_device(tags.get("DEVICE") or None),
    )
    _declare_species(calculator, lambda: _atomicflow_atomic_numbers(calculator))
    return calculator
