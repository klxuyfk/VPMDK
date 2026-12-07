"""HyFF eager calculator adapter."""

from __future__ import annotations

import sys
from operator import index
from typing import Any, Mapping

import numpy as np
from ase.data import chemical_symbols

from ..backend_common import _declare_species, _import_optional_calculator


def _get_hyff_calculator_cls() -> Any:
    return _import_optional_calculator("HYFF", "hyff.calculator", "HyFFCalculator", "hyff[ase]")


def _hyff_atomic_numbers(calculator: Any) -> range:
    # HyFF 0cbd49d exposes the loaded config through these private attributes.
    # _declare_species skips the check if that interface changes or is absent.
    value = calculator._eager._potential.config["model_config"]["max_z"]
    max_z = 0 if isinstance(value, (bool, np.bool_)) else index(value)
    return range(1, max_z + 1) if 0 < max_z < len(chemical_symbols) else range(0)


def _build_hyff_calculator(tags: Mapping[str, str]) -> Any:
    root = sys.modules["vpmdk_core"]
    model = root._resolve_backend_model_reference("HYFF", tags.get("MODEL"))
    build = root._get_hyff_calculator_cls()
    device = root._resolve_device(tags.get("DEVICE") or None)
    if model.kind is root.ModelReferenceKind.LOCAL_PATH:
        calculator = build(weights=model.value, engine="eager", device=device)
    else:
        calculator = build(model.value, engine="eager", device=device)
    _declare_species(calculator, lambda: _hyff_atomic_numbers(calculator))
    return calculator
