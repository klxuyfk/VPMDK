"""Mena-LAM-6 calculator adapter."""

from __future__ import annotations

import sys
from functools import partial
from typing import Any, Mapping

import numpy as np
from ase import Atoms
from ase.data import chemical_symbols

from ..backend_common import _import_optional_calculator


DEFAULT_MENA_LOT = "mp"


def _get_mena_calculator_cls() -> Any:
    return _import_optional_calculator("MENA", "lam4.calc", "MenaCalculator", "mena-lab")


def _mena_element_types(calculator: Any, atoms: Atoms) -> tuple[str, ...]:
    # Mena-Lab 1ec64b0 uses this lookup for the resolved theory and +U choice.
    # Missing entries are zero. The shared check skips this optional private
    # lookup if it changes or is absent.
    source, _ = calculator._resolve_lot_cached(atoms)
    numbers = np.arange(1, len(chemical_symbols))
    _, _, references = calculator._ref_energies_kcal(
        source.name, source.domain, bool(atoms.pbc.any()), numbers, 0.0, 1,
    )
    references = np.asarray(references)
    if (
        references.shape != numbers.shape
        or references.dtype.kind not in "fiu"
        or not np.isfinite(references).all()
    ):
        return ()
    return tuple(chemical_symbols[z] for z in numbers[references != 0])


def _validate_mena_lot(lot: str) -> None:
    try:
        from lam4.calc.physics import resolve_lot_and_u
    except ImportError:
        # Mena-Lab 1ec64b0 provides this resolver. Leave validation to the
        # calculator if another checkout does not expose it here.
        return

    # Check the selector without fixing the actual structure-dependent +U choice.
    try:
        resolve_lot_and_u(Atoms(), lot)
    except ValueError:
        raise
    except Exception:
        # An incompatible optional resolver can validate at inference time.
        pass


def _build_mena_calculator(tags: Mapping[str, str]) -> Any:
    root = sys.modules["vpmdk_core"]
    model = root._resolve_backend_model_reference("MENA", tags.get("MODEL"))
    calculator = root._get_mena_calculator_cls()
    lot = tags.get("MENA_LOT") or DEFAULT_MENA_LOT
    _validate_mena_lot(lot)
    loaded = calculator.from_checkpoint(
        model.value,
        device=root._resolve_device(tags.get("DEVICE") or None),
        lot=lot,
    )
    try:
        loaded._vpmdk_element_types = partial(_mena_element_types, loaded)
    except AttributeError:
        pass
    return loaded
