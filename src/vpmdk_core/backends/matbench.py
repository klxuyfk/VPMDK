"""Thin adapters for the optional HyFF, Mena, Möbius, BAM-V2 and ILMlip calculators."""

from __future__ import annotations

import importlib
import sys
from functools import partial
from inspect import signature
from operator import index
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, PropertyNotImplementedError, all_changes
from ase.data import atomic_numbers, chemical_symbols


DEFAULT_MENA_LOT = "mp"
DEFAULT_BAM_V2_EDGE_CHUNK = 0
_CALCULATOR_ENTRYPOINTS = {
    "HYFF": ("hyff.calculator", "HyFFCalculator", "hyff[ase]"),
    "MENA": ("lam4.calc", "MenaCalculator", "mena-lab"),
    "MOBIUS": ("rune.mobius.plugin", "build_calculator", "rune-mlff"),
    "BAM_V2": ("race_v2_torch.calculator", "RACEv2Calculator", "bam-v2"),
    "ILMLIP": ("ilmlip", "load_calculator", "ilmlip==1.0.0"),
}


def _root() -> Any:
    return sys.modules["vpmdk_core"]


def _get_matbench_calculator(backend: str) -> Any:
    module, name, package = _CALCULATOR_ENTRYPOINTS[backend]
    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as exc:
        source = "PyPI" if backend == "ILMLIP" else "the pinned Git URL"
        raise RuntimeError(
            f"{backend} calculator unavailable. Install {package} from {source} "
            "as described in the VPMDK backend environment guide."
        ) from exc


def _declare_species(calculator: Any, read_species: Callable[[], Any]) -> None:
    """Publish optional model metadata for the workdir's shared species check."""
    try:
        values = np.asarray(read_species())
        if values.ndim != 1 or not values.size:
            return
        if values.dtype.kind in "iu" and np.all((0 < values) & (values < len(chemical_symbols))):
            calculator._vpmdk_element_types = tuple(chemical_symbols[z] for z in values)
        elif values.dtype.kind == "U" and all(symbol in atomic_numbers for symbol in values):
            calculator._vpmdk_element_types = tuple(values.tolist())
    except Exception:
        # The upstream metadata is optional and may change between releases.
        pass


def _hyff_atomic_numbers(calculator: Any) -> range:
    # HyFF 0cbd49d exposes the loaded config through these private attributes.
    # _declare_species skips the check if that interface changes or is absent.
    value = calculator._eager._potential.config["model_config"]["max_z"]
    max_z = 0 if isinstance(value, (bool, np.bool_)) else index(value)
    return range(1, max_z + 1) if 0 < max_z < len(chemical_symbols) else range(0)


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


def _build_hyff_calculator(tags: Mapping[str, str]) -> Any:
    root = _root()
    model = root._resolve_backend_model_reference("HYFF", tags.get("MODEL"))
    build = root._get_matbench_calculator("HYFF")
    device = root._resolve_device(tags.get("DEVICE") or None)
    if model.kind is root.ModelReferenceKind.LOCAL_PATH:
        calculator = build(weights=model.value, engine="eager", device=device)
    else:
        calculator = build(model.value, engine="eager", device=device)
    _declare_species(calculator, lambda: _hyff_atomic_numbers(calculator))
    return calculator


def _build_mena_calculator(tags: Mapping[str, str]) -> Any:
    root = _root()
    model = root._resolve_backend_model_reference("MENA", tags.get("MODEL"))
    calculator = root._get_matbench_calculator("MENA")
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


def _build_mobius_calculator(tags: Mapping[str, str]) -> Any:
    root = _root()
    model = root._resolve_backend_model_reference("MOBIUS", tags.get("MODEL"))
    build = root._get_matbench_calculator("MOBIUS")
    calculator = _MobiusCalculator(build(model.value, device=root._resolve_device(tags.get("DEVICE") or None)))
    # RUNE 7f2a36c exposes the checkpoint species on its ASE batch builder.
    # _declare_species skips the check if that interface changes or is absent.
    _declare_species(calculator, lambda: calculator.batch_builder.elements)
    return calculator


def _build_bam_v2_calculator(tags: Mapping[str, str]) -> Any:
    root = _root()
    model = root._resolve_backend_model_reference("BAM_V2", tags.get("MODEL"))
    value = tags.get("BAM_V2_EDGE_CHUNK")
    edge_chunk = root._coerce_int_tag(value, "BAM_V2_EDGE_CHUNK") if value else DEFAULT_BAM_V2_EDGE_CHUNK
    if edge_chunk < 0:
        raise ValueError("BAM_V2_EDGE_CHUNK must be nonnegative.")
    build = root._get_matbench_calculator("BAM_V2")
    calculator = build(model.value, device=root._resolve_device(tags.get("DEVICE") or None), edge_chunk=edge_chunk)
    _declare_species(calculator, lambda: calculator.model.atomic_numbers)
    return calculator


def _ilmlip_device_name(device: Any) -> str:
    """Normalize ILMlip's CPU strings, Torch devices and JAX devices."""

    platform = getattr(device, "platform", None)
    if platform in {"gpu", "cuda"}:
        text = f"cuda:{device.id}"
    else:
        text = str(platform or device or "").strip().lower()
    kind, _, index = text.partition(":")
    if kind in {"gpu", "cuda"}:
        return f"cuda:{index}" if index and index != "0" else "cuda"
    return "cpu" if kind == "cpu" else text


def _ilmlip_checkpoint_e0(
    load: Callable[..., Any], selector: str | None, species: np.ndarray,
) -> Any:
    from ilmlip import pretrained
    import torch

    # ILMlip 1.0.0's C++ model stores e0 only in its native engine. Read
    # the same checkpoint's optional metadata without downloading it again
    # or constructing another model. If unavailable, keep the species table.
    if selector is None:
        selector = signature(load).parameters["model"].default
    path = Path(selector).expanduser()
    if not path.is_file():
        name = pretrained.canonical(selector)
        path = pretrained.find(name) if name else None
    if path is None:
        return None
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not np.array_equal(checkpoint["species"], species):
        return None
    return checkpoint.get("model", checkpoint)["atomic_energies"]


def _ilmlip_species(calculator: Any, load: Callable[..., Any], selector: str | None) -> np.ndarray:
    model = calculator.model
    species = np.asarray(model.species)
    try:
        # ILMlip 1.0.0 exposes e0 on JaxModel and atomic_energies on the
        # Torch model. An unavailable or unusable table leaves species intact.
        e0 = getattr(model, "e0", None)
        if e0 is None:
            e0 = getattr(model, "atomic_energies", None)
        if e0 is None and getattr(calculator, "engine", None) == "cpp":
            e0 = _ilmlip_checkpoint_e0(load, selector, species)
        if hasattr(e0, "detach"):
            e0 = e0.detach().cpu()
        references = np.asarray(e0)
        if (
            species.ndim == 1
            and references.shape == species.shape
            and references.dtype.kind in "fiu"
            and np.isfinite(references).all()
        ):
            trained = references != 0
            if trained.any():
                return species[trained]
    except Exception:
        pass
    return species


def _build_ilmlip_calculator(tags: Mapping[str, str]) -> Any:
    root = _root()
    model = root._resolve_backend_model_reference("ILMLIP", tags.get("MODEL"))
    load = root._get_matbench_calculator("ILMLIP")
    requested = root._resolve_device(tags.get("DEVICE") or None)
    args = () if model.kind is root.ModelReferenceKind.DEFAULT else (model.value,)
    calculator = load(*args, device=requested)
    _declare_species(calculator, lambda: _ilmlip_species(calculator, load, args[0] if args else None))
    actual = _ilmlip_device_name(getattr(calculator, "device", None))
    engine = getattr(calculator, "engine", None)
    selected = f"engine={engine}, device={actual}" if engine else f"device={actual}"
    if actual and _ilmlip_device_name(requested) not in {actual, "auto"}:
        print(f"Warning: ILMlip requested DEVICE={requested}, running with {selected}.")
    elif actual:
        print(f"ILMlip selected {selected}.")
    return calculator
