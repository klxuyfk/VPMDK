"""ILMlip calculator adapter."""

from __future__ import annotations

import sys
from inspect import signature
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from ..backend_common import _declare_species, _import_optional_calculator


def _get_ilmlip_calculator_loader() -> Any:
    return _import_optional_calculator("ILMLIP", "ilmlip", "load_calculator", "ilmlip==1.0.0", source="PyPI")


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
    root = sys.modules["vpmdk_core"]
    model = root._resolve_backend_model_reference("ILMLIP", tags.get("MODEL"))
    load = root._get_ilmlip_calculator_loader()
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
