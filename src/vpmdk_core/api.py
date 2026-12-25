"""Public library API built on top of the legacy backend integrations."""

from __future__ import annotations

import sys
from dataclasses import replace
from typing import Any

from .compat.vasp import VaspCompatConfig
from .charge_density import predict_charge_density
from .execution import execute_md, execute_relaxation, execute_single_point
from .models import (
    BackendCapabilities,
    BackendConfig,
    BackendSpec,
    ChargeDensityResult,
    MDConfig,
    MDResult,
    RelaxConfig,
    RelaxResult,
    RunContext,
    SinglePointConfig,
    SinglePointResult,
    coerce_backend_config,
)


def _root():
    return sys.modules["vpmdk_core"]


def _derive_structure_from_atoms(atoms, structure=None):
    """Return an explicit structure or derive one from ASE atoms when possible."""

    if structure is not None:
        return structure
    adaptor = getattr(_root(), "AseAtomsAdaptor", None)
    if adaptor is None:
        return None
    get_structure = getattr(adaptor, "get_structure", None)
    if callable(get_structure):
        try:
            return get_structure(atoms)
        except Exception:
            return None
    return None


def _require_backend_config(backend: object) -> BackendConfig:
    """Return a validated public backend config."""

    if not isinstance(backend, BackendConfig):
        raise TypeError(
            "Public Python API backend arguments must be BackendConfig instances."
        )
    return backend


_BASE_CAPABILITIES: dict[str, BackendCapabilities] = {
    "ALIGNN": BackendCapabilities(),
    "ATOMICFLOW": BackendCapabilities(metadata={"mixed_pbc": False, "stress_requires_full_pbc": True}),
    "BAM": BackendCapabilities(),
    "BAM_V2": BackendCapabilities(metadata={"mixed_pbc": True, "stress_requires_full_pbc": True}),
    "CHGNET": BackendCapabilities(spin=True),
    "HYFF": BackendCapabilities(metadata={"mixed_pbc": False, "stress_requires_full_pbc": True}),
    "ILMLIP": BackendCapabilities(metadata={
        "mixed_pbc": True, "stress_requires_pbc": True, "stress_requires_volume": True,
    }),
    "MENA": BackendCapabilities(metadata={"mixed_pbc": True, "stress_requires_full_pbc": True}),
    "MOBIUS": BackendCapabilities(metadata={"mixed_pbc": True, "stress_requires_volume": True}),
    "MATGL": BackendCapabilities(spin=False),
    "M3GNET": BackendCapabilities(spin=False),
    "MACE": BackendCapabilities(spin=True, fine_tune=True),
    "MACE_SOYO": BackendCapabilities(),
    "PROPHET": BackendCapabilities(),
    "MATTERSIM": BackendCapabilities(),
    "MATLANTIS": BackendCapabilities(uncertainty=False),
    "EQNORM": BackendCapabilities(fine_tune=True),
    "MATRIS": BackendCapabilities(),
    "ALPHANET": BackendCapabilities(),
    "HIENET": BackendCapabilities(),
    "NEQUIX": BackendCapabilities(fine_tune=True),
    "SEVENNET": BackendCapabilities(spin=False),
    "FLASHTP": BackendCapabilities(spin=False),
    "ALLEGRO": BackendCapabilities(fine_tune=True),
    "NEQUIP": BackendCapabilities(fine_tune=True),
    "ORB": BackendCapabilities(),
    "UPET": BackendCapabilities(fine_tune=True),
    "TACE": BackendCapabilities(spin=True, fine_tune=True),
    "EQUFLASH": BackendCapabilities(),
    "EQUIFORMER_V3": BackendCapabilities(fine_tune=True),
    "FAIRCHEM": BackendCapabilities(fine_tune=True),
    "FAIRCHEM_V2": BackendCapabilities(fine_tune=True),
    "ESEN": BackendCapabilities(fine_tune=True),
    "FAIRCHEM_V1": BackendCapabilities(fine_tune=True),
    "GRACE": BackendCapabilities(fine_tune=True),
    "DEEPMD": BackendCapabilities(fine_tune=True),
}

_STRUCTURE_INPUT_BACKENDS = frozenset({"ALPHANET", "DEEPMD"})


def _resolve_backend_default_model(name: str) -> str | None:
    """Return the model name the active backend implementation selects."""

    root = _root()
    normalized = name.upper()
    if normalized == "ORB":
        # ORB's named model is selected by ORB_MODEL; MODEL is an optional
        # local weights override and therefore has a separate resolver policy.
        return root.DEFAULT_ORB_MODEL
    try:
        return root._resolve_backend_model_reference(normalized, None).value
    except ValueError:
        # Required-MODEL backends intentionally have no default.
        return None


def _backend_available(name: str) -> bool:
    """Return whether the named backend appears usable in the current environment."""

    root = _root()
    checks = {
        "ALIGNN": lambda: root._get_alignn_calculator_cls() is not None,
        "ATOMICFLOW": lambda: root._get_atomicflow_calculator_cls() is not None,
        "BAM": lambda: root.BAMCalculator is not None,
        "BAM_V2": lambda: root._get_bam_v2_calculator_cls() is not None,
        "CHGNET": lambda: root.CHGNetCalculator is not None,
        "HYFF": lambda: root._get_hyff_calculator_cls() is not None,
        "ILMLIP": lambda: root._get_ilmlip_calculator_loader() is not None,
        "MENA": lambda: root._get_mena_calculator_cls() is not None,
        "MOBIUS": lambda: root._get_mobius_calculator_builder() is not None,
        "MATGL": lambda: root.M3GNetCalculator is not None,
        "M3GNET": lambda: root.M3GNetCalculator is not None,
        "MACE": lambda: root.MACECalculator is not None,
        "MACE_SOYO": lambda: root._get_mace_soyo_calculator_cls() is not None,
        "PROPHET": lambda: root.ProphetCalculator is not None,
        "MATTERSIM": lambda: root.MatterSimCalculator is not None,
        "MATLANTIS": lambda: (
            root.MatlantisEstimator is not None
            and root.MatlantisASECalculator is not None
            and root.EstimatorCalcMode is not None
        ),
        "EQNORM": lambda: root.EqnormCalculator is not None,
        "MATRIS": lambda: root.MatRISCalculator is not None,
        "ALPHANET": lambda: root.AlphaNetCalculator is not None,
        "HIENET": lambda: root.HIENetCalculator is not None,
        "NEQUIX": lambda: root.NequixCalculator is not None,
        "SEVENNET": lambda: root.SevenNetCalculator is not None,
        "FLASHTP": lambda: root._is_sevennet_flash_available(),
        "ALLEGRO": lambda: root.NequIPCalculator is not None,
        "NEQUIP": lambda: root.NequIPCalculator is not None,
        "ORB": lambda: (
            root.ORBCalculator is not None and root.ORB_PRETRAINED_MODELS is not None
        ),
        "UPET": lambda: root.UPETCalculator is not None,
        "TACE": lambda: root.TACEAseCalc is not None,
        "EQUFLASH": lambda: root._get_equflash_calculator_cls() is not None,
        "EQUIFORMER_V3": lambda: root._is_equiformer_v3_available(),
        "FAIRCHEM": lambda: root.FAIRChemCalculator is not None,
        "FAIRCHEM_V2": lambda: root.FAIRChemCalculator is not None,
        "ESEN": lambda: root.FAIRChemCalculator is not None,
        "FAIRCHEM_V1": lambda: (
            root._get_fairchem_v1_calculator_cls() is not None
            or root._get_fairchem_v1_predictor_cls() is not None
        ),
        "GRACE": lambda: root.TPCalculator is not None and root.grace_fm is not None,
        "DEEPMD": lambda: root.DeePMDCalculator is not None,
    }
    checker = checks.get(name, lambda: True)
    try:
        return bool(checker())
    except Exception:
        return False


def _resolve_backend_capabilities(config: BackendConfig) -> BackendCapabilities:
    """Return capabilities for one backend config after applying config-specific hints."""

    base = _BASE_CAPABILITIES.get(config.mlp, BackendCapabilities())
    metadata = dict(base.metadata)
    if config.mlp == "MATRIS":
        task = str(config.options.get("MATRIS_TASK", "efs")).strip().lower()
        if task == "e":
            return BackendCapabilities(
                energy=True,
                forces=False,
                stress=False,
                spin=base.spin,
                fine_tune=base.fine_tune,
                uncertainty=base.uncertainty,
                metadata={**metadata, "matris_task": task},
            )
        if task == "ef":
            return BackendCapabilities(
                energy=True,
                forces=True,
                stress=False,
                spin=base.spin,
                fine_tune=base.fine_tune,
                uncertainty=base.uncertainty,
                metadata={**metadata, "matris_task": task},
            )
        metadata["matris_task"] = task
    return BackendCapabilities(
        energy=base.energy,
        forces=base.forces,
        stress=base.stress,
        spin=base.spin,
        fine_tune=base.fine_tune,
        uncertainty=base.uncertainty,
        metadata=metadata,
    )


def list_backends() -> list[BackendSpec]:
    """Return all known backend entrypoints and their capability metadata."""

    root = _root()
    names = sorted(
        {
            *getattr(root, "_CALCULATOR_BUILDERS", {}).keys(),
            *getattr(root, "_SIMPLE_CALCULATORS", {}).keys(),
        }
    )
    specs: list[BackendSpec] = []
    for name in names:
        config = BackendConfig(mlp=name)
        specs.append(
            BackendSpec(
                name=name,
                default_model=_resolve_backend_default_model(name),
                supports_structure_input=name in _STRUCTURE_INPUT_BACKENDS,
                capabilities=_resolve_backend_capabilities(config),
                available=_backend_available(name),
            )
        )
    return specs


def get_backend_capabilities(
    config_or_name: BackendConfig | str,
    **backend_kwargs: Any,
) -> BackendCapabilities:
    """Return resolved capability metadata for one backend selection."""

    if isinstance(config_or_name, BackendConfig):
        config = config_or_name.with_options(**backend_kwargs) if backend_kwargs else config_or_name
    else:
        config = BackendConfig(mlp=config_or_name, options=backend_kwargs)
    return _resolve_backend_capabilities(config)


def build_calculator(
    backend: BackendConfig,
    *,
    structure=None,
):
    """Build an ASE calculator from ``BackendConfig``."""

    config = coerce_backend_config(_require_backend_config(backend))
    return _root()._build_calculator_from_tags(config.to_legacy_tags(), structure=structure)


def get_calculator(
    backend: BackendConfig,
    *,
    structure=None,
):
    """Return an ASE calculator from ``BackendConfig``."""

    return build_calculator(backend, structure=structure)


def single_point(
    atoms,
    backend: BackendConfig | None = None,
    *,
    calculator=None,
    structure=None,
    config: SinglePointConfig | None = None,
    observer=None,
    compatibility: VaspCompatConfig | None = None,
) -> SinglePointResult:
    """Run a single-point evaluation using either a supplied or constructed calculator."""

    if calculator is None:
        if backend is None:
            raise ValueError("single_point() requires either calculator=... or backend=...")
        structure = _derive_structure_from_atoms(atoms, structure)
        calculator = build_calculator(backend, structure=structure)
    config = config or SinglePointConfig()
    context = RunContext(
        mode="single_point",
        ibrion=config.effective_ibrion,
        isif=config.effective_isif,
        vasp_compat=compatibility,
    )
    return execute_single_point(
        atoms,
        calculator,
        config=config,
        observer=observer,
        context=context,
    )


def relax(
    atoms,
    backend: BackendConfig | None = None,
    *,
    calculator=None,
    structure=None,
    config: RelaxConfig | None = None,
    steps: int = 200,
    fmax: float = 0.02,
    relax_cell: bool = False,
    pressure_kbar: float | None = None,
    energy_tolerance: float | None = None,
    observer=None,
    compatibility: VaspCompatConfig | None = None,
) -> RelaxResult:
    """Run a relaxation using the stable library API."""

    if calculator is None:
        if backend is None:
            raise ValueError("relax() requires either calculator=... or backend=...")
        structure = _derive_structure_from_atoms(atoms, structure)
        calculator = build_calculator(backend, structure=structure)
    config = config or RelaxConfig(
        steps=steps,
        fmax=fmax,
        relax_cell=relax_cell,
        pressure_kbar=pressure_kbar,
        energy_tolerance=energy_tolerance,
    )
    if (
        compatibility is not None
        and compatibility.pstress_kbar is None
        and config.pressure_kbar is not None
    ):
        compatibility = replace(compatibility, pstress_kbar=config.pressure_kbar)
    context = RunContext(
        mode="relax",
        ibrion=config.effective_ibrion,
        isif=config.effective_stress_isif,
        vasp_compat=compatibility,
    )
    return execute_relaxation(
        atoms,
        calculator,
        config=config,
        observer=observer,
        context=context,
    )


def md(
    atoms,
    backend: BackendConfig | None = None,
    *,
    calculator=None,
    structure=None,
    config: MDConfig | None = None,
    temperature: float = 300.0,
    steps: int = 1000,
    timestep: float = 1.0,
    thermostat: str = "nve",
    temperature_end: float | None = None,
    thermostat_kwargs: dict[str, float] | None = None,
    smass: float | None = None,
    initialize_velocities: bool | None = None,
    observer=None,
    compatibility: VaspCompatConfig | None = None,
) -> MDResult:
    """Run molecular dynamics using the stable library API."""

    if calculator is None:
        if backend is None:
            raise ValueError("md() requires either calculator=... or backend=...")
        structure = _derive_structure_from_atoms(atoms, structure)
        calculator = build_calculator(backend, structure=structure)
    config = config or MDConfig(
        steps=steps,
        temperature=temperature,
        timestep_fs=timestep,
        thermostat=thermostat,
        temperature_end=temperature_end,
        thermostat_kwargs=dict(thermostat_kwargs or {}),
        smass=smass,
        initialize_velocities=initialize_velocities,
    )
    context = RunContext(
        mode="md",
        ibrion=0,
        isif=config.effective_isif,
        potim=config.timestep_fs,
        mdalgo=config.effective_mdalgo,
        vasp_compat=compatibility,
        smass=config.compat.incar_smass if config.compat is not None else None,
    )
    return execute_md(
        atoms,
        calculator,
        config=config,
        observer=observer,
        context=context,
    )
