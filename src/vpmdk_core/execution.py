"""Filesystem-independent execution helpers for the public API."""

from __future__ import annotations

import sys

import numpy as np

from .models import (
    CalculationResult,
    MDConfig,
    MDResult,
    RelaxConfig,
    RelaxResult,
    RunContext,
    RunStep,
    SinglePointConfig,
    SinglePointResult,
)
from .observers import coerce_observer
from .runtime.common import _degrees_of_freedom_or_none
from .runtime.md import (
    _ConstantVelocity,
    _NoseHoover,
    _incar_md_degrees_of_freedom,
    _incar_md_method,
    _nose_hoover_mass,
)


def _root():
    return sys.modules["vpmdk_core"]


def _build_result(atoms, calculator, potential_energy: float) -> CalculationResult:
    """Return common result fields for the final structure."""

    root = _root()
    forces = root._safe_get_forces(atoms)
    stress = root._safe_get_stress_matrix(atoms, mode="full")
    resolved_calculator = getattr(atoms, "calc", None)
    snapshot = atoms.copy()
    snapshot.calc = resolved_calculator
    return CalculationResult(
        atoms=snapshot,
        calculator=resolved_calculator if resolved_calculator is not None else calculator,
        potential_energy=float(potential_energy),
        forces=forces,
        stress=stress,
    )


def _wrap_atoms_preserving_calculator_cache(
    atoms, *, integration_positions: np.ndarray | None = None
) -> None:
    """Wrap periodic positions, preserving only a known-invariant ASE result.

    ASE calculators remember a copy of the coordinates used for their latest
    result and compare that copy with ``atoms`` on every property read.  A
    periodic wrap changes Cartesian coordinates by lattice vectors, so the
    exact comparison normally triggers another backend calculation. Move the
    cached coordinate snapshot by the same translations for built-in force
    fields, which are invariant under periodic-image translations.

    Other calculators keep the conservative behavior unless they explicitly
    opt in with ``_vpmdk_periodic_translation_invariant = True``.  This matters
    for otherwise valid custom calculators with absolute-coordinate external
    fields: their energy and forces really do change when positions are
    wrapped, so reusing their pre-wrap result would be incorrect.
    """

    calculator = getattr(atoms, "calc", None)
    before_positions = np.asarray(atoms.get_positions(), dtype=float).copy()
    atoms.wrap()
    after_positions = np.asarray(atoms.get_positions(), dtype=float)
    if np.array_equal(before_positions, after_positions) or calculator is None:
        return

    # MD temporarily installs VPMDK's divergence guard around the user's
    # calculator.  Unwrap that one known internal layer before deciding whether
    # the underlying implementation guarantees periodic-image invariance.
    invariant_calculator = getattr(
        calculator, "_vpmdk_inner_calculator", calculator
    )
    invariance_marker = "_vpmdk_periodic_translation_invariant"
    try:
        instance_opt_in = vars(invariant_calculator).get(invariance_marker) is True
    except TypeError:
        instance_opt_in = False
    explicitly_invariant = (
        instance_opt_in
        or type(invariant_calculator).__dict__.get(invariance_marker) is True
    )
    matlantis_calculator_type = getattr(_root(), "MatlantisASECalculator", None)
    is_official_matlantis = (
        isinstance(matlantis_calculator_type, type)
        and type(invariant_calculator) is matlantis_calculator_type
    )
    if not (explicitly_invariant or is_official_matlantis):
        return

    try:
        cached_atoms = calculator.atoms
        check_state = calculator.check_state
    except (AttributeError, TypeError):
        return
    if cached_atoms is None or cached_atoms is atoms or not callable(check_state):
        return

    before_atoms = atoms.copy()
    before_atoms.positions[:] = before_positions
    try:
        if check_state(before_atoms):
            return
        cached_atoms.positions[:] = after_positions
    except (AttributeError, TypeError, ValueError):
        # A nonstandard calculator owns its cache representation.  Recomputing
        # is slower but safe, while guessing how to mutate it is not.
        return

    # ASE's Nose-Hoover integrator keeps its own positions and copies them
    # back to Atoms before querying forces. Keep that copy in the same image.
    if isinstance(integration_positions, np.ndarray) and np.array_equal(
        integration_positions, before_positions
    ):
        integration_positions[:] = after_positions


def execute_single_point(
    atoms,
    calculator,
    *,
    config: SinglePointConfig | None = None,
    observer=None,
    context: RunContext | None = None,
) -> SinglePointResult:
    """Run one energy/forces evaluation, plus stress when exposed, without writing files."""

    root = _root()
    config = config or SinglePointConfig()
    observer = coerce_observer(observer)
    context = context or RunContext(
        mode="single_point",
        ibrion=config.effective_ibrion,
        isif=config.effective_isif,
    )
    atoms.calc = root._resolve_calculator(calculator)

    if observer is not None:
        observer.on_start(atoms, context)

    energy = float(atoms.get_potential_energy())
    kinetic_energy = root._extract_numeric_attribute(atoms, ("get_kinetic_energy",))
    temperature = root._extract_numeric_attribute(atoms, ("get_temperature",))
    step = RunStep(
        index=1,
        potential_energy=energy,
        total_energy=energy + kinetic_energy,
        kinetic_energy=kinetic_energy,
        temperature=temperature,
    )
    if observer is not None:
        observer.on_step(atoms, step, context)

    common = _build_result(atoms, calculator, energy)
    result = SinglePointResult(
        atoms=common.atoms,
        calculator=common.calculator,
        potential_energy=common.potential_energy,
        forces=common.forces,
        stress=common.stress,
    )
    if observer is not None:
        observer.on_finish(atoms, result, context)
    return result


def execute_relaxation(
    atoms,
    calculator,
    *,
    config: RelaxConfig,
    observer=None,
    context: RunContext | None = None,
) -> RelaxResult:
    """Run a geometry optimization without implicit filesystem side effects."""

    root = _root()
    observer = coerce_observer(observer)
    context = context or RunContext(
        mode="relax",
        ibrion=config.effective_ibrion,
        isif=config.effective_stress_isif,
    )
    atoms.calc = root._resolve_calculator(calculator)
    if observer is not None:
        observer.on_start(atoms, context)

    if config.steps == 0:
        energy = float(atoms.get_potential_energy())
        fallback_step = RunStep(index=1, potential_energy=energy, total_energy=energy)
        if observer is not None:
            observer.on_step(atoms, fallback_step, context)
        common = _build_result(atoms, calculator, energy)
        result = RelaxResult(
            atoms=common.atoms,
            calculator=common.calculator,
            potential_energy=common.potential_energy,
            forces=common.forces,
            stress=common.stress,
            steps=[fallback_step],
            converged=False,
        )
        if observer is not None:
            observer.on_finish(atoms, result, context)
        return result

    recorded_steps: list[RunStep] = []
    scalar_pressure = (
        config.pressure_kbar * root.KBAR_TO_EV_PER_A3
        if config.pressure_kbar is not None
        else None
    )
    scalar_pressure_kwarg = scalar_pressure if scalar_pressure is not None else 0.0
    isif = config.effective_isif
    builder, freeze_required = root._make_relaxation_builder(
        isif,
        scalar_pressure,
        scalar_pressure_kwarg,
    )

    previous_energy: float | None = None
    relax_object = None
    dyn = None
    converged: bool | None = None
    with root._temporarily_freeze_atoms(atoms, freeze_required):
        relax_object = builder(atoms)
        dyn = root.BFGS(relax_object, logfile=None)

        def _record_step() -> None:
            nonlocal previous_energy
            target = getattr(relax_object, "atoms", atoms)
            energy = float(target.get_potential_energy())
            previous_energy = energy
            step = RunStep(
                index=len(recorded_steps) + 1,
                potential_energy=energy,
                total_energy=energy,
            )
            recorded_steps.append(step)
            if observer is not None:
                observer.on_step(target, step, context)

        dyn.attach(_record_step)
        if config.energy_tolerance is None:
            converged = bool(dyn.run(fmax=config.fmax, steps=config.steps))
        else:
            monitor = root._EnergyConvergenceMonitor(
                atoms,
                config.energy_tolerance,
                pressure_kbar=config.pressure_kbar if isif in (3, 6, 7, 8) else None,
            )
            # ASE's Optimizer.irun signature is `irun(self, fmax=0.05, steps=...)`
            # and its FIRST statement is `self.fmax = fmax`, so assigning dyn.fmax
            # beforehand is dead: every yielded force_converged flag was evaluated
            # against 0.05 eV/A. EDIFFG > 0 deliberately sets a NEGATIVE force limit
            # so that only the energy criterion can stop the run (see
            # docs/reference/incar-tags.md), so the leak silently terminated
            # relaxations at a force threshold the INCAR never asked for -- measured
            # eight orders of magnitude above the requested EDIFFG, writing an
            # under-relaxed CONTCAR and exiting 0.
            # The assignment is kept for an optimizer stand-in whose irun takes only
            # `steps` and reads self.fmax itself.
            dyn.fmax = config.fmax
            if root._callable_supports_parameter(dyn.irun, "fmax"):
                iterator = dyn.irun(fmax=config.fmax, steps=config.steps)
            else:
                iterator = dyn.irun(steps=config.steps)
            converged = False
            for force_converged in iterator:
                energy_converged = monitor.update()
                if energy_converged or force_converged:
                    converged = True
                    break

    target_atoms = getattr(relax_object, "atoms", atoms)
    target_atoms.wrap()
    if not recorded_steps:
        energy = float(target_atoms.get_potential_energy())
        fallback_step = RunStep(index=1, potential_energy=energy, total_energy=energy)
        recorded_steps.append(fallback_step)
        if observer is not None:
            observer.on_step(target_atoms, fallback_step, context)

    common = _build_result(target_atoms, calculator, recorded_steps[-1].potential_energy)
    result = RelaxResult(
        atoms=common.atoms,
        calculator=common.calculator,
        potential_energy=common.potential_energy,
        forces=common.forces,
        stress=common.stress,
        steps=recorded_steps,
        converged=converged,
    )
    if observer is not None:
        observer.on_finish(target_atoms, result, context)
    return result


class _MDDivergenceGuardCalculator:
    """Refuse force calls on a diverged MD configuration.

    The run-time twin of the input-time _MAX_PERIODIC_CELL_VOLUME cap: the
    backend's neighbour search bins over the UNWRAPPED coordinate span, so a
    trajectory thrown out of the cell by an oversized POTIM or thermostat
    parameter turns the next force call into an OOM-grade allocation (a
    measured 152 GB request) or an uninterruptible native spin that ignores
    SIGINT and wedges a resident server. No input-time cap can catch this --
    the divergence step depends on the system (POTIM=1e2 completes at NSW=3
    and diverges at NSW=30) -- so the bound has to sit in front of the force
    call itself. Positions must be checked BEFORE delegating: the blowing-up
    call happens inside dyn.run(1), after the integrator moved the atoms and
    before execute_md regains control.
    """

    def __init__(self, calculator):
        self._vpmdk_inner_calculator = calculator

    def _vpmdk_check_positions(self, atoms) -> None:
        if atoms is None:
            return
        from .io.inputs import (
            _MAX_PERIODIC_CELL_VOLUME,
            _MAX_UNWRAPPED_AXIS_SPAN,
        )

        positions = np.asarray(atoms.get_positions(), dtype=float)
        if positions.size == 0:
            return
        if not np.isfinite(positions).all():
            raise RuntimeError(
                "MD trajectory diverged: atomic positions became non-finite. "
                "This usually means POTIM (or a thermostat parameter such as "
                "LANGEVIN_GAMMA) is too large for this system; reduce it and "
                "rerun."
            )
        # Each axis is floored at 1 A: for collinear or constrained motion the
        # other spans are ~zero, and a raw product stayed zero no matter how
        # far the atoms flew apart, letting a one-axis divergence reach the
        # neighbour search anyway (its bin count keeps at least one bin per
        # axis, so its cost tracks this floored product, not the raw one).
        span = positions.max(axis=0) - positions.min(axis=0)
        floored_span = np.maximum(span, 1.0)
        span_volume = float(floored_span[0] * floored_span[1] * floored_span[2])
        # The bound is per-cell, not the global constant alone: the input-time
        # cap admits cells whose BOUNDING BOX exceeds 1e9 A^3 (e.g. one very
        # long axis with a sub-Angstrom cross-section), and wrapped positions
        # legitimately span that box today, so the run-time guard must not
        # reject what the cell itself allows.
        cell_widths = np.abs(np.asarray(atoms.get_cell())).sum(axis=0)
        cell_volume_bound = float(np.prod(np.maximum(cell_widths, 1.0)))
        limit = max(_MAX_PERIODIC_CELL_VOLUME, cell_volume_bound)
        # A SINGLE-axis divergence escapes the product (the other floored
        # factors stay 1) while the neighbour search's per-axis image
        # replication keeps growing linearly -- a 3.9e7 A single-axis span
        # is a measured MemoryError. Bound each axis on its own too; a cell
        # whose own width exceeds the cap keeps its width as the limit
        # (mirrors the NEB image-read guard).
        axis_limits = np.maximum(
            np.maximum(cell_widths, 1.0), _MAX_UNWRAPPED_AXIS_SPAN
        )
        if span_volume > limit or bool(np.any(span > axis_limits)):
            # Name BOTH bounds, like the NEB twin: when the per-axis rule is
            # what fires, a volume-only message reported a span-volume far
            # BELOW the printed maximum -- a self-contradictory diagnostic
            # with no actionable number.
            raise RuntimeError(
                "MD trajectory diverged: the unwrapped atomic positions span "
                f"a {span[0]:g} x {span[1]:g} x {span[2]:g} A bounding box "
                f"(supported maximum {limit:g} A^3 with per-axis spans "
                f"floored at 1 A, and {_MAX_UNWRAPPED_AXIS_SPAN:g} A per "
                "axis), so the next force evaluation would exhaust memory in "
                "the backend's neighbour search. This usually means POTIM "
                "(or a thermostat parameter such as LANGEVIN_GAMMA) is too "
                "large for this system; reduce it and rerun."
            )

    def get_forces(self, atoms=None):
        self._vpmdk_check_positions(atoms)
        return self._vpmdk_inner_calculator.get_forces(atoms)

    def get_potential_energy(self, atoms=None, force_consistent=False):
        self._vpmdk_check_positions(atoms)
        try:
            return self._vpmdk_inner_calculator.get_potential_energy(
                atoms, force_consistent=force_consistent
            )
        except TypeError:
            return self._vpmdk_inner_calculator.get_potential_energy(atoms)

    def get_stress(self, atoms=None):
        self._vpmdk_check_positions(atoms)
        return self._vpmdk_inner_calculator.get_stress(atoms)

    def calculate(self, atoms=None, *args, **kwargs):
        self._vpmdk_check_positions(atoms)
        return self._vpmdk_inner_calculator.calculate(atoms, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._vpmdk_inner_calculator, name)


def execute_md(
    atoms,
    calculator,
    *,
    config: MDConfig,
    observer=None,
    context: RunContext | None = None,
) -> MDResult:
    """Run molecular dynamics without implicit VASP-style file output."""

    root = _root()
    observer = coerce_observer(observer)
    mdalgo = config.effective_mdalgo
    incar = config.compat
    smass = incar.incar_smass if incar is not None else None
    context = context or RunContext(
        mode="md",
        ibrion=0,
        isif=config.effective_isif,
        potim=config.timestep_fs,
        mdalgo=mdalgo,
        smass=smass,
    )
    atoms.calc = root._resolve_calculator(calculator)
    compat_output = context.vasp_compat is not None and context.vasp_compat.enabled
    # For advancing compatibility runs, wait for driver setup before overwriting outputs.
    if observer is not None and (config.steps == 0 or not compat_output):
        observer.on_start(atoms, context)

    if config.steps == 0:
        potential_energy = float(atoms.get_potential_energy())
        fallback_step = RunStep(
            index=1,
            potential_energy=potential_energy,
            total_energy=potential_energy,
            kinetic_energy=0.0,
            temperature=0.0,
            advanced=False,
        )
        if observer is not None:
            observer.on_step(atoms, fallback_step, context)
        _wrap_atoms_preserving_calculator_cache(atoms)
        common = _build_result(atoms, calculator, potential_energy)
        result = MDResult(
            atoms=common.atoms,
            calculator=common.calculator,
            potential_energy=common.potential_energy,
            forces=common.forces,
            stress=common.stress,
            steps=[fallback_step],
        )
        if observer is not None:
            observer.on_finish(atoms, result, context)
        return result

    target_end = config.temperature if config.temperature_end is None else config.temperature_end
    method = _incar_md_method(mdalgo, smass) if smass is not None else None
    use_incar_temperature = method is not None and method != "ase"
    timestep = config.timestep_fs * root.units.fs
    mass = None
    if method in {"nose-hoover", "rescale"} and min(config.temperature, target_end) < 0:
        raise root.WorkdirInputError("TEBEG and TEEND must not be negative for this SMASS mode.")
    if method == "nose-hoover":
        peak_temperature = max(config.temperature, target_end)
        mass = _nose_hoover_mass(atoms, smass, config.timestep_fs, peak_temperature)
        if mass <= 0:
            print("Warning: SMASS gives zero Nose mass. Using NVE.")
            method = "nve"
        else:
            thermal_energy = _incar_md_degrees_of_freedom(atoms) * root.units.kB * peak_temperature
            period = "undefined at 0 K"
            if thermal_energy > 0:
                period_fs = 2.0 * np.pi * np.sqrt(mass / (2.0 * thermal_energy)) / root.units.fs
                period = f"{period_fs:g} fs"
                if smass > 0 and period_fs < 10 * config.timestep_fs:
                    print("Warning: SMASS gives a Nose-Hoover period shorter than 10 MD steps. "
                          "Integration may be unstable.")
            print(f"MD: Nose-Hoover NVT (SMASS={smass:g}, Q={mass:g} amu A^2, period {period}).")
    if method == "nve":
        advice = " Set SMASS=0 or a positive value to enable the thermostat." if mdalgo == 2 else ""
        print(f"MD: velocity-Verlet NVE (MDALGO={mdalgo}, SMASS={smass:g}).{advice}")
        if target_end != config.temperature:
            print("Warning: TEEND is ignored for NVE dynamics.")
    if method == "rescale":
        interval = int(config.thermostat_kwargs.get("NBLOCK", 1))
        print(f"MD: velocity scaling from step 1 every {interval} step(s). NBLOCK sets only that interval.")
    if method == "constant-velocity":
        print("MD: constant-velocity motion (SMASS=-2).")
    if method == "ase":
        thermostat = {1: "Andersen", 3: "Langevin", 4: "Nose-Hoover chain", 5: "CSVR"}[mdalgo]
        print(f"MD: {thermostat} (MDALGO={mdalgo}).")
        if incar.incar_smass_explicit:
            print(f"Warning: MDALGO={mdalgo} ignores SMASS.")
    if method in {"nve", "rescale", "constant-velocity", "nose-hoover"}:
        mdalgo = 0  # These modes do not use ASE's thermostat selection or guards.
    # Measured per thermostat in ase 3.29. A NEGATIVE absolute temperature makes ASE
    # take the square root of a negative number with no exception at all, so the
    # trajectory silently becomes nan and the nan surfaces far away as a raw
    # ValueError from the energy formatter -- reported as calculation_error, i.e.
    # exit 2, which the server-mode exit-code contract documents as RETRYABLE for a permanently
    # invalid INCAR. Caught up front it is exit 1 instead.
    #   ASE's Nose-Hoover chain: T <= 0 gives zero thermostat mass.
    #   MDALGO 5   (CSVR/Bussi):        T <= 0 breaks ("Initial kinetic energy is
    #                                  zero" from ase.md.bussi).
    #   MDALGO 1/3 (Andersen/Langevin): T = 0 is FINE -- it is the legal 0 K limit
    #                                  and completes today -- only T < 0 breaks.
    #   MDALGO 0   (plain NVE):         unaffected; it already completes at 0 K with
    #                                  exit 0, and legacy one-shot behavior must not
    #                                  change (one-shot compatibility contract).
    if mdalgo in (1, 3) and (config.temperature < 0 or target_end < 0):
        raise _root().WorkdirInputError(
            "TEBEG and TEEND must not be negative; an absolute temperature below "
            "zero makes the thermostat produce nan velocities. Use TEBEG=0 for "
            "zero-temperature dynamics."
        )
    if mdalgo == 5 and (config.temperature <= 0 or target_end <= 0):
        raise _root().WorkdirInputError(
            "CSVR (Bussi) dynamics require positive TEBEG and TEEND temperatures; "
            "the thermostat cannot rescale a zero initial kinetic energy. Use "
            "MDALGO=0 for zero-temperature NVE-style dynamics."
        )
    if mdalgo in (2, 4) and (config.temperature <= 0 or target_end <= 0):
        # TEBEG/TEEND <= 0 is bad INCAR input caught up front, before any dynamics
        # run: exit 1 (input_error), not a retryable calculation failure (exit 2).
        raise _root().WorkdirInputError(
            "Nose-Hoover chain dynamics require positive TEBEG and TEEND "
            "temperatures. Use MDALGO=0 for zero-temperature NVE-style dynamics "
            "or choose a positive temperature ramp."
        )

    initialize_velocities = config.initialize_velocities
    has_velocities = bool(np.any(atoms.get_momenta()))
    if initialize_velocities is False or (initialize_velocities is None and has_velocities):
        if smass is not None:
            print("Using initial velocities from POSCAR.")
        elif has_velocities:
            if _degrees_of_freedom_or_none(atoms):
                print(f"Using supplied initial velocities (temperature {atoms.get_temperature():.2f} K).")
            else:
                print("Using supplied initial velocities.")
    elif config.temperature <= 0:
        velocities = atoms.get_velocities()
        if velocities is None:
            atoms.set_velocities([[0.0, 0.0, 0.0] for _ in range(len(atoms))])
        else:
            atoms.set_velocities(velocities * 0.0)
    else:
        root._thermalize_momenta(atoms, config.temperature)

    if mdalgo == 5 and np.isclose(atoms.get_kinetic_energy(), 0.0, rtol=0, atol=1e-12):
        raise root.WorkdirInputError(
            "CSVR (Bussi) dynamics require nonzero initial kinetic energy. "
            "Supply nonzero velocities or allow velocity initialization."
        )

    # Wrapped only for the dynamics run and restored before the result is
    # built: _build_result publishes atoms.calc as result.calculator, and a
    # resident server reuses the calculator across jobs.
    resolved_md_calculator = atoms.calc
    atoms.calc = _MDDivergenceGuardCalculator(resolved_md_calculator)
    try:
        if method == "nose-hoover":
            dyn = _NoseHoover(atoms, timestep, mass=mass, temperature=config.temperature)
            update_temperature = dyn.set_temperature
        elif method == "constant-velocity":
            dyn = _ConstantVelocity(atoms, timestep, logfile=None)
        else:
            dyn, update_temperature = root._select_md_dynamics(
                atoms, mdalgo, config.timestep_fs, config.temperature,
                config.smass if method is None else None, config.thermostat_kwargs,
            )
        if observer is not None and compat_output:
            observer.on_start(atoms, context)
        recorded_steps: list[RunStep] = []
        nose_hoover_class = root.NoseHooverChainNVT
        uses_nose_hoover = isinstance(nose_hoover_class, type) and isinstance(
            dyn, nose_hoover_class
        )

        for step_index in range(1, config.steps + 1):
            if method is not None:
                target = config.temperature + (target_end - config.temperature) * step_index / config.steps
                if method == "rescale" and (step_index - 1) % interval == 0:
                    root._rescale_velocities(atoms, target, ndof=_incar_md_degrees_of_freedom(atoms))
                elif method in {"nose-hoover", "ase"} and target_end != config.temperature:
                    update_temperature(target)
            dyn.run(1)
            _wrap_atoms_preserving_calculator_cache(
                atoms, integration_positions=getattr(dyn, "_q", None) if uses_nose_hoover else None
            )
            potential_energy = float(atoms.get_potential_energy())
            kinetic_energy = root._extract_numeric_attribute(atoms, ("get_kinetic_energy",))
            thermostat_potential, thermostat_kinetic = root._thermostat_energy_terms(dyn)
            if use_incar_temperature:
                temperature = 2.0 * kinetic_energy / (_incar_md_degrees_of_freedom(atoms) * root.units.kB)
            elif _degrees_of_freedom_or_none(atoms) == 0:
                temperature = 0.0
            else:
                temperature = root._extract_numeric_attribute(atoms, ("get_temperature",))
            step = RunStep(
                index=step_index,
                potential_energy=potential_energy,
                total_energy=potential_energy + kinetic_energy + thermostat_potential + thermostat_kinetic,
                kinetic_energy=kinetic_energy,
                thermostat_potential=thermostat_potential,
                thermostat_kinetic=thermostat_kinetic,
                temperature=temperature,
            )
            recorded_steps.append(step)
            if observer is not None:
                observer.on_step(atoms, step, context)
            if method is None and config.steps > 1 and step_index < config.steps and target_end != config.temperature:
                next_temp = config.temperature + (
                    (target_end - config.temperature) * step_index / (config.steps - 1)
                )
                update_temperature(next_temp)
    finally:
        atoms.calc = resolved_md_calculator

    if not recorded_steps:
        potential_energy = float(atoms.get_potential_energy())
        kinetic_energy = root._extract_numeric_attribute(atoms, ("get_kinetic_energy",))
        fallback_step = RunStep(
            index=1,
            potential_energy=potential_energy,
            total_energy=potential_energy + kinetic_energy,
            kinetic_energy=kinetic_energy,
            temperature=float(config.temperature),
        )
        recorded_steps.append(fallback_step)
        if observer is not None:
            observer.on_step(atoms, fallback_step, context)

    _wrap_atoms_preserving_calculator_cache(atoms)
    common = _build_result(atoms, calculator, recorded_steps[-1].potential_energy)
    result = MDResult(
        atoms=common.atoms,
        calculator=common.calculator,
        potential_energy=common.potential_energy,
        forces=common.forces,
        stress=common.stress,
        steps=recorded_steps,
    )
    if observer is not None:
        observer.on_finish(atoms, result, context)
    return result
