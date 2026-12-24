from __future__ import annotations

import importlib
import re
from pathlib import Path

import numpy as np
import pytest
from ase.calculators.calculator import Calculator, all_changes

import vpmdk
import vpmdk.compat.vasp as vasp_compat
from tests.conftest import DummyCalculator

api_module = importlib.import_module("vpmdk_core.api")


def test_public_single_point_returns_result_without_vasp_side_effects(
    tmp_path: Path,
    load_atoms,
):
    atoms = load_atoms()

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.chdir(tmp_path)
    try:
        result = vpmdk.single_point(atoms, calculator=DummyCalculator())
    finally:
        monkeypatch.undo()

    assert isinstance(result, vpmdk.SinglePointResult)
    assert result.potential_energy == 0.5
    assert result.forces is not None
    assert not (tmp_path / "OUTCAR").exists()
    assert not (tmp_path / "OSZICAR").exists()
    assert not (tmp_path / "vasprun.xml").exists()
    assert not (tmp_path / "CONTCAR").exists()


def test_public_single_point_returns_resolved_ase_calculator(load_atoms):
    atoms = load_atoms()
    inner = DummyCalculator()

    class Wrapper:
        def __init__(self, calculator):
            self.calculator = calculator

    result = vpmdk.single_point(atoms, calculator=Wrapper(inner))

    assert result.calculator is inner


def test_public_get_calculator_prefers_backend_config(monkeypatch: pytest.MonkeyPatch):
    captured: dict[str, object] = {}

    def fake_builder(tags, *, structure=None):
        captured["tags"] = tags
        return "calc"

    monkeypatch.setattr(vpmdk, "_build_flashtp_calculator", fake_builder)

    backend = vpmdk.BackendConfig(
        mlp="FlashTP",
        model="7net-0",
        device="cuda:0",
        options={"sevennet_enable_flash": True},
    )
    calculator = vpmdk.get_calculator(backend)

    assert calculator == "calc"
    assert captured["tags"] == {
        "MLP": "FLASHTP",
        "MODEL": "7net-0",
        "DEVICE": "cuda:0",
        "SEVENNET_ENABLE_FLASH": "1",
    }


@pytest.mark.parametrize(
    ("call_name", "execute_name"),
    [
        ("single_point", "execute_single_point"),
        ("relax", "execute_relaxation"),
        ("md", "execute_md"),
    ],
)
def test_public_wrappers_do_not_override_backend_mlp_with_default(
    monkeypatch: pytest.MonkeyPatch,
    load_atoms,
    call_name: str,
    execute_name: str,
):
    atoms = load_atoms()
    captured: dict[str, object] = {}
    sentinel = object()

    def fake_build_calculator(backend, *, structure=None):
        captured["backend"] = backend
        return DummyCalculator()

    monkeypatch.setattr(api_module, "build_calculator", fake_build_calculator)
    monkeypatch.setattr(api_module, execute_name, lambda *args, **kwargs: sentinel)

    backend = vpmdk.BackendConfig(mlp="MACE")
    result = getattr(vpmdk, call_name)(atoms, backend=backend)

    assert result is sentinel
    assert captured["backend"] is backend


@pytest.mark.parametrize(
    ("call_name", "execute_name"),
    [
        ("single_point", "execute_single_point"),
        ("relax", "execute_relaxation"),
        ("md", "execute_md"),
    ],
)
def test_public_wrappers_derive_structure_from_atoms_for_structure_backends(
    monkeypatch: pytest.MonkeyPatch,
    load_atoms,
    call_name: str,
    execute_name: str,
):
    atoms = load_atoms()
    captured: dict[str, object] = {}
    sentinel = object()
    derived_structure = object()

    class FakeAdaptor:
        @staticmethod
        def get_structure(atoms_arg):
            captured["atoms"] = atoms_arg
            return derived_structure

    def fake_build_calculator(backend, *, structure=None):
        captured["structure"] = structure
        captured["backend"] = backend
        return DummyCalculator()

    monkeypatch.setattr(vpmdk, "AseAtomsAdaptor", FakeAdaptor)
    monkeypatch.setattr(api_module, "build_calculator", fake_build_calculator)
    monkeypatch.setattr(api_module, execute_name, lambda *args, **kwargs: sentinel)

    result = getattr(vpmdk, call_name)(atoms, backend=vpmdk.BackendConfig(mlp="ALPHANET"))

    assert result is sentinel
    assert captured["atoms"] is atoms
    assert captured["structure"] is derived_structure
    assert captured["backend"].mlp == "ALPHANET"


def test_public_build_calculator_requires_backend_config(monkeypatch: pytest.MonkeyPatch):
    captured: dict[str, object] = {}

    def fake_builder(tags, *, structure=None):
        captured["tags"] = tags
        captured["structure"] = structure
        return "calc"

    monkeypatch.setattr(vpmdk, "_build_calculator_from_tags", fake_builder)

    calculator = vpmdk.build_calculator(
        vpmdk.BackendConfig(mlp="MACE", model="small")
    )

    assert calculator == "calc"
    assert captured["tags"] == {"MLP": "MACE", "MODEL": "small"}


@pytest.mark.parametrize(
    ("callable_obj", "args", "kwargs"),
    [
        (lambda: vpmdk.get_calculator({"MLP": "MACE"}), (), {}),
        (lambda atoms: vpmdk.single_point(atoms, {"MLP": "MACE"}), ("atoms",), {}),
        (lambda atoms: vpmdk.relax(atoms, {"MLP": "MACE"}), ("atoms",), {}),
        (lambda atoms: vpmdk.md(atoms, {"MLP": "MACE"}), ("atoms",), {}),
    ],
)
def test_public_api_rejects_mapping_backends(
    load_atoms,
    callable_obj,
    args,
    kwargs,
):
    atoms = load_atoms()
    resolved_args = tuple(atoms if arg == "atoms" else arg for arg in args)

    with pytest.raises(TypeError, match="BackendConfig"):
        callable_obj(*resolved_args, **kwargs)


def test_get_backend_capabilities_reflects_matris_task():
    caps_e = vpmdk.get_backend_capabilities("MATRIS", matris_task="e")
    caps_efs = vpmdk.get_backend_capabilities("MATRIS", matris_task="efs")

    assert caps_e.energy is True
    assert caps_e.forces is False
    assert caps_e.stress is False
    assert caps_efs.forces is True
    assert caps_efs.stress is True


def test_list_backends_exposes_known_entries():
    names = {spec.name for spec in vpmdk.list_backends()}

    assert "CHGNET" in names
    assert "MACE" in names
    assert "PROPHET" in names
    assert "FAIRCHEM" in names
    assert "EQUIFORMER_V3" in names


def test_list_backends_reports_prophet_runtime_availability(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(vpmdk, "ProphetCalculator", None)
    specs = {spec.name: spec for spec in vpmdk.list_backends()}
    assert specs["PROPHET"].available is False

    monkeypatch.setattr(vpmdk, "ProphetCalculator", object())
    specs = {spec.name: spec for spec in vpmdk.list_backends()}
    assert specs["PROPHET"].available is True


def test_list_backends_marks_flashtp_unavailable_without_flash_support(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(vpmdk, "SevenNetCalculator", object())
    monkeypatch.setattr(vpmdk, "_is_sevennet_flash_available", lambda: False)

    specs = {spec.name: spec for spec in vpmdk.list_backends()}

    assert specs["SEVENNET"].available is True
    assert specs["FLASHTP"].available is False


def test_list_backends_checks_equflash_runtime_independently_of_sevennet(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(vpmdk, "SevenNetCalculator", None)
    monkeypatch.setattr(vpmdk, "_is_sevennet_flash_available", lambda: False)
    monkeypatch.setattr(vpmdk, "_get_equflash_calculator_cls", lambda: object)

    specs = {spec.name: spec for spec in vpmdk.list_backends()}

    assert specs["SEVENNET"].available is False
    assert specs["FLASHTP"].available is False
    assert specs["EQUFLASH"].available is True


@pytest.mark.parametrize("name", ["MATGL", "M3GNET"])
def test_list_backends_does_not_report_matgl_default_for_legacy_m3gnet(
    monkeypatch: pytest.MonkeyPatch, name: str
):
    monkeypatch.setattr(vpmdk, "_USING_LEGACY_M3GNET", True)

    specs = {spec.name: spec for spec in vpmdk.list_backends()}

    assert specs[name].default_model is None


@pytest.mark.parametrize("name", ["MATGL", "M3GNET"])
def test_list_backends_reports_matgl_default_for_matgl(
    monkeypatch: pytest.MonkeyPatch, name: str
):
    monkeypatch.setattr(vpmdk, "_USING_LEGACY_M3GNET", False)

    specs = {spec.name: spec for spec in vpmdk.list_backends()}

    assert specs[name].default_model == vpmdk.DEFAULT_MATGL_MODEL


def test_list_backends_reports_installed_grace_fallback(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        vpmdk, "GRACE_MODEL_NAMES", ["GRACE-INSTALLED", "GRACE-OTHER"]
    )

    specs = {spec.name: spec for spec in vpmdk.list_backends()}

    assert specs["GRACE"].default_model == "GRACE-INSTALLED"


def test_list_backends_retains_grace_default_without_installed_registry(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(vpmdk, "GRACE_MODEL_NAMES", [])

    specs = {spec.name: spec for spec in vpmdk.list_backends()}

    assert specs["GRACE"].default_model == vpmdk.DEFAULT_GRACE_MODEL


def test_relax_config_relax_cell_updates_default_isif_values():
    config = vpmdk.RelaxConfig(relax_cell=True)

    assert config.effective_isif == 3
    assert config.effective_stress_isif == 3


def test_relax_config_preserves_explicit_isif_when_relax_cell_enabled():
    config = vpmdk.RelaxConfig(
        relax_cell=True,
        compat=vasp_compat.VaspRelaxConfig(isif=4, stress_isif=6),
    )

    assert config.effective_isif == 4
    assert config.effective_stress_isif == 6


@pytest.mark.parametrize(
    ("config_cls", "kwargs", "message"),
    [
        (vpmdk.RelaxConfig, {"steps": -1}, "RelaxConfig.steps"),
        (vpmdk.RelaxConfig, {"steps": 0.5}, "RelaxConfig.steps"),
        (vpmdk.MDConfig, {"steps": -1}, "MDConfig.steps"),
        (vpmdk.MDConfig, {"steps": 1.9}, "MDConfig.steps"),
    ],
)
def test_config_objects_reject_invalid_step_counts(config_cls, kwargs, message):
    with pytest.raises(ValueError, match=message):
        config_cls(**kwargs)


def test_public_relax_reports_non_convergence_and_avoids_outcar_side_effects(
    tmp_path: Path,
    load_atoms,
):
    atoms = load_atoms()

    class ForceDummyCalculator(DummyCalculator):
        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results["forces"] = self.results["forces"] + 0.1

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.chdir(tmp_path)
    try:
        result = vpmdk.relax(
            atoms,
            calculator=ForceDummyCalculator(),
            steps=0,
            fmax=0.02,
        )
    finally:
        monkeypatch.undo()

    assert isinstance(result, vpmdk.RelaxResult)
    assert result.converged is False
    assert len(result.steps) == 1
    assert not (tmp_path / "OUTCAR").exists()
    assert not (tmp_path / "OSZICAR").exists()
    assert not (tmp_path / "vasprun.xml").exists()
    assert not (tmp_path / "CONTCAR").exists()


@pytest.mark.parametrize("report_pressure", [None, 0.0], ids=["applied-pressure", "explicit-zero"])
def test_public_relax_reports_compatibility_pressure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, report_pressure: float | None,
) -> None:
    from ase.build import bulk
    from ase.calculators.emt import EMT
    from ase.io import read

    monkeypatch.chdir(tmp_path)
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    tolerance = 0.02
    applied_pressure = 100.0
    compatibility = vasp_compat.VaspCompatConfig(pstress_kbar=report_pressure)
    result = vpmdk.relax(
        atoms,
        calculator=EMT(),
        steps=20,
        fmax=-tolerance,
        relax_cell=True,
        pressure_kbar=applied_pressure,
        energy_tolerance=tolerance,
        observer=[vpmdk.VaspCompatObserver(), vpmdk.PrintProgressObserver()],
        compatibility=compatibility,
    )

    pressure = applied_pressure if report_pressure is None else report_pressure
    frames = read(tmp_path / "OUTCAR", index=":", format="vasp-out")
    enthalpies = [
        step.potential_energy + pressure * vpmdk.KBAR_TO_EV_PER_A3 * frame.get_volume()
        for step, frame in zip(result.steps, frames, strict=True)
    ]
    deltas = np.diff(enthalpies, prepend=enthalpies[0])
    for summary in ((tmp_path / "OSZICAR").read_text(), capsys.readouterr().out):
        energies = [float(value) for value in re.findall(r"F=\s*([-+.\dE]+)", summary)]
        changes = [float(value) for value in re.findall(r"d E =\s*([-+.\dE]+)", summary)]
        assert energies == pytest.approx(enthalpies, abs=1e-7)
        assert changes == pytest.approx(deltas, abs=1e-7)
        if report_pressure is None:
            assert abs(changes[-1]) <= tolerance
    assert result.converged is True
    assert compatibility.pstress_kbar == report_pressure


def test_public_md_maps_thermostat_name(monkeypatch: pytest.MonkeyPatch, load_atoms):
    atoms = load_atoms()
    captured: dict[str, object] = {}

    class DummyDynamics:
        def run(self, n):
            assert n == 1

    def fake_selector(atoms_arg, mdalgo, timestep, initial_temperature, smass, params):
        captured.update(
            {
                "mdalgo": mdalgo,
                "timestep": timestep,
                "temperature": initial_temperature,
                "params": params,
            }
        )
        return DummyDynamics(), lambda temp: None

    monkeypatch.setattr(vpmdk, "_select_md_dynamics", fake_selector)
    monkeypatch.setattr(
        vpmdk,
        "_thermalize_momenta",
        lambda *a, **k: None,
    )

    result = vpmdk.md(
        atoms,
        calculator=DummyCalculator(),
        steps=1,
        temperature=300.0,
        timestep=2.0,
        thermostat="langevin",
        thermostat_kwargs={"LANGEVIN_GAMMA": 1.5},
    )

    assert isinstance(result, vpmdk.MDResult)
    assert captured["mdalgo"] == 3
    assert captured["timestep"] == 2.0
    assert captured["temperature"] == 300.0
    assert captured["params"] == {"LANGEVIN_GAMMA": 1.5}


def test_public_md_steps_zero_behaves_like_single_point(monkeypatch: pytest.MonkeyPatch, load_atoms):
    atoms = load_atoms()
    atoms.set_velocities([[1.0, 2.0, 3.0] for _ in range(len(atoms))])

    monkeypatch.setattr(
        vpmdk,
        "_thermalize_momenta",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not resample velocities")),
    )
    monkeypatch.setattr(
        vpmdk,
        "_select_md_dynamics",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not build dynamics")),
    )

    result = vpmdk.md(
        atoms,
        calculator=DummyCalculator(),
        steps=0,
        temperature=300.0,
    )

    assert isinstance(result, vpmdk.MDResult)
    assert len(result.steps) == 1
    assert result.steps[0].kinetic_energy == 0.0
    assert result.steps[0].total_energy == result.potential_energy
    assert result.steps[0].advanced is False
    assert np.allclose(atoms.get_velocities(), [[1.0, 2.0, 3.0] for _ in range(len(atoms))])


def test_public_md_steps_zero_vasp_compat_does_not_write_xdatcar(
    tmp_path: Path,
    load_atoms,
):
    atoms = load_atoms()
    atoms.set_velocities([[1.0, 2.0, 3.0] for _ in range(len(atoms))])

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        vpmdk,
        "_thermalize_momenta",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not resample velocities")),
    )
    monkeypatch.setattr(
        vpmdk,
        "_select_md_dynamics",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not build dynamics")),
    )
    try:
        result = vpmdk.md(
            atoms,
            calculator=DummyCalculator(),
            steps=0,
            temperature=300.0,
            observer=[vpmdk.VaspCompatObserver()],
            compatibility=vasp_compat.VaspCompatConfig(enabled=True, write_xdatcar=True),
        )
    finally:
        monkeypatch.undo()

    assert isinstance(result, vpmdk.MDResult)
    assert result.steps[0].advanced is False
    assert not (tmp_path / "XDATCAR").exists()
    assert (tmp_path / "OUTCAR").exists()
    assert (tmp_path / "OSZICAR").exists()
    assert (tmp_path / "vasprun.xml").exists()
    assert (tmp_path / "CONTCAR").exists()


def test_print_progress_observer_resets_state_between_runs(capsys: pytest.CaptureFixture[str]):
    observer = vpmdk.PrintProgressObserver()
    context = vpmdk.RunContext(mode="relax", ibrion=2, isif=2)

    observer.on_start(None, context)
    observer.on_step(None, vpmdk.RunStep(index=1, potential_energy=1.0, total_energy=1.0), context)
    observer.on_start(None, context)
    observer.on_step(None, vpmdk.RunStep(index=1, potential_energy=2.0, total_energy=2.0), context)

    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) == 2
    assert "d E =+.00000000E+00" in lines[0]
    assert "d E =+.00000000E+00" in lines[1]


def test_print_progress_observer_skips_non_advanced_md_frames(
    capsys: pytest.CaptureFixture[str],
):
    observer = vpmdk.PrintProgressObserver()
    context = vpmdk.RunContext(mode="md", ibrion=0, isif=0, potim=1.0, mdalgo=0)

    observer.on_start(None, context)
    observer.on_step(
        None,
        vpmdk.RunStep(
            index=1,
            potential_energy=1.0,
            total_energy=1.0,
            temperature=300.0,
            advanced=False,
        ),
        context,
    )

    assert capsys.readouterr().out == ""


def test_public_md_vasp_compat_respects_write_xdatcar(
    tmp_path: Path,
    load_atoms,
):
    atoms = load_atoms()

    class DummyDynamics:
        def run(self, n):
            assert n == 1

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        vpmdk,
        "_select_md_dynamics",
        lambda *args, **kwargs: (DummyDynamics(), lambda temp: None),
    )
    monkeypatch.setattr(
        vpmdk,
        "_thermalize_momenta",
        lambda *a, **k: None,
    )
    try:
        result = vpmdk.md(
            atoms,
            calculator=DummyCalculator(),
            steps=1,
            temperature=300.0,
            observer=[vpmdk.VaspCompatObserver()],
            compatibility=vasp_compat.VaspCompatConfig(enabled=True, write_xdatcar=False),
        )
    finally:
        monkeypatch.undo()

    assert isinstance(result, vpmdk.MDResult)
    assert not (tmp_path / "XDATCAR").exists()
    assert (tmp_path / "OUTCAR").exists()
    assert (tmp_path / "OSZICAR").exists()
    assert (tmp_path / "vasprun.xml").exists()
    assert (tmp_path / "CONTCAR").exists()


class _HarmonicCalculator(Calculator):
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self):
        super().__init__()
        self.calls = 0

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.calls += 1
        positions = self.atoms.get_positions()
        self.results = {
            "energy": float(0.5 * np.sum(positions**2)),
            "forces": -positions,
            "stress": np.zeros(6),
        }


@pytest.mark.parametrize("mode", ["single_point", "relax", "md"])
def test_execution_result_atoms_are_a_cached_snapshot(load_atoms, mode):
    atoms = load_atoms()
    calculator = _HarmonicCalculator()
    kwargs = {
        "single_point": {}, "relax": {"steps": 1},
        "md": {"steps": 1, "temperature": 0},
    }[mode]

    result = getattr(vpmdk, mode)(atoms, calculator=calculator, **kwargs)
    snapshot = result.atoms
    assert snapshot is not atoms
    assert snapshot.calc is calculator
    assert snapshot.positions == pytest.approx(atoms.positions)
    calls = calculator.calls
    assert snapshot.get_potential_energy() == pytest.approx(result.potential_energy)
    assert snapshot.get_forces() == pytest.approx(result.forces)
    assert calculator.calls == calls

    atoms.positions += 0.1
    assert atoms.get_potential_energy() != pytest.approx(result.potential_energy)
    assert snapshot.get_potential_energy() == pytest.approx(result.potential_energy)
    assert snapshot.get_forces() == pytest.approx(result.forces)
    assert calculator.calls == calls + 2


def test_md_default_continues_initial_velocities_between_calls(load_atoms, capsys):
    atoms = load_atoms()
    atoms.set_velocities(np.full((len(atoms), 3), 0.01))
    split_atoms = atoms.copy()
    continuous = vpmdk.md(atoms, calculator=_HarmonicCalculator(), steps=20, temperature=0)
    calculator = _HarmonicCalculator()
    for _ in range(5):
        split = vpmdk.md(split_atoms, calculator=calculator, steps=4, temperature=0)
    assert split.atoms.positions == pytest.approx(continuous.atoms.positions)
    assert split.atoms.get_velocities() == pytest.approx(continuous.atoms.get_velocities())
    assert split.steps[-1].total_energy == pytest.approx(continuous.steps[-1].total_energy)
    assert capsys.readouterr().out.count("Using supplied initial velocities") == 6


@pytest.mark.parametrize(("initialize", "initial", "temperature", "moves"), [
    (None, 0.0, 300, True), (None, 0.01, 0, True), (True, 0.01, 0, False),
    (False, 0.0, 300, False),
])
def test_md_velocity_initialization_override(load_atoms, monkeypatch, initialize, initial, temperature, moves):
    def set_test_velocities(atoms, _):
        atoms.set_velocities(np.full((len(atoms), 3), 0.02))

    monkeypatch.setattr(vpmdk, "_thermalize_momenta", set_test_velocities)
    atoms = load_atoms()
    atoms.set_velocities(np.full((len(atoms), 3), initial))
    before = atoms.get_positions()
    vpmdk.md(
        atoms, calculator=DummyCalculator(), steps=1, temperature=temperature,
        initialize_velocities=initialize,
    )
    assert (not np.allclose(atoms.positions, before)) is moves


def test_csvr_at_rest_without_velocity_initialization_is_an_input_error(load_atoms):
    atoms = load_atoms()
    atoms.set_velocities(np.zeros((len(atoms), 3)))
    with pytest.raises(vpmdk.WorkdirInputError, match="CSVR.*nonzero initial kinetic energy"):
        vpmdk.md(
            atoms, calculator=DummyCalculator(), steps=1, temperature=300,
            thermostat="csvr", initialize_velocities=False,
        )


@pytest.mark.parametrize("thermostat", ["nve", "langevin"])
@pytest.mark.parametrize("supplied", [False, True])
@pytest.mark.parametrize("can_move", [False, True])
def test_md_continues_with_fix_symmetry(thermostat, supplied, can_move, monkeypatch, capsys):
    from ase.build import bulk
    from ase.calculators.emt import EMT
    from ase.constraints import FixSymmetry

    pytest.importorskip("spglib")
    atoms = bulk("Cu", cubic=can_move)
    if can_move:
        atoms = atoms.repeat(2)
        atoms.positions[0, 0] += 0.1
    velocities = np.random.default_rng(37).normal(0.02, 0.015, (len(atoms), 3))
    if supplied:
        atoms.set_velocities(velocities)
    atoms.set_constraint(FixSymmetry(atoms))
    start = atoms.get_positions()
    samples = []

    def sample(atoms_arg, *, temperature_K):
        atoms_arg.set_velocities(velocities)
        samples.append(atoms_arg.get_momenta().sum(axis=0))

    monkeypatch.setattr(vpmdk.velocitydistribution, "thermalize_momenta", sample, raising=False)
    calculator = EMT()
    for _ in range(2):
        result = vpmdk.md(atoms, calculator=calculator, steps=2, timestep=0.5, thermostat=thermostat)
        assert [step.temperature for step in result.steps] == [0.0, 0.0]

    output = capsys.readouterr().out
    assert "supplied initial velocities (temperature" not in output
    if supplied or can_move:
        assert "Using supplied initial velocities." in output
    if can_move:
        assert not np.allclose(atoms.positions, start)
        if not supplied:
            momentum, = samples
            assert np.linalg.norm(momentum) > 1e-6
    else:
        np.testing.assert_allclose(atoms.positions, start, atol=1e-12)


def test_md_accepts_mirror_force_with_supplied_velocities(capsys):
    from ase import Atoms
    from ase.constraints import MirrorForce

    atoms = Atoms("Cu2", positions=[[0, 0, 0], [2, 0, 0]])
    atoms.set_velocities([[0.0, 0.01, 0.0], [0.0, 0.01, 0.0]])
    atoms.set_constraint(MirrorForce(0, 1))
    result = vpmdk.md(atoms, calculator=DummyCalculator(), steps=1)
    assert result.steps[0].temperature == 0.0
    assert capsys.readouterr().out.strip() == "Using supplied initial velocities."


def test_md_omits_the_supplied_velocity_temperature_when_all_atoms_are_fixed(load_atoms, capsys):
    from ase.constraints import FixAtoms

    atoms = load_atoms()
    atoms.set_velocities(np.full((len(atoms), 3), 0.01))
    atoms.set_constraint(FixAtoms(indices=range(len(atoms))))
    result = vpmdk.md(atoms, calculator=DummyCalculator(), steps=1)
    assert result.steps[0].temperature == 0.0
    assert capsys.readouterr().out.strip() == "Using supplied initial velocities."


def test_md_does_not_mask_other_degree_of_freedom_errors(load_atoms):
    from ase.constraints import FixAtoms

    class BrokenConstraint(FixAtoms):
        def get_removed_dof(self, atoms):
            raise ValueError("invalid constraint")

    atoms = load_atoms()
    atoms.set_constraint(BrokenConstraint(indices=[0]))
    with pytest.raises(ValueError, match="invalid constraint"):
        vpmdk.md(atoms, calculator=DummyCalculator(), steps=1, temperature=0)
