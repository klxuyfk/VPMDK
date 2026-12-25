"""Numerical and input regressions for fixed-cell INCAR dynamics."""

from __future__ import annotations

import io
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from ase import Atoms, units
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms, FixCartesian

import vpmdk
from vpmdk_core import execution
from vpmdk_core.compat.vasp import VaspMDConfig
from vpmdk_core.runtime import md as md_runtime


class Springs(Calculator):
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, equilibrium, stiffness=1.0):
        super().__init__()
        self.equilibrium = equilibrium.copy()
        self.stiffness = stiffness

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        displacement = atoms.positions - self.equilibrium
        forces = -self.stiffness * displacement
        self.results = {
            "energy": -0.5 * float(np.sum(forces * displacement)),
            "forces": forces,
            "stress": np.zeros(6),
        }


def incar_md(atoms, calculator, *, mdalgo=0, smass=-3, steps=6, temperature=100.0,
             temperature_end=None, params=None, observer=None):
    return vpmdk.md(
        atoms, calculator=calculator, observer=observer,
        config=vpmdk.MDConfig(
            steps=steps, temperature=temperature, temperature_end=temperature_end,
            thermostat_kwargs=params or {},
            compat=VaspMDConfig(mdalgo=mdalgo, incar_smass=smass), initialize_velocities=False,
        ),
    )


def two_atoms():
    atoms = Atoms("H2", positions=[[1., 1., 1.], [2., 2., 2.]], cell=[5.] * 3)
    atoms.set_velocities([[0.2, 0.0, 0.0], [-0.2, 0.0, 0.0]])
    return atoms


def test_smass_minus_one_scales_at_nblock_steps():
    atoms = two_atoms()
    result = incar_md(atoms, Springs(atoms.positions, stiffness=0.0), smass=-1,
                      temperature_end=400., params={"NBLOCK": 2})
    assert [step.temperature for step in result.steps] == pytest.approx([150, 150, 250, 250, 350, 350])


@pytest.mark.parametrize("mdalgo,smass", [(0, -3), (2, -1), (2, -2)])
def test_nve_does_not_use_teend(mdalgo, smass, capsys):
    atoms = two_atoms()
    equilibrium = atoms.positions.copy()
    reference = incar_md(atoms.copy(), Springs(equilibrium), mdalgo=mdalgo, smass=smass)
    actual = incar_md(atoms.copy(), Springs(equilibrium), mdalgo=mdalgo, smass=smass, temperature_end=500.)
    np.testing.assert_array_equal(actual.atoms.positions, reference.atoms.positions)
    np.testing.assert_array_equal(actual.atoms.get_velocities(), reference.atoms.get_velocities())
    assert "TEEND is ignored" in capsys.readouterr().out


def test_unsupported_mdalgo_uses_the_incar_nve_temperature(capsys):
    atoms = two_atoms()
    equilibrium = atoms.positions.copy()
    reference = incar_md(atoms.copy(), Springs(equilibrium), mdalgo=0)
    fallback = incar_md(atoms.copy(), Springs(equilibrium), mdalgo=11)
    assert reference.steps[0].temperature > 0
    assert [step.temperature for step in fallback.steps] == pytest.approx(
        [step.temperature for step in reference.steps]
    )
    assert "MDALGO=11 is not supported" in capsys.readouterr().out


@pytest.mark.parametrize("mdalgo", [1, 3])
def test_all_fixed_atoms_have_zero_reported_temperature(mdalgo):
    atoms = two_atoms()
    start = atoms.get_positions()
    atoms.set_constraint(FixAtoms([0, 1]))
    atoms.set_momenta(np.zeros((2, 3)))
    result = incar_md(atoms, Springs(start), mdalgo=mdalgo)
    assert [step.temperature for step in result.steps] == [0.0] * len(result.steps)
    np.testing.assert_array_equal(result.atoms.positions, start)


def test_smass_minus_two_advances_with_constant_velocity_and_records_forces():
    atoms = two_atoms()
    start = atoms.positions.copy()
    velocity = atoms.get_velocities()
    result = incar_md(atoms, Springs(start), smass=-2)
    expected = start + 6 * units.fs * velocity
    np.testing.assert_allclose(result.atoms.positions, expected)
    np.testing.assert_array_equal(result.atoms.get_velocities(), velocity)
    np.testing.assert_allclose(result.forces, start - expected)
    assert result.steps[-1].potential_energy > 0


@pytest.mark.parametrize("constraint,expected", [(None, 3), ("axis", 5), ("all", 6), ("single", 3)])
def test_nose_hoover_mass_and_degrees_of_freedom(constraint, expected):
    atoms = two_atoms()
    atoms.cell[0] = [4, 3, 0]
    if constraint == "axis":
        atoms.set_constraint(FixCartesian(0, mask=[True, False, False]))
    elif constraint == "all":
        atoms.set_constraint(FixAtoms([0, 1]))
    elif constraint == "single":
        atoms = atoms[:1]
    assert md_runtime._incar_md_degrees_of_freedom(atoms) == expected
    assert md_runtime._nose_hoover_mass(atoms, 2., 1., 300.) == 50.
    mass = md_runtime._nose_hoover_mass(atoms, 0., 1., 300.)
    period_steps = 2 * np.pi * np.sqrt(mass / (2 * expected * units.kB * 300.)) / units.fs
    assert period_steps == pytest.approx(40.)


def test_nose_hoover_ramp_keeps_mass_and_uses_vasp_step_targets(monkeypatch):
    real_integrator = md_runtime._NoseHoover
    seen = []

    class Observe(real_integrator):
        def step(self, forces=None):
            seen.append((self.thermal_energy / (self.ndof * units.kB), self.mass))
            return super().step(forces)

    monkeypatch.setattr(execution, "_NoseHoover", Observe)
    atoms = two_atoms()
    expected_mass = md_runtime._nose_hoover_mass(atoms, 0, 1, 400)
    result = incar_md(atoms, Springs(atoms.positions), mdalgo=2, smass=0, steps=4, temperature_end=400)
    np.testing.assert_allclose(seen, [(175, expected_mass), (250, expected_mass),
                                     (325, expected_mass), (400, expected_mass)])
    assert any(step.thermostat_kinetic > 0 for step in result.steps)


def test_zero_automatic_nose_mass_uses_nve(capsys):
    atoms = two_atoms()
    result = incar_md(atoms, Springs(atoms.positions), mdalgo=2, smass=0, temperature=0.)
    assert all(step.thermostat_kinetic == step.thermostat_potential == 0 for step in result.steps)
    assert "zero Nose mass" in capsys.readouterr().out


def test_nose_hoover_conserved_energy_is_second_order():
    spans = []
    for step_fs in (2.0, 1.0):
        atoms = two_atoms()
        atoms.calc = Springs(atoms.positions)
        initial = atoms.get_kinetic_energy()
        dyn = md_runtime._NoseHoover(atoms, step_fs * units.fs, mass=0.5, temperature=300.)
        error = []
        for _ in range(int(100 / step_fs)):
            dyn.step()
            actual = (atoms.get_potential_energy() + atoms.get_kinetic_energy()
                      + dyn.thermostat_kinetic_energy() + dyn.thermostat_potential_energy())
            error.append(actual - initial)
        spans.append(max(abs(np.array(error))))
    assert spans[0] < 1.5e-3
    assert 3.6 < spans[0] / spans[1] < 4.4


def test_nose_hoover_preserves_fixed_cartesian_components():
    atoms = two_atoms()
    atoms.set_constraint(FixCartesian(0, mask=[True, False, True]))
    atoms.set_velocities([[1., 0.2, -1.], [0.2, 0., 0.]])
    equilibrium = atoms.positions.copy()
    atoms.calc = Springs(equilibrium + 0.25)
    dyn = md_runtime._NoseHoover(atoms, units.fs, mass=0.5, temperature=300.)
    for _ in range(15):
        dyn.step()
        np.testing.assert_array_equal(atoms.positions[0, [0, 2]], equilibrium[0, [0, 2]])
        np.testing.assert_array_equal(atoms.get_momenta()[0, [0, 2]], 0.0)
    assert atoms.positions[0, 1] != equilibrium[0, 1]


@pytest.mark.parametrize("input_tags,mdalgo,smass", [({}, 0, -3), ({"MDALGO": "2", "SMASS": "0"}, 2, 0)])
def test_md_compatibility_outputs_echo_incar_settings(tmp_path, prepare_inputs, input_tags, mdalgo, smass):
    prepare_inputs(tmp_path, incar_overrides={"IBRION": "0", "NSW": "2", **input_tags})
    from tests.conftest import DummyCalculator
    vpmdk.run_workdir(str(tmp_path), calculator=DummyCalculator())
    outcar = (tmp_path / "OUTCAR").read_text()
    assert f"MDALGO = {mdalgo:6d}" in outcar
    assert f"SMASS  = {float(smass)} " in outcar
    incar = ET.parse(tmp_path / "vasprun.xml").find("incar")
    assert int(incar.findtext("i[@name='MDALGO']")) == mdalgo
    assert float(incar.findtext("i[@name='SMASS']")) == smass


@pytest.mark.parametrize("tags", [{"SMASS": "0"}, {"MDALGO": "4"}])
def test_incar_md_progress_and_outcar_are_ascii(tmp_path, prepare_inputs, monkeypatch, tags):
    from tests.conftest import DummyCalculator

    prepare_inputs(tmp_path, incar_overrides={"IBRION": "0", "NSW": "2", **tags})
    buffer = io.BytesIO()
    with io.TextIOWrapper(buffer, encoding="ascii") as stdout:
        with monkeypatch.context() as patch:
            patch.setattr(sys, "stdout", stdout)
            vpmdk.run_workdir(str(tmp_path), calculator=DummyCalculator())
        stdout.flush()
        assert b"Nose-Hoover" in buffer.getvalue()
    outcar = (tmp_path / "OUTCAR").read_text(encoding="ascii")
    assert "Nose mass-parameter (am)" in outcar


@pytest.mark.parametrize("mdalgo,smass,constrained", [
    (0, -3, False), (0, -2, False), (2, -2, False), (2, -3, True),
    (0, 0, False), (2, 1, False), (1, -3, False), (4, -3, False),
])
def test_incar_md_reported_temperature_uses_the_selected_dof(mdalgo, smass, constrained):
    atoms = two_atoms()
    if constrained:
        atoms.set_constraint(FixCartesian(0, mask=(True, False, False)))
        atoms.set_momenta(atoms.get_momenta())
    result = incar_md(atoms, Springs(atoms.positions, stiffness=0), mdalgo=mdalgo, smass=smass, steps=1)
    dof = 5 if constrained else 3 if mdalgo in {0, 2} else 6
    assert result.steps[0].temperature == pytest.approx(2 * result.steps[0].kinetic_energy / (dof * units.kB))


def test_small_positive_smass_warns_about_short_period(capsys):
    atoms = two_atoms()
    incar_md(atoms, Springs(atoms.positions), smass=1e-5, steps=1)
    assert capsys.readouterr().out.count("Nose-Hoover period shorter than 10 MD steps") == 1


def test_nblock_is_used_only_for_interval_scaling(capsys):
    settings = vpmdk._load_incar_settings({"IBRION": 0, "SMASS": -1, "NBLOCK": 3})
    assert settings.thermostat_params["NBLOCK"] == 3
    assert not capsys.readouterr().out
    settings = vpmdk._load_incar_settings({"IBRION": 0, "MDALGO": 2, "SMASS": -1, "NBLOCK": 3})
    assert "NBLOCK" not in settings.thermostat_params
    assert "ignoring NBLOCK. It is used only with MDALGO=0 and SMASS=-1." in capsys.readouterr().out


@pytest.mark.parametrize("raw_nblock", ["0", "-2"])
def test_smass_minus_one_clamps_nblock(tmp_path, capsys, raw_nblock):
    incar = tmp_path / "INCAR"
    incar.write_text(f"IBRION=0\nSMASS=-1\nNBLOCK={raw_nblock}\n")
    settings = vpmdk._load_incar_settings(vpmdk._load_incar(str(incar)))
    assert settings.thermostat_params["NBLOCK"] == 1
    assert capsys.readouterr().out.count("NBLOCK below 1 is treated as 1") == 1


def test_non_md_ignores_fractional_nblock(tmp_path, capsys):
    incar = tmp_path / "INCAR"
    incar.write_text("IBRION=2\nNBLOCK=1.5\n")
    settings = vpmdk._load_incar_settings(vpmdk._load_incar(str(incar)))
    assert "NBLOCK" not in settings.thermostat_params
    assert "ignoring NBLOCK. It is used only with MDALGO=0 and SMASS=-1." in capsys.readouterr().out


@pytest.mark.parametrize(
    "mdalgo,smass,fixed",
    [(1, -3, 0), (2, 0, 0), (2, 0.002, 0), (3, -3, 0), (4, -3, 0), (5, -3, 0),
     (1, -3, 16), (2, 0, 16), (3, -3, 16), (5, -3, 16)],
)
def test_md_species_temperatures_in_harmonic_mixed_mass_system(mdalgo, smass, fixed):
    estimates = []
    for seed in (17, 42, 81):
        atoms = Atoms("W28H4", positions=np.zeros((32, 3)), cell=[12.] * 3)
        rnd = np.random.RandomState(seed)
        stiffness = rnd.uniform(0.6, 1.4, (len(atoms), 3))
        calculator = Springs(atoms.positions, stiffness)
        if fixed:
            atoms.set_constraint(FixAtoms(range(fixed)))
        kT = units.kB * 300.
        atoms.set_positions(rnd.normal(size=(len(atoms), 3)) * np.sqrt(kT / stiffness))
        np.random.seed(seed)
        vpmdk._thermalize_momenta(atoms, 300.)
        frozen = atoms.positions[:fixed].copy()
        atoms.calc = calculator
        timestep = units.fs
        if mdalgo == 2:
            mass = md_runtime._nose_hoover_mass(atoms, smass, 1.0, 300.)
            dynamics = md_runtime._NoseHoover(atoms, timestep, mass=mass, temperature=300.)
        else:
            dynamics, _ = vpmdk._select_md_dynamics(
                atoms, mdalgo, 1.0, 300., None,
                {"ANDERSEN_PROB": 0.1, "LANGEVIN_GAMMA": 10.0},
            )
        masses = atoms.get_masses()
        mobile_heavy = (np.arange(len(atoms)) >= fixed) & (masses > 2)
        light = masses < 2
        samples = []
        for i in range(2000):
            dynamics.step()
            momenta = atoms.get_momenta()
            if fixed:
                assert np.array_equal(atoms.positions[:fixed], frozen)
                assert not momenta[:fixed].any()
            if i >= 300 and i % 5 == 0:
                twice_kinetic = np.sum(momenta**2, axis=1) / masses
                samples.append([twice_kinetic[mobile_heavy].mean(), twice_kinetic[light].mean()])
        estimates.append(np.mean(samples, axis=0) / (3 * units.kB))
    estimates = np.asarray(estimates)
    # Three independent seeds bound the sampling uncertainty. The floor
    # accounts for the finite-size momentum reduction in the Andersen bath.
    tolerance = np.maximum(32., 4.0 * np.std(estimates, axis=0, ddof=1) / np.sqrt(len(estimates)))
    np.testing.assert_array_less(np.abs(estimates.mean(axis=0) - 300.), tolerance)
