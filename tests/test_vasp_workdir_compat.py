"""Regression checks for VASP-compatible inputs and ionic artifacts."""

import re
import os
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.calculators.vasp import Vasp
from ase.constraints import FixAtoms, FixCartesian, FixScaled
from ase.io import read, write

import vpmdk


class HarmonicCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, center, *, fail_after=None):
        super().__init__()
        self.center = np.asarray(center)
        self.fail_after = fail_after
        self.calls = 0

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("test interruption")
        delta = atoms.positions - self.center
        self.results = {"energy": float(np.sum(delta**2) / 2), "forces": -delta}


def _use_ase_poscar_adapter(monkeypatch):
    """Mimic pymatgen's production constraint conversion with ASE input."""
    def get_atoms(atoms):
        atoms = atoms.copy()
        atoms.set_constraint([
            FixCartesian(item.get_indices(), mask=item.mask) if isinstance(item, FixScaled) else item
            for item in atoms.constraints
        ])
        return atoms

    monkeypatch.setattr(vpmdk, "read_structure", lambda path, _potcar: read(path, format="vasp"))
    monkeypatch.setattr(vpmdk.AseAtomsAdaptor, "get_atoms", staticmethod(get_atoms))


def _write_inputs(directory, atoms, incar):
    write(directory / "POSCAR", atoms, format="vasp", direct=True)
    (directory / "INCAR").write_text(incar)


@pytest.mark.parametrize("ibrion", [9, 11, 12, 40, 44])
@pytest.mark.parametrize("neb_mode", [False, True])
def test_unsupported_ibrion_fails_before_build(tmp_path, monkeypatch, ibrion, neb_mode):
    (tmp_path / "INCAR").write_text(f"IBRION={ibrion}; NSW=2\n" + ("IMAGES=1\n" if neb_mode else ""))
    monkeypatch.setattr(vpmdk, "_build_workdir_calculator",
                        lambda *args, **kwargs: pytest.fail("built a calculator for an unsupported run"))
    with pytest.raises(vpmdk.UnsupportedInputError, match=f"IBRION={ibrion}"):
        vpmdk.run_workdir(str(tmp_path))


@pytest.mark.parametrize("ibrion", [5, 6, 7, 8])
def test_neb_rejects_force_constant_modes_before_calculation(tmp_path, monkeypatch, ibrion):
    (tmp_path / "INCAR").write_text(f"IBRION={ibrion}; NSW=2; IMAGES=1\n")
    for name in ("00", "01", "02"):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(vpmdk, "_build_workdir_calculator",
                        lambda *args, **kwargs: pytest.fail("built a calculator for an unsupported run"))
    with pytest.raises(vpmdk.UnsupportedInputError, match=rf"IBRION={ibrion}.*NEB.*1, 2, or 3"):
        vpmdk.run_workdir(str(tmp_path))


def _skewed_copper():
    atoms = bulk("Cu").repeat((2, 2, 2))
    atoms.set_cell(np.array([[1, 0, 0], [0, 1, 0], [1, 0, 1]]) @ atoms.cell)
    atoms.translate([0.22, 0.31, 0.15])
    atoms.positions[:3] += [[0.07, -0.05, 0.03], [-0.06, 0.08, 0.02], [0.02, 0.07, 0.05]]
    masks = np.array([[True, False, True], [False, False, True], [True, False, False]])
    atoms.set_constraint([FixScaled(i, mask) for i, mask in enumerate(masks)])
    atoms.wrap()
    return atoms, masks


@pytest.mark.parametrize("mode", ["relax-fixed", "relax-cell", "nose", "langevin"])
def test_workdir_selective_dynamics_follows_skewed_lattice(tmp_path, monkeypatch, mode):
    _use_ase_poscar_adapter(monkeypatch)
    atoms, masks = _skewed_copper()
    if mode.startswith("relax"):
        isif = 3 if mode == "relax-cell" else 2
        incar = f"IBRION=2; NSW=150; ISIF={isif}; EDIFFG=-0.00015\n"
    else:
        settings = "SMASS=0; MDALGO=2" if mode == "nose" else "MDALGO=3; LANGEVIN_GAMMA=20"
        incar = f"IBRION=0; NSW=10; POTIM=1; TEBEG=300; {settings}\n"
    _write_inputs(tmp_path, atoms, incar)
    vpmdk.run_workdir(str(tmp_path), calculator=EMT())
    final = read(tmp_path / "CONTCAR")
    delta = final.get_scaled_positions()[:3] - atoms.get_scaled_positions()[:3]
    np.testing.assert_allclose((delta - np.rint(delta))[masks], 0, atol=1e-13)
    assert np.any(np.abs(delta[~masks]) > 1e-5)
    for constraint, mask in zip(final.constraints, masks):
        np.testing.assert_array_equal(constraint.mask, mask)
    if mode.startswith("relax"):
        final.calc = EMT()
        forces = final.get_forces(apply_constraint=False)
        for index, mask in enumerate(masks):
            np.testing.assert_allclose(forces[index] @ np.asarray(final.cell)[~mask].T, 0, atol=6e-4)


def test_cartesian_axes_keep_existing_constraint_behavior():
    from vpmdk_core.runtime.common import _apply_selective_dynamics_directions

    atoms = Atoms("Cu", positions=[[1., 1., 1.]], cell=[5., 6., 7.], pbc=True)
    atoms.set_constraint(FixCartesian(0, mask=(True, False, True)))
    reference = atoms.copy()
    _apply_selective_dynamics_directions(atoms, andersen=True)
    for item in (atoms, reference):
        item.set_positions([[2., 2., 2.]])
        item.set_momenta([[0.1, 0.2, 0.3]])
    np.testing.assert_allclose(atoms.positions, reference.positions)
    np.testing.assert_allclose(atoms.get_momenta(), reference.get_momenta())


def test_andersen_rejects_oblique_flags_before_build(tmp_path, monkeypatch):
    _use_ase_poscar_adapter(monkeypatch)
    atoms, _ = _skewed_copper()
    _write_inputs(tmp_path, atoms, "IBRION=0; NSW=2; MDALGO=1\n")
    monkeypatch.setattr(vpmdk, "_build_workdir_calculator",
                        lambda *args, **kwargs: pytest.fail("built a calculator for invalid Andersen input"))
    with pytest.raises(vpmdk.WorkdirInputError, match="MDALGO=1.*SMASS=0"):
        vpmdk.run_workdir(str(tmp_path))


def _xml_forces(node):
    return np.array([row.text.split() for row in node.findall("varray[@name='forces']/v")], dtype=float)


def test_fixed_forces_written_raw_and_selective_flags_readable(tmp_path, monkeypatch):
    _use_ase_poscar_adapter(monkeypatch)
    atoms = Atoms("Cu2", positions=[[1, 1, 1], [2, 2, 2]], cell=[5] * 3, pbc=True)
    atoms.set_constraint([FixAtoms(0), FixScaled(1, (True, False, True))])
    _write_inputs(tmp_path, atoms, "IBRION=-1; NSW=0; ISIF=0\n")
    calculator = HarmonicCalculator([[2, 3, 4], [6, 7, 8]])
    vpmdk.run_workdir(str(tmp_path), calculator=calculator)
    expected = [[1, 2, 3], [4, 5, 6]]
    xml = ET.parse(tmp_path / "vasprun.xml")
    np.testing.assert_array_equal(_xml_forces(xml.find("calculation")), expected)
    output = (tmp_path / "OUTCAR").read_text()
    force_rows = output.split("TOTAL-FORCE (eV/Angst)")[1].splitlines()[2:4]
    np.testing.assert_array_equal([[float(n) for n in row.split()[3:]] for row in force_rows], expected)
    assert "5.00000000" in next(row for row in output.splitlines() if "FORCES: max atom" in row)
    assert calculator.calls == 1
    frames = read(tmp_path / "vasprun.xml", format="vasp-xml", index=-1)
    np.testing.assert_array_equal(frames.get_forces(apply_constraint=False), expected)
    np.testing.assert_array_equal(frames.get_forces(), [[0, 0, 0], [0, 5, 0]])
    from pymatgen.io import vasp
    if hasattr(vasp, "Vasprun"):
        parsed = vasp.Vasprun(tmp_path / "vasprun.xml", parse_potcar_file=False)
        assert parsed.final_structure.site_properties["selective_dynamics"] == [[False] * 3, [False, True, False]]


@pytest.mark.parametrize("mode", [0, 2])
def test_interrupted_run_keeps_current_restart_and_clears_previous_xml(tmp_path, monkeypatch, mode):
    _use_ase_poscar_adapter(monkeypatch)
    atoms = Atoms("Cu2", positions=[[1, 1, 1], [2, 2, 2]], cell=[5] * 3, pbc=True)
    _write_inputs(tmp_path, atoms, f"IBRION={mode}; NSW=6; ISIF=0; TEBEG=300\n")
    target = tmp_path / "old.xml"
    target.write_text("<old />")
    (tmp_path / "vasprun.xml").symlink_to(target)
    (tmp_path / "CONTCAR").write_text("old")
    with pytest.raises(RuntimeError, match="test interruption"):
        vpmdk.run_workdir(str(tmp_path), calculator=HarmonicCalculator([[3, 3, 3], [3, 3, 3]], fail_after=2))
    assert (tmp_path / "vasprun.xml").is_symlink()
    assert target.read_bytes() == b""
    assert np.any(read(tmp_path / "CONTCAR").positions != atoms.positions)


def test_bad_input_keeps_previous_outputs(tmp_path, monkeypatch):
    _use_ase_poscar_adapter(monkeypatch)
    atoms = Atoms("Cu", positions=[[1, 1, 1]], cell=[5] * 3, pbc=True)
    _write_inputs(tmp_path, atoms, "IBRION=0; NSW=5; MDALGO=4; TEBEG=0\n")
    artifacts = [tmp_path / name for name in ("OUTCAR", "CONTCAR", "vasprun.xml")]
    for path in artifacts:
        path.write_bytes(b"previous")
    with pytest.raises(vpmdk.WorkdirInputError, match="positive TEBEG"):
        vpmdk.run_workdir(str(tmp_path), calculator=EMT())
    assert all(path.read_bytes() == b"previous" for path in artifacts)


@pytest.mark.parametrize("steps,expected", [(1, False), (40, True)])
def test_ase_vasp_reads_relaxation_convergence(tmp_path, monkeypatch, steps, expected):
    _use_ase_poscar_adapter(monkeypatch)
    atoms = Atoms("Cu", positions=[[1, 1, 1]], cell=[5] * 3, pbc=True)
    _write_inputs(tmp_path, atoms, f"IBRION=2; NSW={steps}; ISIF=2; EDIFFG=-0.001\n")
    vpmdk.run_workdir(str(tmp_path), calculator=HarmonicCalculator([[2, 2, 2]]))
    assert Vasp(directory=str(tmp_path), ibrion=2, nsw=steps).read_convergence() is expected


@pytest.mark.parametrize("steps,converged", [(1, False), (50, True)])
def test_neb_records_optimizer_force_and_parent_convergence(tmp_path, monkeypatch, steps, converged):
    _use_ase_poscar_adapter(monkeypatch)
    (tmp_path / "INCAR").write_text(f"IBRION=2; NSW={steps}; IMAGES=1; ISIF=2; EDIFFG=-0.002\nLCLIMB=F\n")
    for i, position in enumerate([[1, 2, 2], [1.8, 2.3, 2], [3, 2, 2]]):
        image = tmp_path / f"{i:02}"
        image.mkdir()
        # Exercise a moving image whose restart file is also its only input.
        name = "CONTCAR" if i == 1 else "POSCAR"
        write(image / name, Atoms("Cu", positions=[position], cell=[8] * 3, pbc=True),
              format="vasp", direct=True)
    vpmdk.run_workdir(str(tmp_path), calculator=HarmonicCalculator([[2.5, 2, 2]]))
    xml = ET.parse(tmp_path / "vasprun.xml")
    assert int(xml.findtext("incar/i[@name='NSW']")) == steps
    assert int(xml.findtext("parameters/separator/i[@name='NSW']")) == 3 + converged
    image = (tmp_path / "01" / "OUTCAR").read_text()
    reported_fmax = float(re.findall(r"FORCES: max atom, RMS\s+(\S+)", image)[-1])
    assert (reported_fmax <= 0.002) is converged
    raw = _xml_forces(ET.parse(tmp_path / "01" / "vasprun.xml").findall("calculation")[-1])[0]
    np.testing.assert_array_equal(_xml_forces(xml.findall("calculation")[1])[0], raw)
    chain = np.array(image.rsplit("CHAIN-FORCE (eV/Angst)", 1)[1].splitlines()[2].split()[3:], dtype=float)
    combined = np.array(image.rsplit("CHAIN + TOTAL  (eV/Angst)", 1)[1].splitlines()[2].split(), dtype=float)
    np.testing.assert_allclose(raw + chain, combined, atol=7e-6)
    assert np.linalg.norm(combined) == pytest.approx(reported_fmax, abs=1e-5)
    from pymatgen.io import vasp
    if hasattr(vasp, "Vasprun"):
        assert vasp.Vasprun(tmp_path / "vasprun.xml", parse_potcar_file=False).converged_ionic is converged


def test_neb_abort_refreshes_restart_even_when_contcar_is_input(tmp_path, monkeypatch):
    _use_ase_poscar_adapter(monkeypatch)
    (tmp_path / "INCAR").write_text("IBRION=2; NSW=5; IMAGES=1; ISIF=2; LCLIMB=F\n")
    for i, position in enumerate([[1, 2, 2], [1.8, 2.3, 2], [3, 2, 2]]):
        image = tmp_path / f"{i:02}"
        image.mkdir()
        write(image / "CONTCAR", Atoms("Cu", positions=[position], cell=[8] * 3, pbc=True),
              format="vasp", direct=True)
        (image / "vasprun.xml").write_text("previous")
    (tmp_path / "vasprun.xml").write_text("previous")
    with pytest.raises(RuntimeError, match="test interruption"):
        vpmdk.run_workdir(str(tmp_path), calculator=HarmonicCalculator([[2, 2, 2]], fail_after=0))
    assert (tmp_path / "vasprun.xml").read_bytes() == b""
    np.testing.assert_allclose(read(tmp_path / "01" / "CONTCAR").positions, [[1.8, 2.3, 2]])
    assert (tmp_path / "01" / "vasprun.xml").read_bytes() == b""


def test_phonopy_example_shows_vpmdk_error_before_cleanup(tmp_path):
    source = Path(__file__).resolve().parents[1] / "examples" / "phonopy_supercell_dfpt_force_constants"
    example = tmp_path / "examples" / source.name
    example.mkdir(parents=True)
    for name in ("run.sh", "POSCAR", "BCAR", "INCAR"):
        shutil.copyfile(source / name, example / name)
    phonopy = tmp_path / "phonopy"
    phonopy.write_text('#!/bin/sh\ncp POSCAR SPOSCAR\n')
    phonopy.chmod(0o755)
    fake_python = tmp_path / "fake-python"
    fake_python.write_text('#!/bin/sh\necho "Set ORB_MODEL for renamed checkpoint." >&2\nexit 17\n')
    fake_python.chmod(0o755)
    checkpoint = tmp_path / "renamed.ckpt"
    checkpoint.touch()
    completed = subprocess.run(
        ["bash", str(example / "run.sh")], capture_output=True, text=True, check=False,
        env={**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
             "PYTHON": str(fake_python), "ORB_MODEL_PATH": str(checkpoint)},
    )
    assert completed.returncode == 17
    assert "Set ORB_MODEL for renamed checkpoint." in completed.stderr


def test_md_start_clears_old_xdatcar_before_first_step(tmp_path, monkeypatch):
    _use_ase_poscar_adapter(monkeypatch)
    atoms = Atoms("Cu2", positions=[[1, 1, 1], [2, 2, 2]], cell=[5] * 3, pbc=True)
    _write_inputs(tmp_path, atoms, "IBRION=0; NSW=6; ISIF=0; TEBEG=300\n")
    path = tmp_path / "XDATCAR"
    path.write_text("old trajectory")
    with pytest.raises(RuntimeError, match="test interruption"):
        vpmdk.run_workdir(str(tmp_path), calculator=HarmonicCalculator(atoms.positions, fail_after=0))
    assert path.read_bytes() == b""


def test_contcar_writes_complete_text_with_comment_in_one_open(tmp_path, monkeypatch):
    import builtins
    import io
    from vpmdk_core.io import vasp_compat

    atoms = Atoms("Cu2", positions=[[1., 1., 1.], [2., 2., 2.]], cell=[5.] * 3, pbc=True)
    atoms.set_constraint(FixScaled(1, (True, False, False)))
    atoms.set_velocities([[0.01, 0.02, 0.03], [0.01, 0.02, 0.03]])
    path = tmp_path / "CONTCAR"
    monkeypatch.setattr(vasp_compat, "_vasp_comment_from_atoms", lambda _: "original POSCAR comment")
    buffer = io.StringIO()
    write(buffer, atoms, format="vasp", direct=True)
    expected = ("original POSCAR comment\n" + buffer.getvalue().partition("\n")[2]).encode()
    opens = []
    original = builtins.open

    def count_opens(name, mode="r", *args, **kwargs):
        if Path(name) == path:
            opens.append(mode)
        return original(name, mode, *args, **kwargs)

    monkeypatch.setattr(vasp_compat, "open", count_opens, raising=False)
    vasp_compat._write_vasp_structure(str(path), atoms)
    assert opens == ["w"]
    assert path.read_bytes() == expected


@pytest.mark.parametrize("ibrion", [-1, 5, 6, 7, 8])
def test_independent_neb_chain_plus_total_sums_printed_forces(tmp_path, monkeypatch, ibrion):
    _use_ase_poscar_adapter(monkeypatch)
    (tmp_path / "INCAR").write_text(f"IBRION={ibrion}; NSW=0; IMAGES=1; ISIF=0\n")
    for i in range(3):
        path = tmp_path / f"{i:02}"
        path.mkdir()
        atoms = Atoms("Cu2", positions=[[1, 1, 1], [1.5 + i * 0.5, 2, 2]], cell=[5] * 3, pbc=True)
        atoms.set_constraint(FixAtoms(0))
        write(path / "POSCAR", atoms, format="vasp", direct=True)
    vpmdk.run_workdir(str(tmp_path), calculator=HarmonicCalculator([[2, 2, 2], [3, 3, 3]]))
    output = (tmp_path / "01" / "OUTCAR").read_text()

    def force_columns(heading):
        lines = output.split(heading, 1)[1].splitlines()[2:4]
        return np.array([[float(x) for x in line.split()[-3:]] for line in lines])

    raw = force_columns("TOTAL-FORCE (eV/Angst)")
    chain = force_columns("CHAIN-FORCE (eV/Angst)")
    combined = force_columns("CHAIN + TOTAL  (eV/Angst)")
    assert raw[0] == pytest.approx([1., 1., 1.])
    assert chain[1] == pytest.approx([-1., 0., 0.])
    assert combined == pytest.approx(raw + chain)
