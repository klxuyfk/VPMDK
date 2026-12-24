from __future__ import annotations

import sys
import json
import time
from pathlib import Path
import importlib
import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.vasp import VaspChargeDensity

import vpmdk
import vpmdk.compat.vasp as vasp_compat
charge_density_module = importlib.import_module("vpmdk_core.charge_density")
charge3net_runner_spec = importlib.util.spec_from_file_location(
    "vpmdk_core_charge3net_runner",
    Path(__file__).resolve().parents[1] / "src" / "vpmdk_core" / "charge3net_runner.py",
)
assert charge3net_runner_spec is not None and charge3net_runner_spec.loader is not None
charge3net_runner_module = importlib.util.module_from_spec(charge3net_runner_spec)
charge3net_runner_spec.loader.exec_module(charge3net_runner_module)
deepcdp_runner_spec = importlib.util.spec_from_file_location(
    "vpmdk_core_deepcdp_runner",
    Path(__file__).resolve().parents[1] / "src" / "vpmdk_core" / "deepcdp_runner.py",
)
assert deepcdp_runner_spec is not None and deepcdp_runner_spec.loader is not None
deepcdp_runner_module = importlib.util.module_from_spec(deepcdp_runner_spec)
deepcdp_runner_spec.loader.exec_module(deepcdp_runner_module)


class _FakeLoadedDensity:
    def __init__(self, density, spin_density=None):
        self.files = ["density"] if spin_density is None else ["density", "spin_density"]
        self._payload = {"density": density}
        if spin_density is not None:
            self._payload["spin_density"] = spin_density

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def __getitem__(self, key):
        return self._payload[key]


def test_determine_vasp_fft_grid_matches_normal_reference():
    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.75, 0.0]],
        cell=[
            [10.5475997925, 0.0, 0.0],
            [-5.2737998962, 9.1344893692, 0.0],
            [0.0, 0.0, 8.4589996338],
        ],
        pbc=True,
    )

    grid_shape = vasp_compat.determine_vasp_fft_grid(atoms, {"PREC": "N", "ENCUT": "400"})

    assert grid_shape == (108, 108, 84)


def test_determine_vasp_fft_grid_matches_accurate_reference():
    atoms = Atoms(
        "Ti2O4",
        positions=np.zeros((6, 3)),
        cell=[
            [4.594, 0.0, 0.0],
            [0.0, 4.594, 0.0],
            [0.0, 0.0, 2.958],
        ],
        pbc=True,
    )

    grid_shape = vasp_compat.determine_vasp_fft_grid(atoms, {"PREC": "A", "ENCUT": "350"})

    assert grid_shape == (60, 60, 40)


def test_determine_vasp_fft_grid_respects_explicit_fine_grid(load_atoms):
    atoms = load_atoms()

    grid_shape = vasp_compat.determine_vasp_fft_grid(
        atoms,
        {"ENCUT": "520", "NGXF": "20", "NGYF": "24", "NGZF": "28"},
    )

    assert grid_shape == (20, 24, 28)


def test_determine_vasp_fft_grid_preserves_partial_explicit_coarse_override():
    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.75, 0.0]],
        cell=[
            [10.5475997925, 0.0, 0.0],
            [-5.2737998962, 9.1344893692, 0.0],
            [0.0, 0.0, 8.4589996338],
        ],
        pbc=True,
    )

    grid_shape = vasp_compat.determine_vasp_fft_grid(
        atoms,
        {"PREC": "N", "ENCUT": "400", "NGX": "80", "NGZ": "60"},
    )

    assert grid_shape == (160, 108, 120)


@pytest.mark.parametrize(
    "incar",
    [
        # ENCUT=1e30 is finite and passes every is-it-a-number check, but it
        # pushes the per-axis smooth-number search past 1e17 candidates, each
        # trial-dividing to sqrt(candidate): a multi-year spin that wedged a
        # server worker permanently on one request. It must be rejected as an
        # input error, and FAST.
        {"PREC": "N", "ENCUT": "1e30"},
        # The explicit-grid route has the same class of hole: NGXF=1e12 sails
        # through the positive-integer check and only fails at CHGCAR-write
        # time as a MemoryError, i.e. a "retryable" exit 2 a batch driver
        # resubmits forever. The grid is pure input; judge it at input time.
        {"NGXF": "1e12", "NGYF": "64", "NGZF": "64"},
        {"ENCUT": "400", "PREC": "N", "NGX": "1e12"},
    ],
    ids=["absurd-encut", "absurd-ngxf", "absurd-ngx"],
)
def test_determine_vasp_fft_grid_rejects_absurd_grids_fast(incar):
    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.75, 0.0]],
        cell=[
            [10.5475997925, 0.0, 0.0],
            [-5.2737998962, 9.1344893692, 0.0],
            [0.0, 0.0, 8.4589996338],
        ],
        pbc=True,
    )

    started = time.monotonic()
    with pytest.raises(ValueError, match="exceeds the supported maximum"):
        vasp_compat.determine_vasp_fft_grid(atoms, incar)
    assert time.monotonic() - started < 5.0


def test_determine_vasp_fft_grid_bounds_the_total_not_just_each_axis():
    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.75, 0.0]],
        cell=np.eye(3) * 8.0,
        pbc=True,
    )
    with pytest.raises(ValueError, match="total points"):
        vasp_compat.determine_vasp_fft_grid(
            atoms, {"NGXF": "99999", "NGYF": "99999", "NGZF": "99999"}
        )
    # One long axis with small others stays inside both bounds.
    assert vasp_compat.determine_vasp_fft_grid(
        atoms, {"NGXF": "100000", "NGYF": "4", "NGZF": "4"}
    ) == (100000, 4, 4)


def test_next_even_smooth_number_accepts_values_below_the_cap():
    # The bound must not clip legitimate grids: the cap sits >10x above the
    # largest realistic per-axis count, and values just under it still return
    # promptly (7-smooth numbers stay dense at this magnitude).
    assert charge_density_module._next_even_smooth_number(108) == 108
    below_cap = charge_density_module._next_even_smooth_number(
        charge_density_module._MAX_FFT_GRID_POINTS_PER_AXIS - 1
    )
    assert below_cap >= charge_density_module._MAX_FFT_GRID_POINTS_PER_AXIS - 1


@pytest.mark.parametrize(
    ("grid_shape", "message"),
    [
        ((63.9, 64, 64), "Invalid grid shape"),
        ((64, 0.5, 64), "Invalid grid shape"),
    ],
)
def test_coerce_grid_shape_rejects_non_integral_values(grid_shape, message):
    with pytest.raises(ValueError, match=message):
        charge_density_module._coerce_grid_shape(grid_shape)


@pytest.mark.parametrize(
    "incar",
    [
        {"NGXF": "63.9", "NGYF": "64", "NGZF": "64"},
        {"ENCUT": "400", "PREC": "N", "NGX": "63.9"},
    ],
)
def test_determine_vasp_fft_grid_rejects_non_integral_explicit_values(incar):
    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.75, 0.0]],
        cell=[
            [10.5475997925, 0.0, 0.0],
            [-5.2737998962, 9.1344893692, 0.0],
            [0.0, 0.0, 8.4589996338],
        ],
        pbc=True,
    )

    with pytest.raises(ValueError):
        vasp_compat.determine_vasp_fft_grid(atoms, incar)


def test_next_even_smooth_number_never_rounds_down():
    result = charge_density_module._next_even_smooth_number(10.1)

    assert result >= 10.1
    assert result % 2 == 0
    assert charge_density_module._largest_prime_factor(result) <= 7


def test_charge_env_paths_resolve_relative_to_preserved_caller_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    source_dir = caller_dir / "charge_src"
    source_dir.mkdir()
    model_path = caller_dir / "charge_model.pt"
    model_path.write_text("checkpoint")

    monkeypatch.chdir(run_dir)
    monkeypatch.setenv(charge_density_module._CHARGE_ENV_BASE_DIR_VAR, str(caller_dir))
    monkeypatch.setenv("VPMDK_CHARGE_PYTHON", "charge_env/bin/python")
    monkeypatch.setenv("VPMDK_CHARGE_SOURCE_DIR", "charge_src")
    monkeypatch.setenv("VPMDK_CHARGE_MODEL", "charge_model.pt")

    assert (
        charge_density_module._resolve_charge_python(None)
        == str((caller_dir / "charge_env" / "bin" / "python").resolve())
    )
    assert charge_density_module._resolve_charge_source_dir(None) == str(source_dir.resolve())
    assert charge_density_module._resolve_charge_model_path(None, None) == str(model_path.resolve())


def test_explicit_charge_model_path_expands_user_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    monkeypatch.setenv("HOME", str(home_dir))

    resolved = charge_density_module._resolve_charge_model_path("~/models/charge3net_mp.pt", None)

    assert resolved == str((home_dir / "models" / "charge3net_mp.pt").resolve())


def test_explicit_charge_python_path_expands_user_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    monkeypatch.setenv("HOME", str(home_dir))

    resolved = charge_density_module._resolve_charge_python("~/charge-env/bin/python")

    assert resolved == str((home_dir / "charge-env" / "bin" / "python").resolve())


def test_explicit_charge_paths_remain_relative_to_current_context(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(charge_density_module._CHARGE_ENV_BASE_DIR_VAR, "/tmp/caller")

    assert charge_density_module._resolve_charge_python("relative-python") == "relative-python"
    assert charge_density_module._resolve_charge_source_dir("relative-source") == "relative-source"
    assert (
        charge_density_module._resolve_charge_model_path("relative-model.pt", "relative-source")
        == "relative-model.pt"
    )


def test_backend_specific_charge_env_vars_override_generic_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    monkeypatch.setenv(charge_density_module._CHARGE_ENV_BASE_DIR_VAR, str(caller_dir))
    monkeypatch.setenv("VPMDK_CHARGE_PYTHON", "generic-env/bin/python")
    monkeypatch.setenv("VPMDK_DEEPDFT_PYTHON", "deepdft-env/bin/python")
    monkeypatch.setenv("VPMDK_CHARGE_SOURCE_DIR", "generic-src")
    monkeypatch.setenv("VPMDK_DEEPDFT_SOURCE_DIR", "deepdft-src")
    monkeypatch.setenv("VPMDK_CHARGE_MODEL", "generic-model")
    monkeypatch.setenv("VPMDK_DEEPDFT_MODEL", "deepdft-model")

    assert charge_density_module._resolve_charge_python(None, backend="DEEPDFT") == str(
        (caller_dir / "deepdft-env" / "bin" / "python").resolve()
    )
    assert charge_density_module._resolve_charge_source_dir(None, backend="DEEPDFT") == str(
        (caller_dir / "deepdft-src").resolve()
    )
    assert charge_density_module._resolve_charge_model_path(
        None,
        None,
        backend="DEEPDFT",
    ) == str((caller_dir / "deepdft-model").resolve())


def test_charge3net_runner_adjusts_singleton_tail_slice():
    batch_start, batch_stop, keep_slice = charge3net_runner_module._adjust_singleton_probe_slice(
        2500,
        2501,
        2501,
    )

    assert (batch_start, batch_stop) == (2499, 2501)
    assert keep_slice.indices(2) == (1, 2, 1)


def test_charge3net_runner_preserves_only_probe_when_total_is_one():
    batch_start, batch_stop, keep_slice = charge3net_runner_module._adjust_singleton_probe_slice(
        0,
        1,
        1,
    )

    assert (batch_start, batch_stop) == (0, 1)
    assert keep_slice.indices(1) == (0, 1, 1)


def test_deepcdp_runner_normalizes_layers_prefix_in_checkpoint_keys():
    normalized = deepcdp_runner_module._normalize_state_dict_keys(
        {
            "layers.0.weight": np.zeros((3, 2), dtype=np.float32),
            "layers.0.bias": np.zeros(3, dtype=np.float32),
        }
    )

    assert set(normalized) == {"0.weight", "0.bias"}


def test_deepcdp_runner_normalizes_dataparallel_layers_prefix_in_checkpoint_keys():
    normalized = deepcdp_runner_module._normalize_state_dict_keys(
        {
            "module.layers.0.weight": np.zeros((3, 2), dtype=np.float32),
            "module.layers.0.bias": np.zeros(3, dtype=np.float32),
        }
    )

    assert set(normalized) == {"0.weight", "0.bias"}


def test_deepcdp_runner_requires_explicit_species():
    args = SimpleNamespace(species=None)

    with pytest.raises(ValueError, match="DeepCDP species must be provided"):
        deepcdp_runner_module._resolve_species(args, {}, None)


def test_deepcdp_runner_preserves_numeric_species_from_metadata():
    args = SimpleNamespace(species=None)

    assert deepcdp_runner_module._resolve_species(args, {"species": [1, 8]}, None) == [1, 8]


def test_deepcdp_runner_parses_numeric_species_from_cli_string():
    args = SimpleNamespace(species="1,8")

    assert deepcdp_runner_module._resolve_species(args, {}, None) == [1, 8]


def test_deepcdp_runner_requires_explicit_activation():
    args = SimpleNamespace(activation=None)

    with pytest.raises(ValueError, match="DeepCDP activation must be provided"):
        deepcdp_runner_module._resolve_activation(args, {})


def test_deepcdp_runner_accepts_activation_from_metadata():
    args = SimpleNamespace(activation=None)

    assert deepcdp_runner_module._resolve_activation(args, {"activation": "silu"}) == "silu"


def test_deepcdp_runner_prepare_source_dir_prepends_resolved_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    source_dir = tmp_path / "deepcdp-checkout"
    source_dir.mkdir()
    original_sys_path = list(sys.path)

    monkeypatch.setattr(deepcdp_runner_module.sys, "path", list(original_sys_path))

    resolved = deepcdp_runner_module._prepare_source_dir(str(source_dir))

    assert resolved == str(source_dir.resolve())
    assert deepcdp_runner_module.sys.path[0] == str(source_dir.resolve())

    deepcdp_runner_module._prepare_source_dir(str(source_dir))

    assert deepcdp_runner_module.sys.path.count(str(source_dir.resolve())) == 1


def test_write_chgcar_roundtrips_density(tmp_path: Path, load_atoms):
    atoms = load_atoms()
    density = np.arange(24, dtype=float).reshape(2, 3, 4) / 10.0
    path = tmp_path / "CHGCAR"

    vasp_compat.write_chgcar(path, atoms, density)

    reread = VaspChargeDensity(filename=str(path))
    assert np.allclose(reread.chg[-1], density)


def test_write_chgcar_uses_bader_compatible_header_precision(tmp_path: Path, load_atoms):
    atoms = load_atoms()
    atoms.pbc = [True, True, False]
    coordinates = np.array([[1024.125, -10.25, -0.875]] * len(atoms))
    atoms.set_scaled_positions(coordinates)
    expected = np.array([[0.125, 0.75, -0.875]] * len(atoms))
    density = np.ones((2, 2, 2), dtype=float)
    path = tmp_path / "CHGCAR"

    vasp_compat.write_chgcar(path, atoms, density)

    lines = path.read_text().splitlines()
    scale = float(lines[1])
    cell = np.array([[float(value) for value in line.split()] for line in lines[2:5]])
    assert scale == pytest.approx(1.0)
    assert np.allclose(cell, atoms.cell.array)
    assert lines[5].split() == [atoms[0].symbol]
    assert lines[6].split() == [str(len(atoms))]
    for line, expected_position in zip(lines[8:8 + len(atoms)], expected, strict=True):
        assert len(line) == 30
        values = [float(line[offset:offset + 10]) for offset in (0, 10, 20)]
        assert values == pytest.approx(expected_position)
    reread = VaspChargeDensity(str(path))
    assert reread.atoms[-1].get_scaled_positions(wrap=False) == pytest.approx(expected)
    assert reread.chg[-1] == pytest.approx(density)
    assert atoms.get_scaled_positions(wrap=False) == pytest.approx(coordinates)


def test_write_chgcar_accepts_full_width_first_coordinate(tmp_path: Path, load_atoms):
    atoms = load_atoms()
    atoms.pbc = [False, True, True]
    coordinates = [[-10.25, 0.125, 0.875]] * len(atoms)
    atoms.set_scaled_positions(coordinates)
    path = tmp_path / "CHGCAR"

    vasp_compat.write_chgcar(path, atoms, np.ones((2, 2, 2)))

    assert path.read_text().splitlines()[8] == "-10.250000  0.125000  0.875000"
    reread = VaspChargeDensity(str(path))
    assert reread.atoms[-1].get_scaled_positions(wrap=False) == pytest.approx(
        np.array(coordinates)
    )


@pytest.mark.parametrize(
    ("axis", "coordinate", "field"),
    [(0, 1000.0, "1000.00000"), (1, -10.25, " -10.25000"), (2, -1000000.0, " -1000000.")],
)
def test_write_chgcar_shortens_exact_decimals_to_fit(
    tmp_path: Path, load_atoms, axis: int, coordinate: float, field: str,
) -> None:
    atoms = load_atoms()
    atoms.pbc[axis] = False
    position = [0.125, 0.5, 0.875]
    position[axis] = coordinate
    coordinates = np.array([position] * len(atoms))
    atoms.set_scaled_positions(coordinates)
    path = tmp_path / "CHGCAR"

    vasp_compat.write_chgcar(path, atoms, np.ones((2, 2, 2)))

    row = path.read_text().splitlines()[8]
    assert len(row) == 30
    assert row[axis * 10 : (axis + 1) * 10] == field
    reread = VaspChargeDensity(str(path))
    assert reread.atoms[-1].get_scaled_positions(wrap=False) == pytest.approx(coordinates)


@pytest.mark.parametrize(
    ("axis", "coordinate"), [(0, 1000.123456), (1, -10.250001), (2, 100.123456)],
)
def test_write_chgcar_rejects_unrepresentable_nonperiodic_coordinates(
    tmp_path: Path, load_atoms, axis: int, coordinate: float,
):
    atoms = load_atoms()
    atoms.pbc = True
    atoms.pbc[axis] = False
    position = [0.125, 0.5, 0.875]
    position[axis] = coordinate
    atoms.set_scaled_positions([position] * len(atoms))
    path = tmp_path / "CHGCAR"
    path.write_text("previous output\n")

    with pytest.raises(ValueError, match="atom 1.*fixed-width"):
        vasp_compat.write_chgcar(path, atoms, np.ones((2, 2, 2)))

    assert path.read_text() == "previous output\n"


def test_public_predict_charge_density_uses_backend_runner(
    monkeypatch: pytest.MonkeyPatch,
):
    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.75, 0.0]],
        cell=[
            [10.5475997925, 0.0, 0.0],
            [-5.2737998962, 9.1344893692, 0.0],
            [0.0, 0.0, 8.4589996338],
        ],
        pbc=True,
    )
    seen: dict[str, object] = {}

    def fake_runner(atoms_arg, **kwargs):
        seen["n_atoms"] = len(atoms_arg)
        seen.update(kwargs)
        return np.ones(kwargs["grid_shape"], dtype=np.float32), None

    monkeypatch.setattr(charge_density_module, "_run_charge3net_backend", fake_runner)

    result = vpmdk.predict_charge_density(
        atoms,
        incar={"PREC": "N", "ENCUT": "400"},
        backend="ChargE3Net",
    )

    assert isinstance(result, vpmdk.ChargeDensityResult)
    assert result.backend == "CHARGE3NET"
    assert result.grid_shape == (108, 108, 84)
    assert result.density.shape == (108, 108, 84)
    assert seen["grid_shape"] == (108, 108, 84)
    assert seen["n_atoms"] == len(atoms)


def test_public_predict_charge_density_uses_deepdft_backend_runner(
    monkeypatch: pytest.MonkeyPatch,
):
    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.75, 0.0]],
        cell=np.eye(3),
        pbc=True,
    )
    seen: dict[str, object] = {}

    def fake_runner(atoms_arg, **kwargs):
        seen["n_atoms"] = len(atoms_arg)
        seen.update(kwargs)
        return np.ones(kwargs["grid_shape"], dtype=np.float32), None

    monkeypatch.setattr(charge_density_module, "_run_deepdft_backend", fake_runner)

    result = vpmdk.predict_charge_density(
        atoms,
        grid_shape=(4, 4, 4),
        backend="DeepDFT",
    )

    assert isinstance(result, vpmdk.ChargeDensityResult)
    assert result.backend == "DEEPDFT"
    assert result.grid_shape == (4, 4, 4)
    assert result.density.shape == (4, 4, 4)
    assert result.spin_density is None
    assert seen["grid_shape"] == (4, 4, 4)
    assert seen["n_atoms"] == len(atoms)


def test_public_predict_charge_density_uses_deepcdp_backend_runner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.75, 0.0]],
        cell=np.eye(3),
        pbc=True,
    )
    seen: dict[str, object] = {}

    def fake_runner(atoms_arg, **kwargs):
        seen["n_atoms"] = len(atoms_arg)
        seen.update(kwargs)
        return np.ones(kwargs["grid_shape"], dtype=np.float32), None, {
            "species": ["H"], "rcut": 5.0, "nmax": 4, "lmax": 4,
            "sigma": 0.5, "periodic": True, "activation": "relu", "weighting": None, "density_unit": "e/bohr3",
        }

    monkeypatch.setattr(charge_density_module, "_run_deepcdp_backend", fake_runner)
    checkpoint = tmp_path / "weights.pt"
    checkpoint.touch()

    result = vpmdk.predict_charge_density(
        atoms,
        grid_shape=(4, 4, 4),
        backend="DeepCDP",
        model_path=str(checkpoint),
        density_unit="e/bohr3",
    )

    assert isinstance(result, vpmdk.ChargeDensityResult)
    assert result.backend == "DEEPCDP"
    assert result.grid_shape == (4, 4, 4)
    assert result.density.shape == (4, 4, 4)
    assert result.spin_density is None
    assert seen["grid_shape"] == (4, 4, 4)
    assert seen["n_atoms"] == len(atoms)
    assert seen["density_unit"] == "e/bohr3"
    assert result.metadata["model_config"]["density_unit"] == "e/bohr3"


def test_charge3net_backend_allows_missing_source_dir_and_omits_device_flag_when_unspecified(
    monkeypatch: pytest.MonkeyPatch,
):
    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.75, 0.0]],
        cell=np.eye(3),
        pbc=True,
    )
    seen: dict[str, object] = {}

    monkeypatch.setattr(
        charge_density_module,
        "_resolve_charge_source_dir",
        lambda source_dir, backend=None: None,
    )
    monkeypatch.setattr(
        charge_density_module,
        "_resolve_charge_model_path",
        lambda model_path, source_dir, backend=None: "/tmp/charge3net/models/model.pt",
    )
    monkeypatch.setattr(
        charge_density_module,
        "_resolve_charge_python",
        lambda python_executable, backend=None: "/tmp/charge-env/bin/python",
    )
    monkeypatch.setattr(
        charge_density_module.np,
        "load",
        lambda path: _FakeLoadedDensity(np.ones((2, 2, 2), dtype=np.float32)),
    )
    monkeypatch.setattr(
        charge_density_module,
        "_root",
        lambda: SimpleNamespace(_resolve_device=lambda value: (_ for _ in ()).throw(AssertionError())),
    )

    def fake_run(command, **kwargs):
        seen["command"] = list(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(charge_density_module.subprocess, "run", fake_run)

    density, spin_density = charge_density_module._run_charge3net_backend(atoms, grid_shape=(2, 2, 2))

    assert density.shape == (2, 2, 2)
    assert spin_density is None
    assert "--device" not in seen["command"]
    assert "--source-dir" not in seen["command"]
    assert "--cutoff" not in seen["command"]


def test_charge3net_runner_auto_device_prefers_cuda_when_available():
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))

    assert charge3net_runner_module._resolve_device_argument(None, fake_torch) == "cuda"
    assert charge3net_runner_module._resolve_device_argument("cpu", fake_torch) == "cpu"


def test_charge3net_backend_passes_explicit_model_config_flags(
    monkeypatch: pytest.MonkeyPatch,
):
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=np.eye(3), pbc=True)
    seen: dict[str, object] = {}

    monkeypatch.setattr(
        charge_density_module,
        "_resolve_charge_source_dir",
        lambda source_dir, backend=None: "/tmp/charge3net",
    )
    monkeypatch.setattr(
        charge_density_module,
        "_resolve_charge_model_path",
        lambda model_path, source_dir, backend=None: "/tmp/charge3net/models/model.pt",
    )
    monkeypatch.setattr(
        charge_density_module,
        "_resolve_charge_python",
        lambda python_executable, backend=None: "/tmp/charge-env/bin/python",
    )
    monkeypatch.setattr(
        charge_density_module.np,
        "load",
        lambda path: _FakeLoadedDensity(np.ones((2, 2, 2), dtype=np.float32)),
    )

    def fake_run(command, **kwargs):
        seen["command"] = list(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(charge_density_module.subprocess, "run", fake_run)

    charge_density_module._run_charge3net_backend(
        atoms,
        grid_shape=(2, 2, 2),
        num_interactions=4,
        num_neighbors=12.5,
        mul=384,
        lmax=5,
        basis="bessel",
        num_basis=16,
        spin=True,
    )

    command = seen["command"]
    assert "--cutoff" not in command
    assert "--num-interactions" in command
    assert "--num-neighbors" in command
    assert "--mul" in command
    assert "--lmax" in command
    assert "--basis" in command
    assert "--num-basis" in command
    assert "--spin" in command


@pytest.mark.parametrize("raw_value", ["0", "-2", "0.5", "1.5"])
def test_charge_density_options_reject_non_positive_max_probes_per_batch(raw_value: str):
    with pytest.raises(ValueError, match="CHARGE_MAX_PROBES_PER_BATCH"):
        charge_density_module._charge_density_options_from_bcar(
            {"CHARGE_MAX_PROBES_PER_BATCH": raw_value}
        )


def test_charge_density_options_parse_model_config_overrides():
    options = charge_density_module._charge_density_options_from_bcar(
        {
            "CHARGE_NUM_INTERACTIONS": "4",
            "CHARGE_NUM_NEIGHBORS": "12.5",
            "CHARGE_MUL": "384",
            "CHARGE_LMAX": "5",
            "CHARGE_BASIS": "bessel",
            "CHARGE_NUM_BASIS": "16",
            "CHARGE_SPIN": "1",
        }
    )

    assert options["num_interactions"] == 4
    assert options["num_neighbors"] == 12.5
    assert options["mul"] == 384
    assert options["lmax"] == 5
    assert options["basis"] == "bessel"
    assert options["num_basis"] == 16
    assert options["spin"] is True


@pytest.mark.parametrize(
    ("tag_name", "raw_value"),
    [
        ("CHARGE_NUM_INTERACTIONS", "3.9"),
        ("CHARGE_MUL", "384.2"),
        ("CHARGE_LMAX", "4.7"),
        ("CHARGE_NUM_BASIS", "16.5"),
    ],
)
def test_charge_density_options_reject_fractional_integer_model_config_values(
    tag_name: str,
    raw_value: str,
):
    with pytest.raises(ValueError, match=tag_name):
        charge_density_module._charge_density_options_from_bcar({tag_name: raw_value})


@pytest.mark.parametrize("raw_value", [0, -2, 0.5, 1.5])
def test_public_predict_charge_density_rejects_invalid_max_probes_per_batch(raw_value: object):
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=np.eye(3), pbc=True)

    with pytest.raises(ValueError, match="CHARGE_MAX_PROBES_PER_BATCH"):
        vpmdk.predict_charge_density(
            atoms,
            grid_shape=(2, 2, 2),
            max_probes_per_batch=raw_value,
        )


def test_public_predict_charge_density_metadata_uses_resolved_model_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=np.eye(3), pbc=True)
    source_dir = tmp_path / "charge_src"
    model_path = source_dir / "models" / "charge3net_mp.pt"
    model_path.parent.mkdir(parents=True)
    model_path.write_text("checkpoint")

    monkeypatch.setattr(
        charge_density_module,
        "_run_charge3net_backend",
        lambda atoms_arg, **kwargs: (
            np.ones((2, 2, 2), dtype=np.float32),
            None,
        ),
    )

    result = vpmdk.predict_charge_density(
        atoms,
        grid_shape=(2, 2, 2),
        source_dir=str(source_dir),
    )

    assert result.metadata["model_path"] == str(model_path)
    assert result.metadata["source_dir"] == str(source_dir)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"num_interactions": 3.9}, "num_interactions"),
        ({"mul": 384.2}, "mul"),
        ({"lmax": 4.7}, "lmax"),
        ({"num_basis": 16.5}, "num_basis"),
    ],
)
def test_public_predict_charge_density_rejects_fractional_integer_model_config_values(
    kwargs: dict[str, object],
    message: str,
):
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=np.eye(3), pbc=True)

    with pytest.raises(ValueError, match=message):
        vpmdk.predict_charge_density(
            atoms,
            grid_shape=(2, 2, 2),
            **kwargs,
        )


def test_charge3net_runner_split_probe_output_handles_spin_channels():
    predictions = [
        SimpleNamespace(
            detach=lambda: SimpleNamespace(
                cpu=lambda: SimpleNamespace(
                    numpy=lambda: np.array(
                        [
                            [1.0, 0.25],
                            [0.5, -0.5],
                        ],
                        dtype=np.float32,
                    )
                )
            )
        )
    ]

    density, spin_density = charge3net_runner_module._split_probe_output(predictions, spin=True)

    assert np.allclose(density, np.array([1.25, 0.0], dtype=np.float32))
    assert np.allclose(spin_density, np.array([0.75, 1.0], dtype=np.float32))


def test_charge3net_runner_load_checkpoint_falls_back_without_weights_only():
    calls: list[dict[str, object]] = []

    class FakeTorch:
        @staticmethod
        def load(path, map_location=None, **kwargs):
            calls.append({"path": path, "map_location": map_location, "kwargs": dict(kwargs)})
            if "weights_only" in kwargs:
                raise TypeError("unexpected keyword argument 'weights_only'")
            return {"model": {}}

    checkpoint = charge3net_runner_module._torch_load_checkpoint(
        FakeTorch,
        "/tmp/model.pt",
        map_location="cpu",
    )

    assert checkpoint == {"model": {}}
    assert calls == [
        {
            "path": "/tmp/model.pt",
            "map_location": "cpu",
            "kwargs": {"weights_only": False},
        },
        {
            "path": "/tmp/model.pt",
            "map_location": "cpu",
            "kwargs": {},
        },
    ]


def test_public_predict_charge_density_preserves_spin_density(monkeypatch: pytest.MonkeyPatch):
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=np.eye(3), pbc=True)

    monkeypatch.setattr(
        charge_density_module,
        "_run_charge3net_backend",
        lambda atoms_arg, **kwargs: (
            np.ones((2, 2, 2), dtype=np.float32),
            np.full((2, 2, 2), 0.5, dtype=np.float32),
        ),
    )

    result = vpmdk.predict_charge_density(atoms, grid_shape=(2, 2, 2), spin=True)

    assert result.spin_density is not None
    assert result.spin_density.shape == (2, 2, 2)
    assert result.metadata["model_config"]["spin_output"] is True


def test_charge3net_backend_passes_explicit_cutoff_override(
    monkeypatch: pytest.MonkeyPatch,
):
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=np.eye(3), pbc=True)
    seen: dict[str, object] = {}

    monkeypatch.setattr(
        charge_density_module,
        "_resolve_charge_source_dir",
        lambda source_dir, backend=None: None,
    )
    monkeypatch.setattr(
        charge_density_module,
        "_resolve_charge_model_path",
        lambda model_path, source_dir, backend=None: "/tmp/charge3net/models/model.pt",
    )
    monkeypatch.setattr(
        charge_density_module,
        "_resolve_charge_python",
        lambda python_executable, backend=None: "/tmp/charge-env/bin/python",
    )
    monkeypatch.setattr(
        charge_density_module.np,
        "load",
        lambda path: _FakeLoadedDensity(np.ones((2, 2, 2), dtype=np.float32)),
    )

    def fake_run(command, **kwargs):
        seen["command"] = list(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(charge_density_module.subprocess, "run", fake_run)

    charge_density_module._run_charge3net_backend(atoms, grid_shape=(2, 2, 2), cutoff=5.5)

    command = seen["command"]
    cutoff_index = command.index("--cutoff")
    assert command[cutoff_index + 1] == "5.5"


def test_deepdft_backend_passes_model_dir_and_probe_count(
    monkeypatch: pytest.MonkeyPatch,
):
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=np.eye(3), pbc=True)
    seen: dict[str, object] = {}

    monkeypatch.setattr(
        charge_density_module,
        "_resolve_charge_source_dir",
        lambda source_dir, backend=None: "/tmp/deepdft",
    )
    monkeypatch.setattr(
        charge_density_module,
        "_resolve_deepdft_model_dir",
        lambda model_path, source_dir: "/tmp/deepdft/model",
    )
    monkeypatch.setattr(
        charge_density_module,
        "_resolve_charge_python",
        lambda python_executable, backend=None: "/tmp/deepdft-env/bin/python",
    )
    monkeypatch.setattr(
        charge_density_module.np,
        "load",
        lambda path: _FakeLoadedDensity(np.ones((2, 2, 2), dtype=np.float32)),
    )

    def fake_run(command, **kwargs):
        seen["command"] = list(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(charge_density_module.subprocess, "run", fake_run)

    density, spin_density = charge_density_module._run_deepdft_backend(
        atoms,
        grid_shape=(2, 2, 2),
        device="cuda:0",
        max_probes_per_batch=4096,
    )

    assert density.shape == (2, 2, 2)
    assert spin_density is None
    command = seen["command"]
    assert command[:2] == [
        "/tmp/deepdft-env/bin/python",
        str(Path(charge_density_module.__file__).with_name("deepdft_runner.py")),
    ]
    assert "--model-dir" in command
    assert command[command.index("--model-dir") + 1] == "/tmp/deepdft/model"
    assert "--probe-count" in command
    assert command[command.index("--probe-count") + 1] == "4096"
    assert "--source-dir" in command
    assert command[command.index("--source-dir") + 1] == "/tmp/deepdft"
    assert "--device" in command
    assert command[command.index("--device") + 1] == "cuda:0"


def test_deepcdp_backend_passes_checkpoint_and_soap_overrides(
    monkeypatch: pytest.MonkeyPatch,
):
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=np.eye(3), pbc=True)
    seen: dict[str, object] = {}

    monkeypatch.setattr(
        charge_density_module,
        "_resolve_charge_source_dir",
        lambda source_dir, backend=None: "/tmp/deepcdp",
    )
    monkeypatch.setattr(
        charge_density_module,
        "_resolve_deepcdp_checkpoint_path",
        lambda model_path, source_dir: "/tmp/deepcdp/model.pt",
    )
    monkeypatch.setattr(
        charge_density_module,
        "_resolve_charge_metadata_path",
        lambda metadata_path, model_path, backend=None: "/tmp/deepcdp/config.json",
    )
    monkeypatch.setattr(
        charge_density_module,
        "_resolve_charge_python",
        lambda python_executable, backend=None: "/tmp/deepcdp-env/bin/python",
    )
    monkeypatch.setattr(
        charge_density_module, "_load_metadata", lambda path: {"density_unit": "E/Bohr^3"},
    )

    def fake_run(command, **kwargs):
        seen["command"] = list(command)
        output = command[command.index("--output") + 1]
        np.savez(output, density=np.ones((2, 2, 2)), config=json.dumps({"density_unit": "e/bohr3"}))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(charge_density_module.subprocess, "run", fake_run)

    density, spin_density, config = charge_density_module._run_deepcdp_backend(
        atoms,
        grid_shape=(2, 2, 2),
        device="cuda:0",
        max_probes_per_batch=4096,
        charge_species=["O", "H"],
        soap_rcut=5.0,
        soap_nmax=4,
        soap_lmax=4,
        soap_sigma=0.5,
        soap_periodic=True,
        activation="relu",
        weighting={"function": "poly", "r0": 1.5, "c": 2, "m": 2},
    )

    assert density.shape == (2, 2, 2)
    assert spin_density is None
    assert config["density_unit"] == "e/bohr3"
    command = seen["command"]
    assert command[command.index("--density-unit") + 1] == "e/bohr3"
    assert command[:2] == [
        "/tmp/deepcdp-env/bin/python",
        str(Path(charge_density_module.__file__).with_name("deepcdp_runner.py")),
    ]
    assert "--model-path" in command
    assert command[command.index("--model-path") + 1] == "/tmp/deepcdp/model.pt"
    assert "--metadata-path" in command
    assert command[command.index("--metadata-path") + 1] == "/tmp/deepcdp/config.json"
    assert "--source-dir" in command
    assert command[command.index("--source-dir") + 1] == "/tmp/deepcdp"
    assert "--species" in command
    assert command[command.index("--species") + 1] == "O,H"
    assert "--soap-rcut" in command
    assert command[command.index("--soap-rcut") + 1] == "5.0"
    assert "--soap-nmax" in command
    assert command[command.index("--soap-nmax") + 1] == "4"
    assert "--soap-lmax" in command
    assert command[command.index("--soap-lmax") + 1] == "4"
    assert "--soap-sigma" in command
    assert command[command.index("--soap-sigma") + 1] == "0.5"
    assert "--soap-periodic" in command
    assert command[command.index("--soap-periodic") + 1] == "1"
    assert "--activation" in command
    assert command[command.index("--activation") + 1] == "relu"
    assert "--weighting-function" in command
    assert command[command.index("--weighting-function") + 1] == "poly"
    assert "--weighting-r0" in command
    assert command[command.index("--weighting-r0") + 1] == "1.5"
    assert "--weighting-c" in command
    assert command[command.index("--weighting-c") + 1] == "2"
    assert "--weighting-m" in command
    assert command[command.index("--weighting-m") + 1] == "2"


def test_charge3net_runner_safe_globals_is_compatible_with_older_torch():
    fake_torch = SimpleNamespace()

    charge3net_runner_module._ensure_torch_safe_globals(fake_torch)

    fake_serialization = SimpleNamespace()
    fake_torch_with_serialization = SimpleNamespace(serialization=fake_serialization)
    charge3net_runner_module._ensure_torch_safe_globals(fake_torch_with_serialization)

    seen: dict[str, object] = {}
    fake_torch_modern = SimpleNamespace(
        serialization=SimpleNamespace(
            add_safe_globals=lambda values: seen.setdefault("values", list(values))
        )
    )

    charge3net_runner_module._ensure_torch_safe_globals(fake_torch_modern)

    assert seen["values"] == [slice]


def test_charge_density_options_supports_charge_mlp_alias():
    options = charge_density_module._charge_density_options_from_bcar(
        {
            "CHARGE_MLP": "DeepDFT",
            "CHARGE_MODEL": "/tmp/deepdft/model",
            "CHARGE_MAX_PROBES_PER_BATCH": "4096",
        }
    )

    assert options["backend"] == "DeepDFT"
    assert options["model_path"] == "/tmp/deepdft/model"
    assert options["max_probes_per_batch"] == 4096


def test_charge_density_options_parse_deepcdp_overrides():
    options = charge_density_module._charge_density_options_from_bcar(
        {
            "CHARGE_MLP": "DeepCDP",
            "CHARGE_MODEL": "/tmp/deepcdp/model.pt",
            "CHARGE_DEEPCDP_METADATA": "/tmp/deepcdp/config.json",
            "CHARGE_DEEPCDP_SPECIES": "O,H",
            "CHARGE_DEEPCDP_RCUT": "5.0",
            "CHARGE_DEEPCDP_NMAX": "4",
            "CHARGE_DEEPCDP_LMAX": "4",
            "CHARGE_DEEPCDP_SIGMA": "0.5",
            "CHARGE_DEEPCDP_PERIODIC": "1",
            "CHARGE_DEEPCDP_ACTIVATION": "relu",
            "CHARGE_DEEPCDP_WEIGHTING_FUNCTION": "poly",
            "CHARGE_DEEPCDP_WEIGHTING_R0": "1.5",
            "CHARGE_DEEPCDP_WEIGHTING_C": "2",
            "CHARGE_DEEPCDP_WEIGHTING_M": "2",
        }
    )

    assert options["backend"] == "DeepCDP"
    assert options["model_path"] == "/tmp/deepcdp/model.pt"
    assert options["metadata_path"] == "/tmp/deepcdp/config.json"
    assert options["charge_species"] == ["O", "H"]
    assert options["soap_rcut"] == 5.0
    assert options["soap_nmax"] == 4
    assert options["soap_lmax"] == 4
    assert options["soap_sigma"] == 0.5
    assert options["soap_periodic"] is True
    assert options["activation"] == "relu"
    assert options["weighting"] == {
        "function": "poly",
        "r0": 1.5,
        "c": 2.0,
        "m": 2.0,
    }


def test_resolve_deepdft_model_dir_accepts_best_model_checkpoint_path(tmp_path: Path):
    checkpoint = tmp_path / "best_model.pth"
    checkpoint.write_text("placeholder")

    resolved = charge_density_module._resolve_deepdft_model_dir(str(checkpoint), None)

    assert resolved == str(tmp_path)


def test_resolve_deepcdp_checkpoint_path_accepts_directory_with_single_checkpoint(tmp_path: Path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_text("placeholder")

    resolved = charge_density_module._resolve_deepcdp_checkpoint_path(str(tmp_path), None)

    assert resolved == str(checkpoint)


def test_charge3net_runner_loads_checkout_modules_without_importing_data_init(
    tmp_path: Path,
):
    checkout = tmp_path / "charge3net_checkout"
    package_root = checkout / "src" / "charge3net"
    models_dir = package_root / "models"
    data_dir = package_root / "data"
    models_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)

    (checkout / "src" / "__init__.py").write_text("")
    (package_root / "__init__.py").write_text("")
    (models_dir / "__init__.py").write_text("")
    (data_dir / "__init__.py").write_text("raise RuntimeError('training-only dependency import')")
    (models_dir / "e3.py").write_text("class E3DensityModel:\n    pass\n")
    (data_dir / "graph_construction.py").write_text("class KdTreeGraphConstructor:\n    pass\n")
    (data_dir / "collate.py").write_text(
        "def collate_list_of_dicts(*args, **kwargs):\n    return args, kwargs\n"
    )

    original_modules = {
        name: sys.modules.get(name)
        for name in (
            "src",
            "src.charge3net",
            "src.charge3net.models",
            "src.charge3net.models.e3",
            "src.charge3net.data",
            "src.charge3net.data.graph_construction",
            "src.charge3net.data.collate",
        )
    }
    try:
        E3DensityModel, KdTreeGraphConstructor, collate_list_of_dicts = (
            charge3net_runner_module._load_charge3net_modules(str(checkout))
        )
    finally:
        for name, module in original_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module

    assert E3DensityModel.__name__ == "E3DensityModel"
    assert KdTreeGraphConstructor.__name__ == "KdTreeGraphConstructor"
    assert callable(collate_list_of_dicts)


def test_charge3net_runner_loads_installed_modules_without_importing_data_init(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    package_root = tmp_path / "site-packages" / "charge3net"
    models_dir = package_root / "models"
    data_dir = package_root / "data"
    models_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)

    (package_root / "__init__.py").write_text("")
    (models_dir / "__init__.py").write_text("")
    (data_dir / "__init__.py").write_text("raise RuntimeError('training-only dependency import')")
    (data_dir / "layer.py").write_text("SENTINEL = 7\n")
    (models_dir / "e3.py").write_text(
        "from src.charge3net.data.layer import SENTINEL\n"
        "class E3DensityModel:\n"
        "    sentinel = SENTINEL\n"
    )
    (data_dir / "graph_construction.py").write_text("class KdTreeGraphConstructor:\n    pass\n")
    (data_dir / "collate.py").write_text(
        "def collate_list_of_dicts(*args, **kwargs):\n    return args, kwargs\n"
    )

    monkeypatch.setattr(
        charge3net_runner_module.importlib.util,
        "find_spec",
        lambda name: (
            SimpleNamespace(submodule_search_locations=[str(package_root)])
            if name == "charge3net"
            else None
        ),
    )

    original_modules = {
        name: sys.modules.get(name)
        for name in (
            "src",
            "src.charge3net",
            "src.charge3net.models",
            "src.charge3net.data",
            "src.charge3net.data.layer",
            "charge3net",
            "charge3net.models",
            "charge3net.models.e3",
            "charge3net.data",
            "charge3net.data.graph_construction",
            "charge3net.data.collate",
        )
    }
    try:
        E3DensityModel, KdTreeGraphConstructor, collate_list_of_dicts = (
            charge3net_runner_module._load_charge3net_modules(None)
        )
    finally:
        for name, module in original_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module

    assert E3DensityModel.__name__ == "E3DensityModel"
    assert E3DensityModel.sentinel == 7
    assert KdTreeGraphConstructor.__name__ == "KdTreeGraphConstructor"
    assert callable(collate_list_of_dicts)


def test_charge3net_runner_coalesces_empty_atom_edges():
    edges, displacements, count = charge3net_runner_module._coalesce_edge_groups(
        [],
        [],
    )

    assert edges.shape == (0, 2)
    assert displacements.shape == (0, 3)
    assert count == 0


def test_charge3net_runner_resolves_model_config_from_checkpoint_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        charge3net_runner_module,
        "_infer_model_config_from_state_dict",
        lambda state_dict, model_cls: {"lmax": 6, "spin": False},
    )
    checkpoint = {
        "model": {"dummy": np.zeros((1,))},
        "hyper_parameters": {
            "num_interactions": "4",
            "num_neighbors": "18",
            "basis": "gaussian",
            "num_basis": "14",
        },
        "config": {"model": {"mul": "320", "lmax": "5"}},
    }

    config = charge3net_runner_module._resolve_model_config(
        checkpoint,
        explicit_config={"basis": "bessel", "mul": 448, "cutoff": 5.5},
        model_cls=object,
    )

    assert config == {
        "num_interactions": 4,
        "num_neighbors": 18.0,
        "basis": "bessel",
        "num_basis": 14,
        "mul": 448,
        "lmax": 5,
        "cutoff": 5.5,
        "spin": False,
    }


def test_charge3net_runner_uses_inferred_config_for_metadata_free_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
):
    checkpoint = {
        "model": {"dummy": np.zeros((1,))},
    }

    monkeypatch.setattr(
        charge3net_runner_module,
        "_infer_model_config_from_state_dict",
        lambda state_dict, model_cls: {
            "num_interactions": 2,
            "mul": 192,
            "lmax": 3,
            "num_basis": 12,
            "spin": False,
        },
    )

    config = charge3net_runner_module._resolve_model_config(
        checkpoint,
        explicit_config={"cutoff": 5.5},
        model_cls=object,
    )

    assert config == {
        "num_interactions": 2,
        "num_neighbors": 20.0,
        "mul": 192,
        "lmax": 3,
        "cutoff": 5.5,
        "basis": "gaussian",
        "num_basis": 12,
        "spin": False,
    }


def test_charge3net_runner_falls_back_to_defaults_when_inference_finds_nothing(
    monkeypatch: pytest.MonkeyPatch,
):
    checkpoint = {
        "model": {"dummy": np.zeros((1,))},
    }

    monkeypatch.setattr(
        charge3net_runner_module,
        "_infer_model_config_from_state_dict",
        lambda state_dict, model_cls: {},
    )

    config = charge3net_runner_module._resolve_model_config(
        checkpoint,
        explicit_config={"cutoff": 5.5},
        model_cls=object,
    )

    assert config == {
        "num_interactions": 3,
        "num_neighbors": 20.0,
        "mul": 500,
        "lmax": 4,
        "cutoff": 5.5,
        "basis": "gaussian",
        "num_basis": 20,
        "spin": False,
    }


def test_unconfigured_charge_backend_is_an_input_error(
    monkeypatch: pytest.MonkeyPatch,
):
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=np.eye(3), pbc=True)

    monkeypatch.setattr(
        charge_density_module,
        "_resolve_charge_source_dir",
        lambda source_dir, backend=None: None,
    )

    monkeypatch.setattr(
        charge_density_module,
        "_resolve_charge_model_path",
        lambda model_path, source_dir, backend=None: None,
    )
    with pytest.raises(vpmdk.WorkdirInputError, match="checkpoint not found"):
        charge_density_module._run_charge3net_backend(atoms, grid_shape=(2, 2, 2))

    monkeypatch.setattr(
        charge_density_module,
        "_resolve_deepdft_model_dir",
        lambda model_path, source_dir: None,
    )
    with pytest.raises(vpmdk.WorkdirInputError, match="model directory not found"):
        charge_density_module._run_deepdft_backend(atoms, grid_shape=(2, 2, 2))

    with pytest.raises(vpmdk.WorkdirInputError, match="checkpoint not found"):
        charge_density_module._run_deepcdp_backend(atoms, grid_shape=(2, 2, 2))


def test_missing_charge_python_interpreter_is_an_input_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=np.eye(3), pbc=True)

    monkeypatch.setattr(
        charge_density_module,
        "_resolve_charge_source_dir",
        lambda source_dir, backend=None: None,
    )
    monkeypatch.setattr(
        charge_density_module,
        "_resolve_charge_model_path",
        lambda model_path, source_dir, backend=None: str(tmp_path / "model.pt"),
    )
    missing_python = tmp_path / "missing-bin" / "python"
    monkeypatch.setattr(
        charge_density_module,
        "_resolve_charge_python",
        lambda python_executable, backend=None: str(missing_python),
    )

    with pytest.raises(vpmdk.WorkdirInputError, match="interpreter not found"):
        charge_density_module._run_charge3net_backend(atoms, grid_shape=(2, 2, 2))


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("wrapper", [None, "state_dict", "model_state_dict"])
def test_deepcdp_checkpoint_loads_training_metadata(legacy, wrapper):
    parameters = {"0.weight": np.ones((1, 2))}
    checkpoint = parameters if wrapper is None else {
        wrapper: parameters, "args": SimpleNamespace(seed=42),
    }
    calls = []

    def load(path, *, map_location, **kwargs):
        assert path == Path("model.pt")
        assert map_location == "cpu"
        calls.append(kwargs)
        if legacy and "weights_only" in kwargs:
            raise TypeError("unexpected keyword argument 'weights_only'")
        if not legacy:
            assert kwargs == {"weights_only": False}
        return checkpoint

    loaded = deepcdp_runner_module._torch_load_checkpoint(
        SimpleNamespace(load=load), Path("model.pt"), map_location="cpu",
    )
    assert deepcdp_runner_module._extract_state_dict(loaded) is parameters
    assert calls == ([{"weights_only": False}, {}] if legacy else [{"weights_only": False}])


def test_deepcdp_checkpoint_does_not_retry_corrupt_file():
    calls = []

    def load(*args, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("corrupt checkpoint")

    with pytest.raises(RuntimeError, match="corrupt checkpoint"):
        deepcdp_runner_module._torch_load_checkpoint(
            SimpleNamespace(load=load), Path("model.pt"), map_location="cpu",
        )
    assert len(calls) == 1


_DEEPCDP_TEST_METADATA = {
    "density_unit": "e/bohr3", "sigma": 1.0, "species": ["Si"],
    "rcut": 10, "nmax": 5, "lmax": 5, "activation": "relu",
}


@pytest.mark.parametrize(("missing", "error"), [
    ("checkpoint", "checkpoint not found"),
    ("density_unit", "CHARGE_DEEPCDP_DENSITY_UNIT"),
    ("sigma", "CHARGE_DEEPCDP_SIGMA"),
    ("species", "CHARGE_DEEPCDP_SPECIES"),
    ("rcut", "SOAP configuration for rcut"),
    ("nmax", "SOAP configuration for nmax"),
    ("lmax", "SOAP configuration for lmax"),
    ("activation", "CHARGE_DEEPCDP_ACTIVATION"),
])
def test_deepcdp_rejects_missing_training_settings_before_calculation(
    tmp_path, prepare_inputs, monkeypatch, missing, error,
):
    metadata = dict(_DEEPCDP_TEST_METADATA)
    bcar = {"WRITE_CHGCAR": "1", "CHARGE_MLP": "DeepCDP"}
    if missing == "checkpoint":
        monkeypatch.delenv("VPMDK_DEEPCDP_MODEL", raising=False)
        monkeypatch.delenv("VPMDK_CHARGE_MODEL", raising=False)
    else:
        (tmp_path / "weights.pt").touch()
        bcar["CHARGE_MODEL"] = "weights.pt"
        del metadata[missing]
    (tmp_path / "config.json").write_text(json.dumps(metadata))
    (tmp_path / "OUTCAR").write_text("previous")
    prepare_inputs(
        tmp_path, incar_overrides={"NSW": "0", "ENCUT": "400"},
        extra_bcar=bcar,
    )
    monkeypatch.setattr(vpmdk, "_build_calculator_from_tags", lambda *a, **kw: pytest.fail("force calculator started"))
    with pytest.raises(vpmdk.WorkdirInputError, match=error):
        vpmdk.run_workdir(str(tmp_path))
    assert (tmp_path / "OUTCAR").read_text() == "previous"


def test_deepcdp_preflight_reads_training_settings_from_checkpoint_directory(tmp_path):
    checkpoint = tmp_path / "weights.pt"
    checkpoint.touch()
    (tmp_path / "config.json").write_text(json.dumps(_DEEPCDP_TEST_METADATA))
    charge_density_module._preflight_deepcdp_options({
        "backend": "Deep_CDP", "model_path": str(checkpoint),
    }, Atoms("Si"))


@pytest.mark.parametrize(("unit", "convert"), [("e/bohr^3", True), ("e/ang3", False)])
def test_deepcdp_runner_converts_the_declared_unit(tmp_path, monkeypatch, unit, convert):
    from ase.units import Bohr

    runner = deepcdp_runner_module
    output = tmp_path / "density.npz"
    args = SimpleNamespace(
        input="unused", output=str(output), metadata_path=None, species="Si", soap_rcut=10,
        soap_nmax=5, soap_lmax=5, soap_sigma=1.0, soap_periodic=True, density_unit=unit,
        activation="relu", model_path="weights.pt", probe_count=8, device="cpu", source_dir=None,
    )
    monkeypatch.setattr(runner, "_parse_args", lambda: args)
    monkeypatch.setattr(runner, "_load_input", lambda _: (Atoms("Si", cell=np.eye(3)), (2, 2, 2)))
    monkeypatch.setattr(runner, "_predict_density", lambda *a, **kw: np.ones((2, 2, 2)))
    assert runner.main() == 0
    with np.load(output) as payload:
        assert payload["density"] == pytest.approx(np.full((2, 2, 2), 1 / Bohr**3 if convert else 1))
        assert json.loads(payload["config"].item())["density_unit"] == ("e/bohr3" if convert else "e/A3")


@pytest.mark.parametrize(("density", "warn"), [(4.0, False), (0.0, True), (float("nan"), True)])
def test_chgcar_reports_integral(tmp_path, capsys, density, warn):
    atoms = Atoms("Si", cell=np.diag([1.0, 2.0, 3.0]), pbc=True)
    vasp_compat.write_chgcar(tmp_path / "CHGCAR", atoms, np.full((2, 2, 2), density))
    output = capsys.readouterr().out
    assert f"integrated electron count = {density * 6:.8f}" in output
    assert ("Warning:" in output) is warn


def test_charge3net_runner_folds_periodic_coordinates_only(tmp_path, monkeypatch):
    runner = charge3net_runner_module
    cell = np.array([[4., 1., 0.], [0., 5., 1.], [1., 0., 6.]])
    frac = np.array([[1.25, 1.5, -0.25]])
    input_path = tmp_path / "density-input.npz"
    np.savez(
        input_path, numbers=[14], positions=frac @ cell, cell=cell,
        pbc=[True, False, True], grid_shape=[2, 2, 2],
    )
    model = SimpleNamespace(load_state_dict=lambda _: None, to=lambda _: None, eval=lambda: None)
    actual = []

    class GraphReady(Exception):
        pass

    def inspect_atoms(atoms):
        actual.append(atoms.get_scaled_positions(wrap=False))
        raise GraphReady

    monkeypatch.setattr(sys, "argv", [
        "charge3net_runner", "--input", str(input_path), "--output", str(tmp_path / "density.npz"),
        "--model-path", "weights.pt", "--device", "cpu",
    ])
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(device=str))
    monkeypatch.setattr(runner, "_ensure_torch_safe_globals", lambda _: None)
    monkeypatch.setattr(runner, "_torch_load_checkpoint", lambda *a, **kw: {})
    monkeypatch.setattr(runner, "_resolve_model_config", lambda *a, **kw: {})
    monkeypatch.setattr(runner, "_normalize_state_dict", lambda _: {})
    monkeypatch.setattr(runner, "_load_charge3net_modules", lambda _: (
        lambda **kw: model, lambda **kw: SimpleNamespace(atoms_to_graph=inspect_atoms), None,
    ))
    with pytest.raises(GraphReady):
        runner.main()
    assert actual[0] == pytest.approx(np.array([[0.25, 1.5, 0.75]]))
