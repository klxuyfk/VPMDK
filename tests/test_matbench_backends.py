"""Exercise the new adapters without importing optional force-field packages."""

import sys
import threading
from argparse import Namespace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, PropertyNotImplementedError, all_changes

import vpmdk
from vpmdk_core import server
from vpmdk_core.backends import matbench
from vpmdk_core.client import VPMDKClient, client_cli
from vpmdk_core.execution import _wrap_atoms_preserving_calculator_cache


@pytest.mark.parametrize(
    ("backend", "model", "tags", "expected_args", "expected_kwargs"),
    [
        ("HYFF", None, {}, ("mat-pro",), {"engine": "eager"}),
        ("HYFF", "mat-flash", {}, ("mat-flash",), {"engine": "eager"}),
        ("HYFF", "model.safetensors", {}, (), {"weights": "model.safetensors", "engine": "eager"}),
        ("MENA-LAM-6", "mena.pt", {}, ("mena.pt",), {"lot": "mp"}),
        ("MENA", "mena.pt", {"MENA_LOT": "mp_pbeU"}, ("mena.pt",), {"lot": "mp_pbeU"}),
        ("Möbius OAM", "model.pt", {}, ("model.pt",), {}),
        ("BAM-V2-Athena-OAM", "model.pt", {}, ("model.pt",), {"edge_chunk": 0}),
        ("BAM_V2", "model.pt", {"BAM_V2_EDGE_CHUNK": "4096"}, ("model.pt",), {"edge_chunk": 4096}),
        ("ILMLIP", None, {}, (), {}),
        ("ILMLIP", "OAM-XL-mpa", {}, ("OAM-XL-mpa",), {}),
        ("ILMLIP", "model.pt", {}, ("model.pt",), {}),
    ],
)
def test_matbench_calculator_arguments(
    tmp_path, monkeypatch, backend, model, tags, expected_args, expected_kwargs,
):
    monkeypatch.chdir(tmp_path)
    if model and Path(model).suffix:
        Path(model).touch()
    config = vpmdk.BackendConfig(mlp=backend, model=model, device="cpu", options=tags)
    result = Calculator()
    result.device = "cpu"
    result.engine = "cpp"
    monkeypatch.setattr(matbench, "_validate_mena_lot", lambda lot: None)

    def factory(*args, **kwargs):
        assert args == expected_args
        assert kwargs == {"device": "cpu", **expected_kwargs}
        return result

    def entrypoint(name):
        assert name == config.mlp
        return SimpleNamespace(from_checkpoint=factory) if name == "MENA" else factory

    monkeypatch.setattr(vpmdk, "_get_matbench_calculator", entrypoint)
    calculator = vpmdk.build_calculator(config)
    assert getattr(calculator, "calculator", calculator) is result


@pytest.mark.parametrize(
    ("backend", "model", "error", "message"),
    [
        ("MENA", None, ValueError, "MENA requires MODEL"),
        ("MOBIUS", None, ValueError, "MOBIUS requires MODEL"),
        ("BAM_V2", None, ValueError, "BAM_V2 requires MODEL"),
        ("BAM_V2", "weights.PKL", ValueError, "race_v2_torch.convert"),
        ("HYFF", "missing.safetensors", FileNotFoundError, "HYFF MODEL path not found"),
    ],
)
def test_matbench_model_errors_precede_optional_import(monkeypatch, backend, model, error, message):
    monkeypatch.setattr(vpmdk, "_get_matbench_calculator", lambda name: pytest.fail(name))
    with pytest.raises(error, match=message):
        vpmdk.build_calculator(vpmdk.BackendConfig(mlp=backend, model=model))


@pytest.mark.parametrize(("backend", "hint"), [
    ("HYFF", r"hyff\[ase\] from the pinned Git URL"),
    ("ILMLIP", r"ilmlip==1\.0\.0 from PyPI"),
])
def test_matbench_optional_import_reports_installation_hint(monkeypatch, backend, hint):
    _, name, package = matbench._CALCULATOR_ENTRYPOINTS[backend]
    monkeypatch.setitem(matbench._CALCULATOR_ENTRYPOINTS, backend, (
        "_vpmdk_missing_optional_package", name, package,
    ))
    monkeypatch.setattr(vpmdk, "_get_matbench_calculator", matbench._get_matbench_calculator)
    with pytest.raises(RuntimeError, match=hint):
        vpmdk.build_calculator(vpmdk.BackendConfig(mlp=backend))


@pytest.mark.parametrize(("alias", "backend"), [
    ("Mobius-OAM", "MOBIUS"), ("MOBIUS OAM", "MOBIUS"),
    ("Mo\N{COMBINING DIAERESIS}bius", "MOBIUS"),
    ("MENA_LAM_6", "MENA"), ("BAM_V2_ATHENA_OAM", "BAM_V2"),
    ("Bam-V2 Athena_OAM", "BAM_V2"),
])
def test_matbench_mlp_aliases(alias, backend):
    assert vpmdk.BackendConfig(mlp=alias).mlp == backend
    assert vpmdk._resolve_mlp_tag({"MLP": alias}) == backend
    assert server._canonical_mlp_identity(alias) == backend


@pytest.mark.parametrize("backend", [
    "ALIGNN", "BAM", "CHGNET", "MATGL", "M3GNET", "MACE", "MACE_SOYO", "PROPHET",
    "MATTERSIM", "EQNORM", "MATRIS", "ALPHANET", "HIENET", "NEQUIX", "SEVENNET",
    "FLASHTP", "ALLEGRO", "NEQUIP", "MATLANTIS", "ORB", "UPET", "EQUFLASH", "TACE",
    "EQUIFORMER_V3", "FAIRCHEM", "FAIRCHEM_V2", "ESEN", "FAIRCHEM_V1", "GRACE", "DEEPMD",
])
def test_legacy_mlp_names_are_preserved(backend):
    selection = f" {backend.lower()} "
    assert vpmdk.BackendConfig(mlp=selection).mlp == backend
    assert vpmdk._resolve_mlp_tag({"MLP": selection}) == backend


def test_mena_invalid_lot_fails_before_loading_checkpoint(tmp_path, prepare_inputs, monkeypatch, capsys):
    checkpoint = tmp_path / "weights.pt"
    checkpoint.touch()
    prepare_inputs(tmp_path, potential="MENA", extra_bcar={
        "MODEL": str(checkpoint), "MENA_LOT": "bad-lot",
    })

    def resolve(atoms, lot):
        assert len(atoms) == 0 and lot == "bad-lot"
        raise ValueError("Unknown level of theory 'bad-lot'")

    def load(*args, **kwargs):
        pytest.fail("loaded a checkpoint with an invalid MENA_LOT")

    monkeypatch.setitem(sys.modules, "lam4.calc.physics", SimpleNamespace(resolve_lot_and_u=resolve))
    monkeypatch.setattr(vpmdk, "_get_matbench_calculator", lambda name: SimpleNamespace(from_checkpoint=load))
    with pytest.raises(SystemExit) as exc:
        vpmdk.main(["--dir", str(tmp_path)])
    assert exc.value.code == 1
    assert "Invalid BCAR backend settings: Unknown level of theory" in capsys.readouterr().err
    assert not (tmp_path / "OUTCAR").exists()
    with pytest.raises(ValueError, match="Unknown level of theory"):
        server._load_backend_for_server(str(tmp_path), None)


@pytest.fixture(params=["HYFF", "MENA", "MOBIUS", "BAM_V2", "ILMLIP"])
def species_workdir(request, tmp_path, prepare_inputs, dummy_calculator_cls, monkeypatch):
    backend = request.param
    path = tmp_path / ("weights.safetensors" if backend == "HYFF" else "weights.pt")
    path.touch()
    prepare_inputs(
        tmp_path, potential=backend, incar_overrides={"IBRION": "-1", "NSW": "0"},
        extra_bcar={"MODEL": str(path), "DEVICE": "cpu"},
    )

    class StubCalculator(dummy_calculator_cls):
        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results["stress"] = np.zeros(6)

    calculator = StubCalculator()

    def resolve(atoms):
        assert atoms.pbc.all()
        return SimpleNamespace(name="selected_pbeU", domain="crystal"), 1

    # An upstream checkout without the early LOT resolver must still work.
    monkeypatch.setitem(sys.modules, "lam4.calc.physics", None)

    def install_metadata(state):
        number = 14 if state == "declared" else -1
        symbols = ["Si"] if state == "declared" else [["Si"]]

        def references(name, domain, periodic, numbers, charge, spin):
            assert (name, domain, periodic) == ("selected_pbeU", "crystal", True)
            if state == "malformed":
                return 0.0, 0.0, [-1.0]
            values = np.where(numbers == 14, -1.0, 0.0)
            return -1.0, 0.0, values

        if state != "missing":
            if backend == "HYFF":
                potential = SimpleNamespace(config={"model_config": {"max_z": number}})
                calculator._eager = SimpleNamespace(_potential=potential)
            elif backend == "MENA":
                calculator._resolve_lot_cached = resolve
                calculator._ref_energies_kcal = references
            elif backend == "MOBIUS":
                calculator.batch_builder = SimpleNamespace(elements=symbols)
            elif backend == "BAM_V2":
                calculator.model = SimpleNamespace(atomic_numbers=[number])
            else:
                calculator.model = SimpleNamespace(species=symbols)

        def build(*args, **kwargs):
            return calculator

        def entrypoint(name):
            assert name == backend
            return SimpleNamespace(from_checkpoint=build) if backend == "MENA" else build

        monkeypatch.setattr(vpmdk, "_get_matbench_calculator", entrypoint)
        return calculator

    return install_metadata


def test_matbench_species_preflight_is_input_error_for_cli_and_resident(tmp_path, species_workdir, capsys):
    calculator = species_workdir("declared")
    poscar = tmp_path / "POSCAR"
    poscar.write_text(poscar.read_text().replace("Si", "Po"))

    with pytest.raises(SystemExit) as exc:
        vpmdk.main(["--dir", str(tmp_path)])
    assert exc.value.code == 1
    assert "elements (Po)" in capsys.readouterr().err

    loaded, tags, base_dir = server._load_backend_for_server(str(tmp_path), None)
    socket_path = str(tmp_path / "server.sock")
    resident = server.VPMDKServer(socket_path, loaded, tags, backend_base_dir=base_dir)
    ready = threading.Event()
    thread = threading.Thread(target=resident.serve_forever, kwargs={"ready_callback": ready.set}, daemon=True)
    thread.start()
    assert ready.wait(5.0)
    try:
        args = Namespace(command="run", dir=str(tmp_path), socket=socket_path, timeout=5.0)
        assert client_cli(args) == 1
        assert "elements (Po)" in capsys.readouterr().err
    finally:
        VPMDKClient(socket_path).stop(timeout=5.0)
        thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert not (tmp_path / "OUTCAR").exists()
    assert calculator.called == 0


@pytest.mark.parametrize("state", ["missing", "malformed"])
def test_matbench_without_usable_species_metadata_runs_to_completion(tmp_path, species_workdir, state):
    calculator = species_workdir(state)
    vpmdk.main(["--dir", str(tmp_path)])
    assert calculator.called > 0
    assert (tmp_path / "OUTCAR").is_file()
    assert (tmp_path / "vasprun.xml").is_file()


@pytest.mark.parametrize(
    ("e0", "accepted"),
    [([-1.0, 0.0], False), ([0.0, 0.0], True), (None, True), ([-1.0], True)],
    ids=["partly-zero", "all-zero", "missing", "wrong-shape"],
)
def test_ilmlip_reference_energies_in_species_preflight(
    tmp_path, prepare_inputs, dummy_calculator_cls, monkeypatch, e0, accepted,
):
    class StubCalculator(dummy_calculator_cls):
        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results["stress"] = np.zeros(6)

    calculator = StubCalculator()
    calculator.model = SimpleNamespace(species=["Bi", "Am"])
    if e0 is not None:
        calculator.model.e0 = np.asarray(e0)
    monkeypatch.setattr(vpmdk, "_get_matbench_calculator", lambda name: lambda *args, **kwargs: calculator)
    prepare_inputs(tmp_path, potential="ILMLIP", incar_overrides={"IBRION": "-1", "NSW": "0"})
    poscar = tmp_path / "POSCAR"
    poscar.write_text(poscar.read_text().replace("Si", "Am"))

    if accepted:
        vpmdk.run_workdir(str(tmp_path))
        assert calculator.called > 0
        assert (tmp_path / "vasprun.xml").is_file()
    else:
        with pytest.raises(vpmdk.WorkdirInputError, match=r"elements \(Am\)"):
            vpmdk.run_workdir(str(tmp_path))
        assert calculator.called == 0
        assert not (tmp_path / "OUTCAR").exists()


@pytest.mark.parametrize(
    ("case", "named_checkpoint", "reads_checkpoint", "expected"),
    [
        ("default", "Default", True, ("Bi",)),
        ("named", "Named", True, ("Bi",)),
        ("absolute", None, True, ("Bi",)),
        ("unknown", None, False, ("Bi", "Am")),
        ("missing", "Missing", False, ("Bi", "Am")),
        ("reordered", "Reordered", True, ("Bi", "Am")),
    ],
)
def test_ilmlip_cpp_reads_reference_energies_from_checkpoint(
    tmp_path, monkeypatch, case, named_checkpoint, reads_checkpoint, expected,
):
    checkpoint = tmp_path / "weights.pt"
    checkpoint.touch()
    species = ["Bi", "Am"]
    calculator = SimpleNamespace(engine="cpp", device="cpu", model=SimpleNamespace(species=species))

    def load_calculator(model="default", *, device):
        assert device == "cpu"
        return calculator

    pretrained = ModuleType("ilmlip.pretrained")
    pretrained.canonical = Mock(return_value=named_checkpoint)
    pretrained.find = Mock(return_value=None if case == "missing" else checkpoint)
    ilmlip = ModuleType("ilmlip")
    ilmlip.pretrained = pretrained
    ilmlip.load_calculator = load_calculator
    torch = ModuleType("torch")
    torch.load = Mock(return_value={
        "species": species[::-1] if case == "reordered" else species,
        "model": {"atomic_energies": np.array([-1.0, 0.0])},
    })
    monkeypatch.setitem(sys.modules, "ilmlip", ilmlip)
    monkeypatch.setitem(sys.modules, "ilmlip.pretrained", pretrained)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(vpmdk, "_get_matbench_calculator", matbench._get_matbench_calculator)

    selector = {"default": None, "absolute": str(checkpoint)}.get(case, case)
    loaded = vpmdk.build_calculator(vpmdk.BackendConfig(mlp="ILMLIP", model=selector, device="cpu"))

    assert loaded._vpmdk_element_types == expected
    if case == "absolute":
        pretrained.canonical.assert_not_called()
    else:
        pretrained.canonical.assert_called_once_with(case)
    if named_checkpoint is None:
        pretrained.find.assert_not_called()
    else:
        pretrained.find.assert_called_once_with(named_checkpoint)
    if reads_checkpoint:
        torch.load.assert_called_once_with(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    else:
        torch.load.assert_not_called()


def test_ilmlip_torch_detaches_atomic_reference_energies(monkeypatch):
    atomic_energies = Mock()
    atomic_energies.detach.return_value.cpu.return_value = np.array([-1.0, 0.0])
    calculator = SimpleNamespace(
        engine="torch", device="cpu",
        model=SimpleNamespace(species=["Bi", "Am"], atomic_energies=atomic_energies),
    )
    monkeypatch.setattr(vpmdk, "_get_matbench_calculator", lambda name: lambda *, device: calculator)

    loaded = vpmdk.build_calculator(vpmdk.BackendConfig(mlp="ILMLIP", device="cpu"))

    assert loaded._vpmdk_element_types == ("Bi",)
    atomic_energies.detach.assert_called_once_with()
    atomic_energies.detach.return_value.cpu.assert_called_once_with()


@pytest.mark.parametrize("has_volume", [False, True])
def test_mobius_batches_properties_and_preserves_upstream_values(has_volume):
    class Mobius(Calculator):
        implemented_properties = ["energy", "free_energy", "forces", "stress"]

        def __init__(self):
            super().__init__()
            self.evaluations = []

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.evaluations.append(tuple(properties))
            positions = atoms.get_positions(wrap=True)
            energy = float(np.square(positions).sum())
            values = {"energy": energy, "free_energy": energy, "forces": -2 * positions}
            if atoms.cell.volume > 0:
                values["stress"] = np.arange(6, dtype=float) / atoms.cell.volume
            self.results = {name: values[name] for name in properties}

    upstream = Mobius()
    atoms = Atoms("Si2", positions=[[0, 0, 0], [1, 1, 1]])
    if has_volume:
        atoms.cell = [4, 4, 4]
        atoms.pbc = True
        atoms.positions[1, 0] += 4
    atoms.calc = matbench._MobiusCalculator(upstream)
    reference = atoms.copy()
    reference.calc = Mobius()
    for shift in (0, 0.125):
        atoms.positions[1, 0] += shift
        reference.positions[:] = atoms.positions
        assert atoms.get_potential_energy() == reference.get_potential_energy()
        np.testing.assert_array_equal(atoms.get_forces(), reference.get_forces())
        if has_volume:
            np.testing.assert_array_equal(atoms.get_stress(), reference.get_stress())
        else:
            with pytest.raises(PropertyNotImplementedError):
                atoms.get_stress()
    requested = ("energy", "forces", "stress") if has_volume else ("energy", "forces")
    # For zero volume, explicitly asking for absent stress must not add a model evaluation.
    assert upstream.evaluations == [requested, requested]
    if has_volume:
        _wrap_atoms_preserving_calculator_cache(atoms)
        reference.positions[:] = atoms.positions
        assert 0 <= atoms.positions[1, 0] < 4
        assert atoms.get_potential_energy() == reference.get_potential_energy()
        np.testing.assert_array_equal(atoms.get_forces(), reference.get_forces())
        np.testing.assert_array_equal(atoms.get_stress(), reference.get_stress())
        assert upstream.evaluations == [requested, requested]


@pytest.mark.parametrize("value", ["-1", "invalid"])
def test_bam_v2_rejects_invalid_edge_chunk(tmp_path, monkeypatch, value):
    model = tmp_path / "weights.pt"
    model.touch()
    monkeypatch.setattr(vpmdk, "_get_matbench_calculator", lambda name: pytest.fail(name))
    with pytest.raises(ValueError, match="BAM_V2_EDGE_CHUNK"):
        vpmdk.build_calculator(vpmdk.BackendConfig(
            mlp="BAM_V2", model=str(model), options={"BAM_V2_EDGE_CHUNK": value},
        ))


@pytest.mark.parametrize(
    ("requested", "actual", "message"),
    [
        ("cuda:1", "cpu", "requested DEVICE=cuda:1, running with engine=cpp, device=cpu"),
        ("gpu", SimpleNamespace(platform="gpu", id=0), "selected engine=jax, device=cuda"),
    ],
)
def test_ilmlip_reports_selected_engine_and_device(monkeypatch, capsys, requested, actual, message):
    result = SimpleNamespace(device=actual, engine="cpp" if actual == "cpu" else "jax")

    def load(*, device):
        assert device == requested
        return result

    monkeypatch.setattr(vpmdk, "_get_matbench_calculator", lambda name: load)
    assert vpmdk.build_calculator(vpmdk.BackendConfig(mlp="ILMLIP", device=requested)) is result
    assert message in capsys.readouterr().out


@pytest.mark.parametrize(
    ("backend", "alias", "tag", "default", "other"),
    [
        ("MENA", "MENA-LAM-6", "MENA_LOT", "mp", "matpes_r2scan"),
        ("BAM_V2", "BAM-V2", "BAM_V2_EDGE_CHUNK", "0", "4096"),
    ],
)
def test_matbench_backend_tags_in_bcar_and_resident_requests(
    tmp_path, capsys, backend, alias, tag, default, other,
):
    bcar = tmp_path / "BCAR"
    bcar.write_text(f"mlp={alias}\n{tag.lower()}={default}\n")
    tags = vpmdk.parse_key_value_file(bcar)
    assert tags[tag] == default
    assert vpmdk._resolve_mlp_tag(tags) == backend
    assert tag not in capsys.readouterr().out
    resident = server.backend_identity({"MLP": backend, "DEVICE": "cpu"}, base_dir=str(tmp_path))
    server.validate_request_backend(resident, tags, request_base_dir=str(tmp_path))
    with pytest.raises(server.BackendConfigurationMismatch, match=tag):
        server.validate_request_backend(resident, {**tags, tag: other}, request_base_dir=str(tmp_path))


def test_ilmlip_resident_detects_the_selected_jax_device(tmp_path):
    calculator = SimpleNamespace(device=SimpleNamespace(platform="cpu", id=0))
    resident = server.VPMDKServer(
        str(tmp_path / "server.sock"), calculator, {"MLP": "ILMLIP"}, backend_base_dir=str(tmp_path),
    )
    assert resident.backend["device"] == "cpu"


def test_hyff_resident_keeps_the_model_path_used_for_its_sidecar(tmp_path):
    weights = tmp_path / "weights.safetensors"
    weights.touch()
    alias = tmp_path / "other.safetensors"
    alias.symlink_to(weights)
    resident = server.backend_identity({"MLP": "HYFF", "MODEL": alias.name}, base_dir=str(tmp_path))
    assert resident["model"] == str(alias)
    server.validate_request_backend(resident, {"MODEL": alias.name}, request_base_dir=str(tmp_path))
    with pytest.raises(server.BackendConfigurationMismatch, match="MODEL"):
        server.validate_request_backend(resident, {"MODEL": weights.name}, request_base_dir=str(tmp_path))


def test_matbench_backend_availability_and_capabilities(monkeypatch):
    monkeypatch.setattr(vpmdk, "_get_matbench_calculator", lambda name: None if name == "ILMLIP" else object())
    specs = {spec.name: spec for spec in vpmdk.list_backends()}
    assert specs["HYFF"].default_model == "mat-pro"
    assert specs["ILMLIP"].default_model is None
    for name in ("HYFF", "MENA", "MOBIUS", "BAM_V2", "ILMLIP"):
        spec = specs[name]
        assert spec.available == (name != "ILMLIP")
        caps = spec.capabilities
        assert caps.energy and caps.forces and caps.stress
        assert caps.metadata["mixed_pbc"] == (name != "HYFF")
    assert specs["BAM_V2"].capabilities.metadata["stress_requires_full_pbc"]
    assert specs["MENA"].capabilities.metadata["stress_requires_full_pbc"]
    assert specs["MOBIUS"].capabilities.metadata["stress_requires_volume"]
    assert specs["ILMLIP"].capabilities.metadata["stress_requires_pbc"]
    assert specs["ILMLIP"].capabilities.metadata["stress_requires_volume"]
