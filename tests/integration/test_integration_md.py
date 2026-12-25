from __future__ import annotations

"""Integration tests that run short MD trajectories with real backends.

Run explicitly with: pytest -m integration

CI smoke:
- CHGNet CPU smoke (no model path or CUDA required)

Additional explicit backends:
- MACE (set VPMDK_MACE_MODEL, optional VPMDK_MACE_DEVICE)
- Prophet: VPMDK_PROPHET_MODEL, optional VPMDK_PROPHET_DEVICE /
  VPMDK_PROPHET_USE_KERNEL / VPMDK_PROPHET_USE_COMPILE

Optional backends (skipped unless env vars are set):
- MatterSim: optional VPMDK_MATTERSIM_MODEL / VPMDK_MATTERSIM_DEVICE
  (set VPMDK_TEST_REAL_PYMATGEN=1 when using the real MatterSim package)
- Matlantis: set VPMDK_TEST_MATLANTIS=1 inside a Matlantis VM
- SevenNet: VPMDK_SEVENNET_MODEL, optional VPMDK_SEVENNET_MODAL / VPMDK_SEVENNET_FILE_TYPE
- FlashTP: VPMDK_FLASHTP_MODEL, optional VPMDK_FLASHTP_MODAL
- EquFlash/EquFlashV2: VPMDK_EQUFLASH_MODEL, optional VPMDK_EQUFLASH_DEVICE
- MatGL: VPMDK_MATGL_MODEL or VPMDK_TEST_MATGL_DEFAULT=1 for the default CPU checkpoint
- Eqnorm: VPMDK_EQNORM_MODEL, optional VPMDK_EQNORM_VARIANT
- MatRIS: VPMDK_MATRIS_MODEL, optional VPMDK_MATRIS_TASK
- AlphaNet: VPMDK_ALPHANET_MODEL, optional VPMDK_ALPHANET_CONFIG / VPMDK_ALPHANET_PRECISION
- HIENet: VPMDK_HIENET_MODEL, optional VPMDK_HIENET_FILE_TYPE
- Nequix: VPMDK_NEQUIX_MODEL, optional VPMDK_NEQUIX_BACKEND / VPMDK_NEQUIX_USE_KERNEL
- GRACE: VPMDK_GRACE_MODEL, optional VPMDK_GRACE_DEVICE
- DeePMD: VPMDK_DEEPMD_MODEL, optional VPMDK_DEEPMD_HEAD; resident smoke also
  requires VPMDK_DEEPMD_TYPE_MAP
- NequIP: VPMDK_NEQUIP_MODEL
- Allegro: VPMDK_ALLEGRO_MODEL
- ORB: VPMDK_ORB_MODEL
- UPET: VPMDK_UPET_MODEL, optional VPMDK_UPET_VERSION / VPMDK_UPET_NL_DEVICE
- TACE: VPMDK_TACE_MODEL, optional VPMDK_TACE_FIDELITY_IDX
- FAIRChem v2: VPMDK_FAIRCHEM_MODEL, optional VPMDK_FAIRCHEM_TASK
"""

import importlib.util
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from textwrap import dedent

import pytest
from ase.io import read as ase_read

import vpmdk
from vpmdk_core.client import ServerConnectionError, VPMDKClient
from vpmdk_core.server import VPMDKServer, _load_backend_for_server


INCAR_MD = """IBRION = 0
NSW = 5
POTIM = 1.0
TEBEG = 300
TEEND = 300
MDALGO = 0
"""

INCAR_MD_SMOKE = """IBRION = 0
NSW = 1
POTIM = 1.0
TEBEG = 300
TEEND = 300
MDALGO = 0
"""


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def _any_module_available(*names: str) -> bool:
    return any(_module_available(name) for name in names)


def _require_cuda() -> None:
    if not _module_available("torch"):
        pytest.skip("PyTorch is not installed; CUDA checks unavailable.")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available in this environment.")


def _require_chgnet() -> None:
    if vpmdk.CHGNetCalculator is not None:
        return
    message = "chgnet is not installed or could not be imported."
    if os.environ.get("VPMDK_REQUIRE_CHGNET_SMOKE") == "1":
        pytest.fail(message)
    pytest.skip(message)


def _require_matlantis() -> None:
    if os.environ.get("VPMDK_TEST_MATLANTIS") != "1":
        pytest.skip("Set VPMDK_TEST_MATLANTIS=1 inside a Matlantis VM.")
    if vpmdk.MatlantisEstimator is None or vpmdk.MatlantisASECalculator is None:
        pytest.fail("pfp-api-client is not installed or could not be imported.")


def _write_inputs(
    tmp_path: Path,
    data_dir: Path,
    bcar_text: str,
    *,
    incar_text: str = INCAR_MD,
) -> None:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "POSCAR").write_text((data_dir / "POSCAR").read_text())
    (tmp_path / "INCAR").write_text(incar_text)
    (tmp_path / "BCAR").write_text(bcar_text)


def _run_vpmdk(calc_dir: Path) -> None:
    argv = ["vpmdk.py", "--dir", str(calc_dir)]
    original_argv = sys.argv[:]
    original_cwd = Path.cwd()
    sys.argv[:] = argv
    try:
        os.chdir(calc_dir)
        vpmdk.main()
    finally:
        sys.argv[:] = original_argv
        os.chdir(original_cwd)


def _assert_outputs(calc_dir: Path) -> None:
    for name in ("CONTCAR", "OUTCAR", "XDATCAR"):
        path = calc_dir / name
        assert path.exists(), f"Missing output file: {name}"
        assert path.stat().st_size > 0, f"Empty output file: {name}"


def _load_test_atoms(data_dir: Path):
    structure = vpmdk.read_structure(str(data_dir / "POSCAR"), None)
    atoms = vpmdk.AseAtomsAdaptor.get_atoms(structure)
    atoms.wrap()
    return atoms


@pytest.mark.integration
@pytest.mark.backend_smoke
def test_md_chgnet_cpu_smoke(tmp_path: Path, data_dir: Path) -> None:
    _require_chgnet()
    bcar = "MLP=CHGNET\nDEVICE=cpu\n"
    _write_inputs(tmp_path, data_dir, bcar, incar_text=INCAR_MD_SMOKE)
    _run_vpmdk(tmp_path)
    _assert_outputs(tmp_path)


@pytest.mark.integration
@pytest.mark.backend_smoke
def test_server_chgnet_reuses_model_and_matches_one_shot(
    tmp_path: Path,
    data_dir: Path,
    monkeypatch,
) -> None:
    """Exercise the resident path with a real backend and compare outputs."""

    _require_chgnet()
    bcar = "MLP=CHGNET\nDEVICE=cpu\n"
    incar = "IBRION = -1\nNSW = 0\nISIF = 2\n"
    one_shot = tmp_path / "one-shot"
    server_dirs = [tmp_path / f"server-{index}" for index in range(3)]
    _write_inputs(one_shot, data_dir, bcar, incar_text=incar)
    for directory in server_dirs:
        _write_inputs(directory, data_dir, bcar, incar_text=incar)

    built_calculators: list[object] = []
    original_build = vpmdk._build_calculator_from_tags

    def build_and_record(*args, **kwargs):
        calculator = original_build(*args, **kwargs)
        built_calculators.append(calculator)
        return calculator

    monkeypatch.setattr(vpmdk, "_build_calculator_from_tags", build_and_record)
    structure = vpmdk.read_structure(str(server_dirs[0] / "POSCAR"), None)
    calculator = vpmdk._build_calculator_from_tags(
        {"MLP": "CHGNET", "DEVICE": "cpu"},
        structure=structure,
    )
    assert len(built_calculators) == 1
    assert built_calculators[0] is calculator

    socket_path = tmp_path / "server.sock"
    server = VPMDKServer(
        str(socket_path),
        calculator,
        {"MLP": "CHGNET", "DEVICE": "cpu"},
        backend_base_dir=str(tmp_path),
    )
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    client = VPMDKClient(str(socket_path))
    deadline = time.monotonic() + 10.0
    while True:
        try:
            client.status()
            break
        except ServerConnectionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.02)

    try:
        for directory in server_dirs:
            client.run(str(directory))
        assert client.status()["jobs_completed"] == 3
        assert len(built_calculators) == 1
        assert built_calculators[0] is calculator
    finally:
        client.stop(timeout=10.0)
        server_thread.join(timeout=10.0)

    _run_vpmdk(one_shot)
    assert len(built_calculators) == 2
    assert built_calculators[0] is calculator
    assert built_calculators[1] is not calculator

    marker = b" General timing and accounting informations for this job:\n"
    one_shot_outcar = (one_shot / "OUTCAR").read_bytes().split(marker, 1)[0]
    for directory in server_dirs:
        assert (directory / "OSZICAR").read_bytes() == (one_shot / "OSZICAR").read_bytes()
        assert (directory / "CONTCAR").read_bytes() == (one_shot / "CONTCAR").read_bytes()
        assert (directory / "vasprun.xml").read_bytes() == (
            one_shot / "vasprun.xml"
        ).read_bytes()
        assert (directory / "OUTCAR").read_bytes().split(marker, 1)[0] == one_shot_outcar


@pytest.mark.integration
@pytest.mark.backend_smoke
def test_md_matlantis_smoke(tmp_path: Path, data_dir: Path) -> None:
    """Run VPMDK's real one-step MD path against the pinned PFP defaults."""

    _require_matlantis()
    bcar = (
        "MLP=MATLANTIS\n"
        f"MATLANTIS_MODEL_VERSION={vpmdk.DEFAULT_MATLANTIS_MODEL_VERSION}\n"
        f"MATLANTIS_CALC_MODE={vpmdk.DEFAULT_MATLANTIS_CALC_MODE}\n"
        "MATLANTIS_MAX_RETRIES=15\n"
    )
    _write_inputs(tmp_path, data_dir, bcar, incar_text=INCAR_MD_SMOKE)
    _run_vpmdk(tmp_path)
    _assert_outputs(tmp_path)


@pytest.mark.integration
@pytest.mark.backend_smoke
def test_relax_matlantis_smoke(tmp_path: Path, data_dir: Path) -> None:
    """Run a short force-based relaxation through the real PFP calculator."""

    _require_matlantis()
    bcar = (
        "MLP=MATLANTIS\n"
        f"MATLANTIS_MODEL_VERSION={vpmdk.DEFAULT_MATLANTIS_MODEL_VERSION}\n"
        f"MATLANTIS_CALC_MODE={vpmdk.DEFAULT_MATLANTIS_CALC_MODE}\n"
        "MATLANTIS_MAX_RETRIES=15\n"
    )
    incar = "IBRION = 2\nNSW = 2\nEDIFFG = -0.05\nISIF = 2\n"
    _write_inputs(tmp_path, data_dir, bcar, incar_text=incar)
    _run_vpmdk(tmp_path)
    for name in ("CONTCAR", "OUTCAR", "OSZICAR", "vasprun.xml"):
        path = tmp_path / name
        assert path.exists() and path.stat().st_size > 0


@pytest.mark.integration
@pytest.mark.backend_smoke
def test_server_matlantis_reuses_estimator_and_matches_one_shot(
    tmp_path: Path,
    data_dir: Path,
    monkeypatch,
) -> None:
    """A serial resident may safely reuse one PFP calculator across jobs."""

    _require_matlantis()
    startup = tmp_path / "startup"
    one_shot = tmp_path / "one-shot"
    server_dirs = [tmp_path / "server-1", tmp_path / "server-2"]
    bcar = (
        "MLP=MATLANTIS\n"
        f"MATLANTIS_MODEL_VERSION={vpmdk.DEFAULT_MATLANTIS_MODEL_VERSION}\n"
        f"MATLANTIS_CALC_MODE={vpmdk.DEFAULT_MATLANTIS_CALC_MODE}\n"
        "MATLANTIS_MAX_RETRIES=15\n"
    )
    incar = "IBRION = -1\nNSW = 0\nISIF = 2\n"
    _write_inputs(startup, data_dir, bcar, incar_text=incar)
    _write_inputs(one_shot, data_dir, bcar, incar_text=incar)
    for directory in server_dirs:
        # Omitting BCAR construction tags exercises documented inheritance.
        _write_inputs(directory, data_dir, "", incar_text=incar)

    estimators: list[object] = []
    original_estimator = vpmdk.MatlantisEstimator

    def build_estimator(*args, **kwargs):
        estimator = original_estimator(*args, **kwargs)
        estimators.append(estimator)
        return estimator

    monkeypatch.setattr(vpmdk, "MatlantisEstimator", build_estimator)
    calculator, tags, base_dir, model_snapshot = _load_backend_for_server(str(startup), None)
    assert len(estimators) == 1

    socket_path = tmp_path / "matlantis.sock"
    server = VPMDKServer(
        str(socket_path), calculator, tags,
        backend_base_dir=base_dir, model_snapshot=model_snapshot,
    )
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    client = VPMDKClient(str(socket_path))
    deadline = time.monotonic() + 30.0
    while True:
        try:
            client.status()
            break
        except ServerConnectionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.02)

    try:
        for directory in server_dirs:
            client.run(str(directory), timeout=120.0)
        assert client.status()["jobs_completed"] == 2
        assert len(estimators) == 1
    finally:
        client.stop(timeout=30.0)
        server_thread.join(timeout=30.0)

    _run_vpmdk(one_shot)
    assert len(estimators) == 2

    def oszicar_energy(directory: Path) -> float:
        line = (directory / "OSZICAR").read_text().splitlines()[-1]
        return float(line.split("F=", 1)[1].split()[0])

    reference_energy = oszicar_energy(one_shot)
    reference_atoms = ase_read(one_shot / "CONTCAR")
    for directory in server_dirs:
        for name in ("CONTCAR", "OUTCAR", "OSZICAR", "vasprun.xml"):
            path = directory / name
            assert path.exists() and path.stat().st_size > 0
        # Separate PFP requests can differ at sub-micro-eV scale. Server mode
        # must preserve the physical result, not byte-identical float text.
        assert oszicar_energy(directory) == pytest.approx(
            reference_energy, abs=1e-5
        )
        result_atoms = ase_read(directory / "CONTCAR")
        assert result_atoms.get_positions() == pytest.approx(
            reference_atoms.get_positions(), abs=1e-10
        )
        assert result_atoms.cell.array == pytest.approx(
            reference_atoms.cell.array, abs=1e-10
        )


@pytest.mark.integration
def test_md_sevennet_optional(tmp_path: Path, data_dir: Path) -> None:
    if not _any_module_available("sevenn", "sevennet"):
        pytest.skip("SevenNet is not installed.")
    _require_cuda()
    model_value = os.environ.get("VPMDK_SEVENNET_MODEL")
    if not model_value:
        pytest.skip("Set VPMDK_SEVENNET_MODEL to run SevenNet integration.")
    looks_like_path = os.path.sep in model_value or model_value.endswith(
        (".ckpt", ".pth", ".pt", ".jit", ".ts")
    )
    if looks_like_path and not Path(model_value).exists():
        pytest.fail(f"SevenNet model not found: {model_value}")
    modal = os.environ.get("VPMDK_SEVENNET_MODAL", "")
    file_type = os.environ.get("VPMDK_SEVENNET_FILE_TYPE", "")
    bcar_lines = ["MLP=SEVENNET", f"MODEL={model_value}", "DEVICE=cuda"]
    if modal:
        bcar_lines.append(f"SEVENNET_MODAL={modal}")
    if file_type:
        bcar_lines.append(f"SEVENNET_FILE_TYPE={file_type}")
    bcar = "\n".join(bcar_lines) + "\n"
    _write_inputs(tmp_path, data_dir, bcar)
    _run_vpmdk(tmp_path)
    _assert_outputs(tmp_path)


@pytest.mark.integration
def test_md_flashtp_optional(tmp_path: Path, data_dir: Path) -> None:
    if vpmdk._SEVENNET_PACKAGE != "sevenn":
        pytest.skip("FlashTP requires the modern sevenn backend.")
    if not _module_available("flashTP_e3nn"):
        pytest.skip("flashTP_e3nn is not installed.")
    _require_cuda()
    model_value = os.environ.get("VPMDK_FLASHTP_MODEL")
    if not model_value:
        pytest.skip("Set VPMDK_FLASHTP_MODEL to run FlashTP integration.")
    looks_like_path = os.path.sep in model_value or model_value.endswith(
        (".ckpt", ".pth", ".pt")
    )
    if looks_like_path and not Path(model_value).exists():
        pytest.fail(f"FlashTP/SevenNet model not found: {model_value}")
    modal = os.environ.get("VPMDK_FLASHTP_MODAL", "")
    bcar_lines = ["MLP=FLASHTP", f"MODEL={model_value}", "DEVICE=cuda"]
    if modal:
        bcar_lines.append(f"SEVENNET_MODAL={modal}")
    bcar = "\n".join(bcar_lines) + "\n"
    _write_inputs(tmp_path, data_dir, bcar)
    _run_vpmdk(tmp_path)
    _assert_outputs(tmp_path)


@pytest.mark.integration
def test_md_equflash_optional(tmp_path: Path, data_dir: Path) -> None:
    if vpmdk._get_equflash_calculator_cls() is None:
        pytest.skip("The official EquFlash/GGNN calculator is not installed.")
    device = os.environ.get("VPMDK_EQUFLASH_DEVICE", "cuda")
    if device.startswith("cuda"):
        _require_cuda()
    model_value = os.environ.get("VPMDK_EQUFLASH_MODEL")
    if not model_value:
        pytest.skip(
            "Set VPMDK_EQUFLASH_MODEL to an EquFlash or EquFlashV2 checkpoint."
        )
    if not Path(model_value).exists():
        pytest.fail(f"EquFlash model not found: {model_value}")
    bcar = f"MLP=EQUFLASH\nMODEL={model_value}\nDEVICE={device}\n"
    _write_inputs(tmp_path, data_dir, bcar)
    _run_vpmdk(tmp_path)
    _assert_outputs(tmp_path)


@pytest.mark.integration
@pytest.mark.parametrize("algorithm", ["legacy", "fast"])
def test_chgnet_graph_converter_algorithms_available(
    data_dir: Path, algorithm: str
) -> None:
    if vpmdk.CHGNetCalculator is None or getattr(vpmdk, "CHGNetModel", None) is None:
        pytest.skip("chgnet is not installed.")
    _require_cuda()

    calculator = vpmdk._build_chgnet_calculator(
        {
            "MLP": "CHGNET",
            "DEVICE": "cuda",
            "CHGNET_GRAPH_CONVERTER_ALGORITHM": algorithm,
        }
    )

    assert getattr(calculator.model.graph_converter, "algorithm", None) == algorithm

    atoms = _load_test_atoms(data_dir)
    atoms.calc = calculator
    float(atoms.get_potential_energy())


@pytest.mark.integration
def test_md_mace_required(tmp_path: Path, data_dir: Path) -> None:
    device = os.environ.get("VPMDK_MACE_DEVICE", "cuda")
    if device.startswith("cuda"):
        _require_cuda()
    model_path = os.environ.get("VPMDK_MACE_MODEL")
    if not model_path:
        pytest.skip("Set VPMDK_MACE_MODEL to run MACE integration.")
    if not Path(model_path).exists():
        pytest.fail(f"MACE model not found: {model_path}")
    bcar = f"MLP=MACE\nMODEL={model_path}\nDEVICE={device}\n"
    _write_inputs(tmp_path, data_dir, bcar)
    _run_vpmdk(tmp_path)
    _assert_outputs(tmp_path)


@pytest.mark.integration
def test_md_prophet_optional(tmp_path: Path, data_dir: Path) -> None:
    if not _module_available("prophet"):
        pytest.skip("prophet-mlip is not installed.")
    model_path = os.environ.get("VPMDK_PROPHET_MODEL")
    if not model_path:
        pytest.skip("Set VPMDK_PROPHET_MODEL to run Prophet integration.")
    if not Path(model_path).exists():
        pytest.fail(f"Prophet model not found: {model_path}")

    device = os.environ.get("VPMDK_PROPHET_DEVICE", "cpu")
    if device.startswith("cuda"):
        _require_cuda()
    use_kernel = os.environ.get("VPMDK_PROPHET_USE_KERNEL", "0")
    use_compile = os.environ.get("VPMDK_PROPHET_USE_COMPILE", "0")
    bcar = (
        f"MLP=PROPHET\nMODEL={model_path}\nDEVICE={device}\n"
        f"PROPHET_USE_KERNEL={use_kernel}\n"
        f"PROPHET_USE_COMPILE={use_compile}\n"
    )
    _write_inputs(tmp_path, data_dir, bcar, incar_text=INCAR_MD_SMOKE)
    _run_vpmdk(tmp_path)
    _assert_outputs(tmp_path)


@pytest.mark.integration
def test_md_mattersim_optional(tmp_path: Path, data_dir: Path) -> None:
    if vpmdk.MatterSimCalculator is None:
        pytest.skip(
            "MatterSimCalculator is not installed or could not import; set "
            "VPMDK_TEST_REAL_PYMATGEN=1 when testing the real MatterSim package."
        )
    device = os.environ.get("VPMDK_MATTERSIM_DEVICE", "cuda")
    if device.startswith("cuda"):
        _require_cuda()
    model_value = os.environ.get("VPMDK_MATTERSIM_MODEL", "")
    bcar_lines = ["MLP=MATTERSIM", f"DEVICE={device}"]
    if model_value:
        if not Path(model_value).exists():
            pytest.fail(f"MatterSim model not found: {model_value}")
        bcar_lines.append(f"MODEL={model_value}")
    bcar = "\n".join(bcar_lines) + "\n"
    _write_inputs(tmp_path, data_dir, bcar)
    _run_vpmdk(tmp_path)
    _assert_outputs(tmp_path)


def _check_matgl_default_cpu_matches_ase() -> None:
    from vpmdk_core.backends.m3gnet import _check_default_matgl_version

    try:
        _check_default_matgl_version(None)
    except RuntimeError as exc:
        pytest.skip(str(exc))

    matgl = pytest.importorskip("matgl")
    matgl_ase = pytest.importorskip("matgl.ext.ase")
    from ase.build import bulk
    from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled
    import numpy as np

    try:
        potential = matgl.load_model(vpmdk.DEFAULT_MATGL_MODEL)
    except Exception as exc:
        # MatGL wraps Hugging Face lookup errors. Only missing or inaccessible
        # cache entries are prerequisites; loading invalid weights must fail.
        cause: BaseException | None = exc
        while cause is not None:
            if isinstance(cause, (LocalEntryNotFoundError, OfflineModeIsEnabled)):
                pytest.skip(f"MatGL default checkpoint unavailable: {cause}")
            cause = cause.__cause__
        raise

    atoms = bulk("Si", "diamond", a=5.43)
    atoms.set_cell(atoms.cell.array @ np.diag([1.02, 0.99, 1.01]), scale_atoms=True)
    atoms.positions[1] += [0.04, -0.02, 0.03]
    reference = atoms.copy()
    reference.calc = matgl_ase.PESCalculator(potential.to("cpu"), stress_unit="eV/A3")
    atoms.calc = vpmdk.build_calculator(vpmdk.BackendConfig(mlp="MATGL", device="cpu"))

    for method in ("get_potential_energy", "get_forces", "get_stress"):
        options = {"voigt": False} if method == "get_stress" else {}
        np.testing.assert_allclose(getattr(atoms, method)(**options), getattr(reference, method)(**options))


@pytest.mark.integration
def test_matgl_default_cpu_matches_ase(tmp_path: Path) -> None:
    if os.environ.get("VPMDK_TEST_MATGL_DEFAULT") != "1":
        pytest.skip("Set VPMDK_TEST_MATGL_DEFAULT=1 with the default checkpoint available.")

    # Run outside pytest's conftest so the numerical comparison uses real
    # pymatgen while the rest of this test session can still use its stubs.
    script = dedent("""\
        import runpy
        import sys

        import pytest

        try:
            pytest.importorskip("pymatgen.core")
            runpy.run_path(sys.argv[1])["_check_matgl_default_cpu_matches_ase"]()
        except pytest.skip.Exception as exc:
            print(exc, file=sys.stderr)
            sys.exit(77)
        """)
    test_file = Path(__file__).resolve()
    source = test_file.parents[2] / "src"
    pythonpath = [str(source)]
    if inherited_path := os.environ.get("PYTHONPATH"):
        pythonpath.append(inherited_path)
    result = subprocess.run(
        [sys.executable, "-c", script, str(test_file)], cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(pythonpath)),
        capture_output=True, text=True, timeout=180,
    )
    if result.returncode == 77:
        pytest.skip(result.stderr.strip())
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.integration
def test_md_matgl_optional(tmp_path: Path, data_dir: Path) -> None:
    if not _module_available("matgl"):
        pytest.skip("matgl is not installed.")
    _require_cuda()
    model_path = os.environ.get("VPMDK_MATGL_MODEL")
    if not model_path:
        pytest.skip("Set VPMDK_MATGL_MODEL to run MatGL integration.")
    if not Path(model_path).exists():
        pytest.fail(f"MatGL model not found: {model_path}")
    bcar = f"MLP=MATGL\nMODEL={model_path}\nDEVICE=cuda\n"
    _write_inputs(tmp_path, data_dir, bcar)
    _run_vpmdk(tmp_path)
    _assert_outputs(tmp_path)


@pytest.mark.integration
def test_md_eqnorm_optional(tmp_path: Path, data_dir: Path) -> None:
    if not _module_available("eqnorm"):
        pytest.skip("eqnorm is not installed.")
    _require_cuda()
    model_value = os.environ.get("VPMDK_EQNORM_MODEL")
    if not model_value:
        pytest.skip("Set VPMDK_EQNORM_MODEL to run Eqnorm integration.")
    looks_like_path = os.path.sep in model_value or model_value.endswith((".pt", ".pth", ".ckpt"))
    if looks_like_path and not Path(model_value).exists():
        pytest.fail(f"Eqnorm model not found: {model_value}")
    variant = os.environ.get("VPMDK_EQNORM_VARIANT", "")
    bcar_lines = ["MLP=EQNORM", f"MODEL={model_value}", "DEVICE=cuda"]
    if variant:
        bcar_lines.append(f"EQNORM_VARIANT={variant}")
    bcar = "\n".join(bcar_lines) + "\n"
    _write_inputs(tmp_path, data_dir, bcar)
    _run_vpmdk(tmp_path)
    _assert_outputs(tmp_path)


@pytest.mark.integration
def test_md_matris_optional(tmp_path: Path, data_dir: Path) -> None:
    if not _module_available("matris"):
        pytest.skip("matris is not installed.")
    _require_cuda()
    model_value = os.environ.get("VPMDK_MATRIS_MODEL")
    if not model_value:
        pytest.skip("Set VPMDK_MATRIS_MODEL to run MatRIS integration.")
    looks_like_path = os.path.sep in model_value or model_value.endswith(
        (".ckpt", ".pt", ".pth", ".pth.tar", ".tar")
    )
    if looks_like_path and not Path(model_value).exists():
        pytest.fail(f"MatRIS model not found: {model_value}")
    task = os.environ.get("VPMDK_MATRIS_TASK", "")
    bcar_lines = ["MLP=MATRIS", f"MODEL={model_value}", "DEVICE=cuda"]
    if task:
        bcar_lines.append(f"MATRIS_TASK={task}")
    bcar = "\n".join(bcar_lines) + "\n"
    _write_inputs(tmp_path, data_dir, bcar)
    _run_vpmdk(tmp_path)
    _assert_outputs(tmp_path)


@pytest.mark.integration
@pytest.mark.parametrize("algorithm", ["legacy", "fast"])
def test_matris_graph_converter_algorithms_optional(
    data_dir: Path, algorithm: str
) -> None:
    if not _module_available("matris"):
        pytest.skip("matris is not installed.")
    _require_cuda()
    model_value = os.environ.get("VPMDK_MATRIS_MODEL")
    if not model_value:
        pytest.skip("Set VPMDK_MATRIS_MODEL to run MatRIS integration.")
    looks_like_path = os.path.sep in model_value or model_value.endswith(
        (".ckpt", ".pt", ".pth", ".pth.tar", ".tar")
    )
    if looks_like_path and not Path(model_value).exists():
        pytest.fail(f"MatRIS model not found: {model_value}")

    tags = {
        "MLP": "MATRIS",
        "MODEL": model_value,
        "DEVICE": "cuda",
        "MATRIS_GRAPH_CONVERTER_ALGORITHM": algorithm,
    }
    task = os.environ.get("VPMDK_MATRIS_TASK", "")
    if task:
        tags["MATRIS_TASK"] = task

    calculator = vpmdk._build_matris_calculator(tags)
    atoms = _load_test_atoms(data_dir)
    atoms.calc = calculator
    float(atoms.get_potential_energy())

    graph_converter = getattr(getattr(calculator, "model", None), "graph_converter", None)
    if graph_converter is not None:
        assert getattr(graph_converter, "algorithm", None) == algorithm


@pytest.mark.integration
def test_md_alphanet_optional(tmp_path: Path, data_dir: Path) -> None:
    if not _module_available("alphanet"):
        pytest.skip("alphanet is not installed.")
    _require_cuda()
    model_value = os.environ.get("VPMDK_ALPHANET_MODEL")
    if not model_value:
        pytest.skip("Set VPMDK_ALPHANET_MODEL to run AlphaNet integration.")
    looks_like_path = os.path.sep in model_value or model_value.endswith(
        (".ckpt", ".pt", ".pth")
    )
    if looks_like_path and not Path(model_value).exists():
        pytest.fail(f"AlphaNet model not found: {model_value}")
    config_path = os.environ.get("VPMDK_ALPHANET_CONFIG", "")
    if config_path and not Path(config_path).exists():
        pytest.fail(f"AlphaNet config not found: {config_path}")
    precision = os.environ.get("VPMDK_ALPHANET_PRECISION", "")
    bcar_lines = ["MLP=ALPHANET", f"MODEL={model_value}", "DEVICE=cuda"]
    if config_path:
        bcar_lines.append(f"ALPHANET_CONFIG={config_path}")
    if precision:
        bcar_lines.append(f"ALPHANET_PRECISION={precision}")
    bcar = "\n".join(bcar_lines) + "\n"
    _write_inputs(tmp_path, data_dir, bcar)
    _run_vpmdk(tmp_path)
    _assert_outputs(tmp_path)


@pytest.mark.integration
def test_md_hienet_optional(tmp_path: Path, data_dir: Path) -> None:
    if not _module_available("hienet"):
        pytest.skip("hienet is not installed.")
    _require_cuda()
    model_value = os.environ.get("VPMDK_HIENET_MODEL")
    if not model_value:
        pytest.skip("Set VPMDK_HIENET_MODEL to run HIENet integration.")
    looks_like_path = os.path.sep in model_value or model_value.endswith(
        (".ckpt", ".pt", ".pth", ".jit", ".ts")
    )
    if looks_like_path and not Path(model_value).exists():
        pytest.fail(f"HIENet model not found: {model_value}")
    file_type = os.environ.get("VPMDK_HIENET_FILE_TYPE", "")
    bcar_lines = ["MLP=HIENET", f"MODEL={model_value}", "DEVICE=cuda"]
    if file_type:
        bcar_lines.append(f"HIENET_FILE_TYPE={file_type}")
    bcar = "\n".join(bcar_lines) + "\n"
    _write_inputs(tmp_path, data_dir, bcar)
    _run_vpmdk(tmp_path)
    _assert_outputs(tmp_path)


@pytest.mark.integration
def test_md_nequix_optional(tmp_path: Path, data_dir: Path) -> None:
    if not _module_available("nequix"):
        pytest.skip("nequix is not installed.")
    _require_cuda()
    model_value = os.environ.get("VPMDK_NEQUIX_MODEL")
    if not model_value:
        pytest.skip("Set VPMDK_NEQUIX_MODEL to run Nequix integration.")
    looks_like_path = os.path.sep in model_value or model_value.endswith(
        (".nqx", ".pt", ".pth", ".ckpt")
    )
    if looks_like_path and not Path(model_value).exists():
        pytest.fail(f"Nequix model not found: {model_value}")
    backend = os.environ.get("VPMDK_NEQUIX_BACKEND", "")
    use_kernel = os.environ.get("VPMDK_NEQUIX_USE_KERNEL", "")
    bcar_lines = ["MLP=NEQUIX", f"MODEL={model_value}", "DEVICE=cuda"]
    if backend:
        bcar_lines.append(f"NEQUIX_BACKEND={backend}")
    if use_kernel:
        bcar_lines.append(f"NEQUIX_USE_KERNEL={use_kernel}")
    bcar = "\n".join(bcar_lines) + "\n"
    _write_inputs(tmp_path, data_dir, bcar)
    _run_vpmdk(tmp_path)
    _assert_outputs(tmp_path)


@pytest.mark.integration
def test_md_grace_optional(tmp_path: Path, data_dir: Path) -> None:
    if not _module_available("tensorpotential"):
        pytest.skip("grace-tensorpotential is not installed.")
    device = os.environ.get("VPMDK_GRACE_DEVICE", "cuda")
    if device.startswith("cuda"):
        _require_cuda()
    model_value = os.environ.get("VPMDK_GRACE_MODEL")
    if not model_value:
        pytest.skip("Set VPMDK_GRACE_MODEL to run GRACE integration.")
    looks_like_path = (
        os.path.isabs(model_value)
        or model_value.startswith(f".{os.path.sep}")
        or os.path.sep in model_value
    )
    if looks_like_path and not Path(model_value).exists():
        pytest.fail(f"GRACE model not found: {model_value}")
    bcar = f"MLP=GRACE\nMODEL={model_value}\nDEVICE={device}\n"
    _write_inputs(tmp_path, data_dir, bcar)
    _run_vpmdk(tmp_path)
    _assert_outputs(tmp_path)


@pytest.mark.integration
def test_md_deepmd_optional(tmp_path: Path, data_dir: Path) -> None:
    if not _module_available("deepmd"):
        pytest.skip("deepmd-kit is not installed.")
    _require_cuda()
    model_path = os.environ.get("VPMDK_DEEPMD_MODEL")
    if not model_path:
        pytest.skip("Set VPMDK_DEEPMD_MODEL to run DeePMD integration.")
    if not Path(model_path).exists():
        pytest.fail(f"DeePMD model not found: {model_path}")
    head = os.environ.get("VPMDK_DEEPMD_HEAD", "")
    bcar_lines = ["MLP=DEEPMD", f"MODEL={model_path}", "DEVICE=cuda"]
    if head:
        bcar_lines.append(f"DEEPMD_HEAD={head}")
    bcar = "\n".join(bcar_lines) + "\n"
    _write_inputs(tmp_path, data_dir, bcar)
    _run_vpmdk(tmp_path)
    _assert_outputs(tmp_path)


@pytest.mark.integration
def test_server_deepmd_explicit_type_map_optional(tmp_path: Path, data_dir: Path) -> None:
    if not _module_available("deepmd"):
        pytest.skip("deepmd-kit is not installed.")
    model_path = os.environ.get("VPMDK_DEEPMD_MODEL")
    if not model_path:
        pytest.skip("Set VPMDK_DEEPMD_MODEL to run DeePMD server integration.")
    if not Path(model_path).exists():
        pytest.fail(f"DeePMD model not found: {model_path}")
    type_map = os.environ.get("VPMDK_DEEPMD_TYPE_MAP")
    if not type_map:
        pytest.skip(
            "Set VPMDK_DEEPMD_TYPE_MAP in model type-index order to run "
            "DeePMD server integration."
        )

    startup = tmp_path / "startup"
    request = tmp_path / "request"
    head = os.environ.get("VPMDK_DEEPMD_HEAD", "")
    bcar_lines = [
        "MLP=DEEPMD",
        f"MODEL={model_path}",
        "DEVICE=cpu",
        f"DEEPMD_TYPE_MAP={type_map}",
    ]
    if head:
        bcar_lines.append(f"DEEPMD_HEAD={head}")
    _write_inputs(
        startup,
        data_dir,
        "\n".join(bcar_lines) + "\n",
        incar_text=INCAR_MD_SMOKE,
    )
    _write_inputs(request, data_dir, "", incar_text=INCAR_MD_SMOKE)

    calculator, tags, base_dir, model_snapshot = _load_backend_for_server(str(startup), None)
    socket_path = tmp_path / "deepmd.sock"
    server = VPMDKServer(
        str(socket_path),
        calculator,
        tags,
        backend_base_dir=base_dir,
        model_snapshot=model_snapshot,
    )
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    client = VPMDKClient(str(socket_path))
    deadline = time.monotonic() + 30.0
    while True:
        try:
            client.status()
            break
        except ServerConnectionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.02)

    try:
        client.run(str(request), timeout=120.0)
        assert client.status()["jobs_completed"] == 1
    finally:
        client.stop(timeout=30.0)
        server_thread.join(timeout=30.0)

    assert not server_thread.is_alive()
    _assert_outputs(request)


@pytest.mark.integration
def test_md_nequip_optional(tmp_path: Path, data_dir: Path) -> None:
    if not _module_available("nequip"):
        pytest.skip("nequip is not installed.")
    _require_cuda()
    model_path = os.environ.get("VPMDK_NEQUIP_MODEL")
    if not model_path:
        pytest.skip("Set VPMDK_NEQUIP_MODEL to run NequIP integration.")
    if not Path(model_path).exists():
        pytest.fail(f"NequIP model not found: {model_path}")
    bcar = f"MLP=NEQUIP\nMODEL={model_path}\nDEVICE=cuda\n"
    _write_inputs(tmp_path, data_dir, bcar)
    _run_vpmdk(tmp_path)
    _assert_outputs(tmp_path)


@pytest.mark.integration
def test_md_allegro_optional(tmp_path: Path, data_dir: Path) -> None:
    if not _module_available("allegro"):
        pytest.skip("allegro is not installed.")
    _require_cuda()
    model_path = os.environ.get("VPMDK_ALLEGRO_MODEL")
    if not model_path:
        pytest.skip("Set VPMDK_ALLEGRO_MODEL to run Allegro integration.")
    if not Path(model_path).exists():
        pytest.fail(f"Allegro model not found: {model_path}")
    bcar = f"MLP=ALLEGRO\nMODEL={model_path}\nDEVICE=cuda\n"
    _write_inputs(tmp_path, data_dir, bcar)
    _run_vpmdk(tmp_path)
    _assert_outputs(tmp_path)


@pytest.mark.integration
def test_md_orb_optional(tmp_path: Path, data_dir: Path) -> None:
    if not _module_available("orb_models"):
        pytest.skip("orb-models is not installed.")
    _require_cuda()
    model_path = os.environ.get("VPMDK_ORB_MODEL")
    if not model_path:
        pytest.skip("Set VPMDK_ORB_MODEL to run ORB integration.")
    if not Path(model_path).exists():
        pytest.fail(f"ORB model not found: {model_path}")
    bcar = f"MLP=ORB\nMODEL={model_path}\nDEVICE=cuda\n"
    _write_inputs(tmp_path, data_dir, bcar)
    _run_vpmdk(tmp_path)
    _assert_outputs(tmp_path)


@pytest.mark.integration
def test_md_upet_optional(tmp_path: Path, data_dir: Path) -> None:
    if not _module_available("upet"):
        pytest.skip("upet is not installed.")
    _require_cuda()
    model_value = os.environ.get("VPMDK_UPET_MODEL")
    if not model_value:
        pytest.skip("Set VPMDK_UPET_MODEL to run UPET integration.")
    looks_like_path = os.path.sep in model_value or model_value.endswith((".ckpt", ".pt", ".pth"))
    if looks_like_path and not Path(model_value).exists():
        pytest.fail(f"UPET model not found: {model_value}")
    version = os.environ.get("VPMDK_UPET_VERSION", "")
    neighborlist_device = os.environ.get("VPMDK_UPET_NL_DEVICE", "")
    bcar_lines = ["MLP=UPET", f"MODEL={model_value}", "DEVICE=cuda"]
    if version:
        bcar_lines.append(f"UPET_VERSION={version}")
    if neighborlist_device:
        bcar_lines.append(f"UPET_NEIGHBORLIST_DEVICE={neighborlist_device}")
    bcar = "\n".join(bcar_lines) + "\n"
    _write_inputs(tmp_path, data_dir, bcar)
    _run_vpmdk(tmp_path)
    _assert_outputs(tmp_path)


@pytest.mark.integration
def test_md_tace_optional(tmp_path: Path, data_dir: Path) -> None:
    if not _module_available("tace"):
        pytest.skip("tace is not installed.")
    _require_cuda()
    model_value = os.environ.get("VPMDK_TACE_MODEL")
    if not model_value:
        pytest.skip("Set VPMDK_TACE_MODEL to run TACE integration.")
    looks_like_path = os.path.sep in model_value or model_value.endswith((".ckpt", ".pt", ".pth"))
    if looks_like_path and not Path(model_value).exists():
        pytest.fail(f"TACE model not found: {model_value}")
    fidelity_idx = os.environ.get("VPMDK_TACE_FIDELITY_IDX", os.environ.get("VPMDK_TACE_LEVEL", ""))
    bcar_lines = ["MLP=TACE", f"MODEL={model_value}", "DEVICE=cuda"]
    if fidelity_idx:
        bcar_lines.append(f"TACE_FIDELITY_IDX={fidelity_idx}")
    bcar = "\n".join(bcar_lines) + "\n"
    _write_inputs(tmp_path, data_dir, bcar)
    _run_vpmdk(tmp_path)
    _assert_outputs(tmp_path)


@pytest.mark.integration
def test_md_fairchem_v2_optional(tmp_path: Path, data_dir: Path) -> None:
    if not _module_available("fairchem"):
        pytest.skip("fairchem is not installed.")
    _require_cuda()
    model_value = os.environ.get("VPMDK_FAIRCHEM_MODEL")
    if not model_value:
        pytest.skip("Set VPMDK_FAIRCHEM_MODEL to run FAIRChem v2 integration.")
    if os.path.sep in model_value and not Path(model_value).exists():
        pytest.fail(f"FAIRChem model not found: {model_value}")
    task = os.environ.get("VPMDK_FAIRCHEM_TASK", "")
    bcar_lines = ["MLP=FAIRCHEM_V2", f"MODEL={model_value}", "DEVICE=cuda"]
    if task:
        bcar_lines.append(f"FAIRCHEM_TASK={task}")
    bcar = "\n".join(bcar_lines) + "\n"
    _write_inputs(tmp_path, data_dir, bcar)
    _run_vpmdk(tmp_path)
    _assert_outputs(tmp_path)
