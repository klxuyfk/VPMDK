"""CPU ORB-v3 energy regression for a reused calculator and resident server."""

from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from ase import Atoms
from ase.build import bulk
from ase.io import write

import vpmdk

pytestmark = pytest.mark.integration

_SRC_DIR = str(Path(__file__).resolve().parents[2] / "src")
_REFERENCE_MODEL_NAME = "orb-v3-conservative-20-omat"
_ORDERS = [("Al", "MgO", "Si"), ("MgO", "Si", "Al", "MgO")]
_REFERENCE_ENERGIES = {"Al": -3.71628, "MgO": -11.86560, "Si": -10.81428}


@pytest.fixture
def orb_reference_model() -> Path:
    path = os.environ.get("VPMDK_ORB_REFERENCE_MODEL")
    if not path or not Path(path).is_file():
        pytest.skip(
            "Set VPMDK_ORB_REFERENCE_MODEL to the ORB-v3 conservative 20-OMat "
            "reference checkpoint."
        )
    if vpmdk.ORBCalculator is None or vpmdk.ORB_PRETRAINED_MODELS is None:
        pytest.skip("VPMDK could not import the ORB calculator and pretrained model registry.")
    if not callable(vpmdk.ORB_PRETRAINED_MODELS.get(_REFERENCE_MODEL_NAME)):
        pytest.skip(f"The ORB registry does not provide {_REFERENCE_MODEL_NAME}.")
    return Path(path).resolve()


@pytest.fixture
def orb_structures() -> dict[str, Atoms]:
    return {
        "Al": bulk("Al", "fcc", a=4.04),
        "MgO": bulk("MgO", "rocksalt", a=4.26),
        "Si": bulk("Si", "diamond", a=5.47),
    }


@pytest.fixture
def orb_socket_path() -> Iterator[Path]:
    # An absolute Unix socket path must fit even with a long TMPDIR or basetemp.
    with tempfile.TemporaryDirectory(prefix="vpmdk-orb-", dir="/tmp") as directory:
        yield Path(directory) / "orb.sock"


@pytest.mark.parametrize("order", _ORDERS)
def test_cpu_orb_energy_with_reused_calculator(
    orb_reference_model: Path, orb_structures: dict[str, Atoms], order: tuple[str, ...]
) -> None:
    calculator = vpmdk.build_calculator(
        vpmdk.BackendConfig(
            mlp="ORB",
            model=str(orb_reference_model),
            device="cpu",
            options={"ORB_MODEL": _REFERENCE_MODEL_NAME},
        )
    )
    for name in order:
        atoms = orb_structures[name]
        atoms.calc = calculator
        assert atoms.get_potential_energy() == pytest.approx(_REFERENCE_ENERGIES[name], abs=1e-3)


@pytest.mark.skipif(
    os.name != "posix" or not hasattr(socket, "AF_UNIX"),
    reason="VPMDK resident servers require POSIX Unix sockets",
)
@pytest.mark.parametrize("order", _ORDERS)
def test_cpu_orb_energy_with_resident_server(
    tmp_path: Path, orb_reference_model: Path, orb_structures: dict[str, Atoms],
    orb_socket_path: Path, order: tuple[str, ...],
) -> None:
    # Exercise a working directory whose own absolute socket path would overflow.
    workdir = tmp_path / ("work-" + "x" * 110)
    workdir.mkdir()
    bcar = (
        f"MLP=ORB\nDEVICE=cpu\nMODEL={orb_reference_model}\n"
        f"ORB_MODEL={_REFERENCE_MODEL_NAME}\n"
    )
    (workdir / "BCAR").write_text(bcar)
    socket_args = ["--socket", str(orb_socket_path)]
    cli = [sys.executable, "-c", "from vpmdk_entry import main; raise SystemExit(main())"]
    env = {
        **os.environ,
        "VPMDK_TEST_REAL_PYMATGEN": "1",
        "PYTHONPATH": _SRC_DIR + os.pathsep + os.environ.get("PYTHONPATH", ""),
    }
    log = workdir / "server.log"
    with log.open("w") as output:
        server = subprocess.Popen(
            [*cli, "serve", "--dir", ".", *socket_args],
            cwd=workdir, env=env, stdout=output, stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 90
            while not orb_socket_path.exists():
                if server.poll() is not None or time.monotonic() >= deadline:
                    pytest.fail(f"ORB server did not start:\n{log.read_text()}")
                time.sleep(0.1)
            for index, name in enumerate(order):
                directory = workdir / f"{index}-{name}"
                directory.mkdir()
                write(directory / "POSCAR", orb_structures[name], format="vasp")
                compile_tag = "ORB_COMPILE=false\n" if index == 0 else ""
                (directory / "BCAR").write_text(bcar + compile_tag)
                (directory / "INCAR").write_text("IBRION=-1\nNSW=0\nISIF=2\n")
                run = subprocess.run(
                    [*cli, "run", "--dir", directory.name, *socket_args],
                    cwd=workdir, env=env, capture_output=True, text=True, timeout=60,
                )
                assert run.returncode == 0, run.stdout + run.stderr + log.read_text()
                output_text = (directory / "OSZICAR").read_text()
                energy = float(re.findall(r"F=\s*([-+.\dE]+)", output_text)[-1])
                assert energy == pytest.approx(_REFERENCE_ENERGIES[name], abs=1e-3)
        finally:
            server.terminate()
            server.wait(timeout=10)
