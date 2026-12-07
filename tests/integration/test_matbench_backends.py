"""Opt-in energy, force and stress smoke tests for the Matbench adapters."""

import os
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, is_zipfile

import numpy as np
import pytest
from ase.build import bulk
from ase.io import read, write

import vpmdk


_NAMED_REFERENCE_ENERGIES = {
    "HYFF": {"mat-pro": -10.839395, "mat-flash": -10.776801},
    "ILMLIP": {"oam-s-mpa": -10.744448, "oam-xl-mpa": -10.810341},
}
_LOCAL_REFERENCE_ENERGIES = {
    "HYFF": {
        "2b5edbeb455a8e0121c479500c34ab1100b05b417a209b194185b8ba73f61b1b": -10.839395,
        "ce1f1481eeb35a642e8d48689b83c91a359b607e94758da523365dda036e3881": -10.776801,
    },
    "MENA": {"3662302cab3a8689efeee36d75bb5dffbe92914342916fbb33e498fac2577a85": -10.854149},
    "MOBIUS": {"971e74ddfea4026d5507bd5158c825ec4ad07fb58d287670cd3d6ecd5bff3712": -10.872856},
    "BAM_V2": {"a2b55c1e18b259d2836ddedec39d47de069932ec39044f4a430ce755bb5b684f": -10.841183},
    "ILMLIP": {
        "9f5bd394a060b9790682ef7a590fb7e32b540c37be40f337927138ba11e46dee": -10.744448,
        "ab439e32e936c1515724522278520ec885eabf79858943a8c1968cb09c07e6bf": -10.810341,
    },
}


def _reference_energy(backend: str, model: str, *, is_local: bool) -> float | None:
    if not is_local:
        name = model.lower().replace("_", "-") if backend == "ILMLIP" else model
        return _NAMED_REFERENCE_ENERGIES.get(backend, {}).get(name)
    path = Path(model)
    if not path.is_file():
        return None
    digest = sha256()
    if backend == "BAM_V2":
        if not is_zipfile(path):
            return None
        # The upstream converter saves tensor buffers separately from the input
        # path and output filename. Identify a conversion by the tensor bytes.
        with ZipFile(path) as archive:
            tensors = sorted(name for name in archive.namelist() if name.rpartition("/data/")[2].isdigit())
            for tensor in tensors:
                digest.update(archive.read(tensor))
    else:
        with path.open("rb") as checkpoint:
            for block in iter(lambda: checkpoint.read(1024 * 1024), b""):
                digest.update(block)
    return _LOCAL_REFERENCE_ENERGIES[backend].get(digest.hexdigest())


@pytest.mark.integration
@pytest.mark.parametrize(("backend", "module"), [
    ("HYFF", "hyff.calculator"),
    ("MENA", "lam4.calc"),
    ("MOBIUS", "rune.mobius.plugin"),
    ("BAM_V2", "race_v2_torch.calculator"),
    ("ILMLIP", "ilmlip"),
])
def test_matbench_backend_properties(backend: str, module: str, tmp_path: Path) -> None:
    variable = f"VPMDK_{backend}_MODEL"
    model = os.environ.get(variable)
    if not model:
        pytest.skip(f"Set {variable} to run the {backend} integration.")
    try:
        reference = vpmdk._resolve_backend_model_reference(backend, model)
    except FileNotFoundError:
        pytest.skip(f"{variable} checkpoint is unavailable.")
    pytest.importorskip(module)

    is_local = reference.kind is vpmdk.ModelReferenceKind.LOCAL_PATH
    model = str(Path(reference.value).absolute()) if is_local else str(reference.value)
    expected = _reference_energy(backend, model, is_local=is_local)

    atoms = bulk("Si", "diamond", a=5.43)
    write(tmp_path / "POSCAR", atoms, format="vasp", direct=True)
    (tmp_path / "BCAR").write_text(f"MLP={backend}\nMODEL={model}\nDEVICE=cpu\n")
    (tmp_path / "INCAR").write_text("IBRION=-1\nNSW=0\nISIF=2\n")
    vpmdk.main(["--dir", str(tmp_path)])

    atoms.calc = vpmdk.build_calculator(vpmdk.BackendConfig(mlp=backend, model=model, device="cpu"))
    api_energy = atoms.get_potential_energy()
    for result in (atoms, read(tmp_path / "OUTCAR", format="vasp-out"), read(tmp_path / "vasprun.xml")):
        energy = result.get_potential_energy()
        assert np.isfinite(energy)
        assert energy == pytest.approx(api_energy, abs=1e-3)
        if expected is not None:
            assert energy == pytest.approx(expected, abs=1e-3)
        forces, stress = result.get_forces(), result.get_stress()
        assert forces.shape == (2, 3) and np.isfinite(forces).all()
        assert stress.shape == (6,) and np.isfinite(stress).all()
