from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from ase.io import read
from pymatgen.io.vasp import Incar

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-vpmdk")

import vpmdk
import vpmdk.compat.vasp as vasp_compat


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict the Si charge grid with DeepCDP.")
    parser.add_argument("--output", type=Path, default=HERE / "api_CHGCAR")
    args = parser.parse_args()
    atoms = read(HERE / "POSCAR")
    incar = Incar.from_file(HERE / "INCAR")

    model_path = os.environ.get("VPMDK_DEEPCDP_MODEL") or os.environ.get("VPMDK_CHARGE_MODEL")
    result = vpmdk.predict_charge_density(
        atoms,
        incar=incar,
        reference=atoms,
        backend="DEEPCDP",
        model_path=model_path,
        device="cpu",
        charge_species=("Si",),
        soap_rcut=10,
        soap_nmax=5,
        soap_lmax=5,
        soap_sigma=1,
        density_unit="e/bohr3",
        soap_periodic=True,
        activation="relu",
        weighting={"function": "poly", "r0": 3, "c": 4, "m": 2},
    )

    output_path = args.output
    vasp_compat.write_chgcar(
        output_path,
        atoms,
        result.density,
        spin_density=result.spin_density,
    )

    print(f"backend={result.backend}")
    print(f"grid_shape={result.grid_shape}")
    print(f"density_shape={result.density.shape}")
    print(f"wrote={output_path.name}")


if __name__ == "__main__":
    main()
