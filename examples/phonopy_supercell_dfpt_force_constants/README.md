# phonopy Supercell DFPT-Style FORCE_CONSTANTS

This example mirrors phonopy's VASP-DFPT workflow shape:

1. `phonopy -d --dim "2 2 2"` creates `SPOSCAR`.
2. `SPOSCAR` is used as the VPMDK `POSCAR`.
3. VPMDK runs `IBRION=8` and writes a VASP-like `dynmat/hessian` block into
   `vasprun.xml`.
4. `phonopy --fc vasprun.xml` creates `FORCE_CONSTANTS`.

VPMDK does not run electronic DFPT. In this compatibility path, `IBRION=8`
uses symmetry-reduced finite differences of ORB-backed MLP forces and writes the
mass-normalized Hessian in the location read by phonopy's VASP parser. This
example is useful when you want the same file-level workflow as the phonopy
VASP-DFPT recipe: primitive input, phonopy supercell generation, a complete
supercell calculation, and `FORCE_CONSTANTS` extraction from `vasprun.xml`.

Use `orb-v3-conservative-inf-omat` for phonons, elastic constants, and finite
differences with small displacements. It uses up to 120 neighbors within 6 Å.
VPMDK's default, `orb-v3-conservative-20-omat`, caps the neighborhood at 20 and
can truncate a coordination shell, producing spurious imaginary modes in Si.
Keep the downloaded filename so VPMDK selects the architecture from `MODEL`.

Run from the repository root:

```bash
ORB_MODEL_PATH=/path/to/orb-v3-conservative-inf-omat-20250404.ckpt \
  ./examples/phonopy_supercell_dfpt_force_constants/run.sh
```

You can override the supercell size:

```bash
ORB_MODEL_PATH=/path/to/orb-v3-conservative-inf-omat-20250404.ckpt \
  PHONOPY_DIM="3 3 3" ./examples/phonopy_supercell_dfpt_force_constants/run.sh
```

Results are copied to `output/`:

- `SPOSCAR`
- `phonopy_disp.yaml`
- `vasprun.xml`
- `FORCE_CONSTANTS`
- `OUTCAR`
- `OSZICAR`
- `CONTCAR`
- `vpmdk.log`
- `phonopy_supercell.log`
- `phonopy_fc.log`

Prerequisites:

- VPMDK importable from this checkout or installed in the active environment
- `phonopy` on `PATH`
- ORB backend dependencies available in the active Python environment
- `ORB_MODEL_PATH` pointing to the `orb-v3-conservative-inf-omat` checkpoint
- `PYTHON` may be set explicitly. If omitted, the script uses `python`.
