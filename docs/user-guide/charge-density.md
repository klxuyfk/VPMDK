# Charge Density and CHGCAR

## Overview

VPMDK separates force-field execution from charge-density prediction. The main
run can use one environment and backend, while `CHGCAR` generation can use a
different interpreter and model stack.

Supported charge backends:

- `CHARGE3NET`
- `DEEPDFT`
- `DEEPCDP`

The CLI enables this path through:

```text
WRITE_CHGCAR=1
```

and then forwards charge options from `BCAR` into `predict_charge_density()`.

## Grid Selection

When `grid_shape` is not passed explicitly, VPMDK derives a VASP-like fine FFT
grid from `INCAR`.

Priority order:

1. `NGXF`, `NGYF`, `NGZF`
2. `NGX`, `NGY`, `NGZ`
3. `ENCUT`

`PREC` is optional in the derived-grid path. When it is omitted, VPMDK uses
`PREC=NORMAL`. `ENCUT` is only required when VPMDK has to derive missing coarse
grid dimensions rather than taking a complete `NGX/NGY/NGZ` triplet directly.

Recognized `PREC` aliases:

- `LOW`, `L`
- `MEDIUM`, `M`
- `NORMAL`, `N`
- `HIGH`, `H`
- `ACCURATE`, `A`
- `SINGLE`, `S`
- `SINGLEN`, `SN`

Current multipliers:

- `LOW`, `MEDIUM`, `NORMAL`: coarse factor `1.5`, fine multiplier `2.0`
- `HIGH`, `ACCURATE`: coarse factor `2.0`, fine multiplier `2.0`
- `SINGLE`, `SINGLEN`: coarse factor `1.5`, fine multiplier `1.0`

The implementation rounds up to even smooth FFT sizes whose largest prime
factor does not exceed 7.

## BCAR Tags

Core charge tags:

| Tag | Meaning |
|-----|---------|
| `WRITE_CHGCAR` | Enable final `CHGCAR` writing |
| `WRITE_AECCAR0` | Write an optional frozen-core `AECCAR0` with `CHGCAR` |
| `CHARGE_MLP` | Primary charge-backend selector |
| `CHARGE_BACKEND` | Legacy alias of `CHARGE_MLP` |
| `CHARGE_MODEL` | Checkpoint path or model directory |
| `CHARGE_DEVICE` | Charge inference device |
| `CHARGE_SOURCE_DIR` | Source checkout used by the runner |
| `CHARGE_PYTHON` | Python executable used by the runner |
| `CHARGE_CUTOFF` | ChargE3Net cutoff override |
| `CHARGE_MAX_PROBES_PER_BATCH` | Probe batch size |

ChargE3Net model-config tags:

- `CHARGE_NUM_INTERACTIONS`
- `CHARGE_NUM_NEIGHBORS`
- `CHARGE_MUL`
- `CHARGE_LMAX`
- `CHARGE_BASIS`
- `CHARGE_NUM_BASIS`
- `CHARGE_SPIN`

DeepCDP tags:

- `CHARGE_DEEPCDP_METADATA`
- `CHARGE_DEEPCDP_SPECIES`
- `CHARGE_DEEPCDP_RCUT`
- `CHARGE_DEEPCDP_NMAX`
- `CHARGE_DEEPCDP_LMAX`
- `CHARGE_DEEPCDP_SIGMA`
- `CHARGE_DEEPCDP_DENSITY_UNIT`
- `CHARGE_DEEPCDP_PERIODIC`
- `CHARGE_DEEPCDP_ACTIVATION`
- `CHARGE_DEEPCDP_WEIGHTING_FUNCTION`
- `CHARGE_DEEPCDP_WEIGHTING_R0`
- `CHARGE_DEEPCDP_WEIGHTING_C`
- `CHARGE_DEEPCDP_WEIGHTING_M`
- `CHARGE_DEEPCDP_WEIGHTING_D`

## Environment Variable Precedence

The runtime resolves charge paths in this order:

1. explicit function arguments / BCAR tags
2. backend-specific environment variables
3. generic environment variables
4. backend-specific fallbacks

Generic variables:

- `VPMDK_CHARGE_PYTHON`
- `VPMDK_CHARGE_SOURCE_DIR`
- `VPMDK_CHARGE_MODEL`

Backend-specific variables:

- ChargE3Net:
  `VPMDK_CHARGE3NET_PYTHON`,
  `VPMDK_CHARGE3NET_SOURCE_DIR`,
  `VPMDK_CHARGE3NET_MODEL`
- DeepDFT:
  `VPMDK_DEEPDFT_PYTHON`,
  `VPMDK_DEEPDFT_SOURCE_DIR`,
  `VPMDK_DEEPDFT_MODEL`
- DeepCDP:
  `VPMDK_DEEPCDP_PYTHON`,
  `VPMDK_DEEPCDP_SOURCE_DIR`,
  `VPMDK_DEEPCDP_MODEL`

Path resolution detail:

- if a path is absolute, it is used directly
- explicit `CHARGE_PYTHON`, `CHARGE_SOURCE_DIR`, and `CHARGE_MODEL` values are
  used as written; in CLI runs they therefore behave like paths relative to the
  active calculation directory, including when a different one is selected with
  `--dir`
- environment-variable fallbacks are resolved against the original caller
  working directory through `VPMDK_CHARGE_ENV_BASE_DIR`

## ChargE3Net

Minimal example:

```text
WRITE_CHGCAR=1
CHARGE_MLP=CHARGE3NET
CHARGE_PYTHON=/path/to/env/bin/python
CHARGE_SOURCE_DIR=/path/to/charge3net
CHARGE_MODEL=/path/to/charge3net_mp.pt
```

Behavior:

- if `CHARGE_MODEL` is missing and `CHARGE_SOURCE_DIR/models/charge3net_mp.pt`
  exists, that checkpoint is used automatically
- `CHARGE_DEVICE` defaults to the runner's auto-detected device
- `CHARGE_SPIN=1` requests spin-density prediction when the checkpoint supports it
- inference folds a copy of the coordinates into the cell along periodic axes
- result metadata reports the resolved model path and effective model config

## DeepDFT

Minimal example:

```text
WRITE_CHGCAR=1
CHARGE_MLP=DEEPDFT
CHARGE_PYTHON=/path/to/env/bin/python
CHARGE_SOURCE_DIR=/path/to/DeepDFT
CHARGE_MODEL=/path/to/deepdft-model-dir
```

`CHARGE_MODEL` should resolve to a directory containing DeepDFT artifacts such
as `arguments.json` and `best_model.pth`. Passing `best_model.pth` directly is
also accepted; VPMDK normalizes that to the parent directory.

Probe neighbors are computed directly between grid points and periodic atom
images, avoiding the unnecessary grid-point pairs that made dense grids slow.
Temporary distance arrays are processed in bounded blocks; triclinic cells,
mixed periodicity, and coordinates outside the cell are supported.

Published DeepDFT checkpoints include training metadata, so VPMDK explicitly
loads them with `weights_only=False` (with compatibility for older PyTorch).
Use trusted model checkpoints and source code for `CHARGE_MODEL` and
`CHARGE_SOURCE_DIR`.

## DeepCDP

SOAP descriptors query atomic neighbors at the probe centers without adding
probes as atoms. Descriptor generation and inference run in probe batches.
As with DeepDFT and ChargE3Net, load only trusted checkpoints: VPMDK uses
`weights_only=False` to support checkpoints containing training metadata,
with a fallback for older PyTorch versions.

Complete example without relying on metadata inference:

```text
WRITE_CHGCAR=1
CHARGE_MLP=DEEPCDP
CHARGE_PYTHON=/path/to/env/bin/python
CHARGE_MODEL=/path/to/model.pt
CHARGE_DEEPCDP_SPECIES=O,H
CHARGE_DEEPCDP_RCUT=5.0
CHARGE_DEEPCDP_NMAX=4
CHARGE_DEEPCDP_LMAX=4
CHARGE_DEEPCDP_SIGMA=0.5
CHARGE_DEEPCDP_DENSITY_UNIT=e/bohr3
CHARGE_DEEPCDP_PERIODIC=1
CHARGE_DEEPCDP_ACTIVATION=relu
CHARGE_DEEPCDP_WEIGHTING_FUNCTION=poly
CHARGE_DEEPCDP_WEIGHTING_R0=1.5
CHARGE_DEEPCDP_WEIGHTING_C=2
CHARGE_DEEPCDP_WEIGHTING_M=2
```

At minimum, a DeepCDP setup needs either:

- metadata that already provides species, activation, SOAP configuration, and
  `density_unit`, or
- explicit `CHARGE_DEEPCDP_SPECIES`, `CHARGE_DEEPCDP_RCUT`,
  `CHARGE_DEEPCDP_NMAX`, `CHARGE_DEEPCDP_LMAX`, `CHARGE_DEEPCDP_SIGMA`,
  `CHARGE_DEEPCDP_DENSITY_UNIT`, and `CHARGE_DEEPCDP_ACTIVATION` tags.

Use the SOAP width and weighting from the checkpoint's training configuration.
Set `e/bohr3` for upstream weights trained on CP2K cube densities and `e/A3`
for weights trained on densities already in electrons per cubic ångström.
VPMDK requires both a unit and a sigma before starting the force-field run and
reports the effective SOAP settings and checkpoint unit during inference.
`CHARGE_DEEPCDP_PERIODIC` optionally overrides the structure's periodicity.

Metadata handling:

- if `CHARGE_DEEPCDP_METADATA` is set, that file is used
- otherwise VPMDK looks next to the checkpoint for:
  `deepcdp_config.json`, `metadata.json`, or `config.json`
- `VPMDK_DEEPCDP_METADATA` is also supported

Explicit tags can supply missing metadata or override its values.

## Frozen-Core Reference for Bader Analysis

In a calculation directory that writes `CHGCAR`, set `WRITE_AECCAR0=1` in
`BCAR` and supply the matching PAW `POTCAR`. Its datasets must follow the
POSCAR ion groups. VPMDK checks the PAW hash prefixes in VASP 6 POSCAR files
against the hashes available in `POTCAR`. Use datasets with a core/valence
partition appropriate for the charge model, including its treatment of
semicore electrons. VPMDK writes
the frozen-core density on the same final structure and grid as `CHGCAR`.
In CLI and resident-server runs, VPMDK omits the `Selective dynamics` line,
coordinate flags, and velocities from `CHGCAR` and `AECCAR0` headers for
compatibility with `chgsum.pl` and Bader.
The constraints still apply to the calculation. This option requires
`WRITE_CHGCAR=1` and is available in both CLI and resident-server mode.
NEB image-directory runs do not support it.

VPMDK truncates each radial grid after the first sample beyond the last point
where the frozen-core density magnitude exceeds 10⁻¹⁰ electrons/Å³. Sampling
is limited to ten billion samples across the per-atom search boxes and one
million tiles, including periodic images. For a fixed geometry, VPMDK checks this
limit before calculation. For fixed-cell MD and relaxation, it checks the
minimum work before calculation and validates the final positions before
charge prediction. For variable-cell relaxation, VPMDK checks only the final
structure. The work depends on the FFT grid resolution and the extent of the
frozen cores in the chosen `POTCAR`. If it exceeds the limit, use a coarser FFT
grid or a smaller system.

VPMDK writes `CHGCAR` and then `AECCAR0` directly in the work directory.
Output symlinks are followed. Choose their targets carefully, as VPMDK
does not check path aliases or the contents of existing outputs. Use one
writer per work directory. There is no locking, atomic pair update,
rollback, backup, or `SIGTERM` deferral. A failed or interrupted run
can leave incomplete or mixed outputs.

If `WRITE_CHGCAR=1` is used alone and an `AECCAR0` entry already exists,
VPMDK warns and continues. If the structure or grid changed, refresh
`AECCAR0` before using it as a Bader reference.

With the VTST `chgsum.pl` script and Henkelman Bader installed, build the
reference and run the analysis. Bader 1.05 can stop with
`Divide by zero in matrix inverse` when reading CHGCAR files written by ASE
or another writer. Use the files from the VPMDK export below.

```bash
chgsum.pl AECCAR0 CHGCAR
bader CHGCAR -ref CHGCAR_sum
```

The sum defines the Bader basins, and the predicted valence density in
`CHGCAR` is integrated over those basins. The sum approximates the all-electron
reference because it uses an ML valence density instead of a reconstructed
`AECCAR2`. Refine `NGXF`, `NGYF`, and `NGZF` until the integrated core charge and
Bader charges converge. Larger grids can be necessary to resolve density
near a nucleus.

Frozen-core density can restore missing nuclear maxima in a valence-only
reference. Genuine non-nuclear maxima can persist after adding it. More
Bader maxima than atoms is a reason to inspect the basins for non-nuclear
maxima. In the example, `bader.log` lists the count as
`NUMBER OF BADER MAXIMA FOUND`. A matching count alone cannot establish where
the maxima are.

See the [Bader example](https://github.com/klxuyfk/VPMDK/blob/main/examples/bader_chgcar_charge3net/README.md)
for an executable workflow.

## Python API

`predict_charge_density()` accepts either:

- `grid_shape=(nx, ny, nz)`, or
- `incar=...` plus `reference=...`

If both `grid_shape` and `incar` are omitted, the call fails.

Returned object:

- `density`: 3D charge-density array in electrons per cubic ångström
- `spin_density`: optional 3D spin-density array
- `grid_shape`
- `backend`
- `metadata`

`predict_charge_density()` accepts `soap_sigma` and `density_unit` for DeepCDP,
with the same choices as the BCAR tags. The effective DeepCDP settings are in
`metadata["model_config"]`.

`charge_density()` is a backwards-compatible alias.

## Writing CHGCAR

`vpmdk.compat.vasp.write_chgcar(path, atoms, density, spin_density=None)` writes a VASP-like
volumetric file using ASE's `VaspChargeDensity`.
Writing CHGCAR reports the integrated electron count and warns if it is
non-finite or non-positive.

Constraints:

- `density` must be 3D
- `spin_density`, if provided, must match the same shape

Current limitation:

- PAW augmentation occupancies are not reconstructed
- the file is suitable for visualization and analysis, not as a full-fidelity
  DFT restart artifact
