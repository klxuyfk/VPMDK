# VPMDK

[![PyPI](https://img.shields.io/pypi/v/vpmdk.svg)](https://pypi.org/project/vpmdk/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20236617.svg)](https://doi.org/10.5281/zenodo.20236617)

VPMDK (*VASP-Protocol Machine-learning Dynamics Kit*) runs machine-learning
interatomic potentials such as CHGNet, MACE, SevenNet, and ORB from VASP-style
`POSCAR` and `INCAR` inputs or through a common ASE Python API. A `BCAR` file
selects the backend and model. The CLI writes `OUTCAR`, `OSZICAR`, `CONTCAR`,
and `vasprun.xml` for workflows that use those files.

Use VPMDK when you already have a VASP-based workflow — input directories, job scripts, or tools that launch VASP or read its output files, such as USPEX, VTST scripts, and phonopy — and want to run it with a machine-learning potential instead of DFT, without rewriting it. It does not reproduce VASP's electronic structure: results are only as accurate as the chosen model, so check key values against DFT.

```bash
python -m pip install vpmdk chgnet
```

Run VPMDK from the directory containing your `POSCAR`.

```bash
vpmdk
```

With only a `POSCAR`, VPMDK runs a single-point calculation with the default
CHGNet backend. Use `INCAR` to select relaxation or molecular dynamics and
`BCAR` to change the model or backend.

- Generate force sets or force constants for [phonopy](https://github.com/klxuyfk/VPMDK/blob/main/examples/phonopy_vasp_finite_difference/README.md).
- Run [VTST-style NEB](https://github.com/klxuyfk/VPMDK/tree/main/examples/neb_nequip_vtst) or a [USPEX 9.4.4 relaxation](https://github.com/klxuyfk/VPMDK/blob/main/examples/uspex_9_4_4_si/README.md).
- Predict a `CHGCAR` with an optional charge-density model and pass it to [Bader analysis](https://github.com/klxuyfk/VPMDK/blob/main/examples/bader_chgcar_charge3net/README.md).
- Reuse a loaded model between short calculations with the [resident server](https://klxuyfk.github.io/VPMDK/user-guide/server-mode/).

VPMDK runs independently of VASP. Its optional POTCAR-based frozen-core
export uses PAW data you supply. VASP is a trademark of VASP Software GmbH.
VPMDK is an independent project with no affiliation with VASP Software GmbH.

## Supported Backends

Force-field backends are CHGNet, ALIGNN-FF, MatGL / M3GNet, MACE, MACE-SOYO,
Prophet, AtomicFlow-F, MatterSim, Matlantis, Eqnorm, MatRIS, AlphaNet, HIENet,
Nequix, SevenNet / FlashTP, BAM-MP-core / BAM-MP-DeNS, BAM-V2, HyFF, Mena-LAM-6,
Möbius OAM, ILMlip, NequIP, Allegro, ORB, UPET, TACE, EquFlash / EquFlashV2,
EquiformerV3, FAIRChem v1/OCP and v2 (including UMA and eSEN), GRACE, and
DeePMD-kit.

See the [force-field backend table](https://klxuyfk.github.io/VPMDK/reference/backends/#force-field-backends)
for default models, `MODEL` settings, and aliases.

Backends and weights have their own terms, including noncommercial licenses
listed in the [backend license reference](https://klxuyfk.github.io/VPMDK/reference/backends/#backend-and-model-licenses).

Optional charge-density integrations include ChargE3Net, DeepDFT, and
DeepCDP. Actual availability depends on the packages and model files installed
in your environment. See the [backend reference](https://klxuyfk.github.io/VPMDK/reference/backends/)
for model requirements, aliases, defaults, and backend-specific caveats.

## Installation

```bash
pip install vpmdk
pip install chgnet  # example backend
```

For development from a checkout:

```bash
pip install -e .
```

See the [installation guide](https://klxuyfk.github.io/VPMDK/getting-started/installation/) for backend
environments and optional dependencies.

## CLI Quick Start

Create a calculation directory containing at least `POSCAR`. For example:

```text
calc/
├── POSCAR
├── INCAR
└── BCAR
```

`INCAR`:

```text
IBRION = 2
NSW = 200
EDIFFG = -0.02
ISIF = 3
```

`BCAR`:

```text
MLP=CHGNET
DEVICE=cpu
```

Enter the calculation directory and run VPMDK.

```bash
cd ./calc
vpmdk
```

To run from the parent directory, use `vpmdk --dir ./calc`.

The CLI supports selected `INCAR` tags for single points, relaxation, fixed-cell
MD, NEB, and finite-displacement phonons. Check the
[INCAR reference](https://klxuyfk.github.io/VPMDK/reference/incar-tags/) before
reusing a VASP input deck. The CLI defaults to CHGNet when `BCAR` is omitted.
The [BCAR reference](https://klxuyfk.github.io/VPMDK/reference/bcar-tags/) lists
options for selecting and configuring the backend.

VPMDK-generated `OUTCAR` files can be read with ASE's `vasp-out` reader and
pymatgen's `Outcar` parser. For `PSTRESS` and energy conventions, see the
[INCAR reference](https://klxuyfk.github.io/VPMDK/reference/incar-tags/#pressure-and-energy-output).

## Python API

```python
from ase.io import read
import vpmdk

atoms = read("POSCAR")
backend = vpmdk.BackendConfig(mlp="CHGNET", device="cpu")

result = vpmdk.single_point(atoms, backend)
relaxed = vpmdk.relax(atoms, backend, steps=200, fmax=0.02)
md_result = vpmdk.md(atoms, backend, temperature=300, steps=100, thermostat="langevin")
```

Omitting `thermostat` selects NVE, where `temperature` sets only newly
initialized velocities.
The 100-step example shows how to call the API, and a run from a relaxed
structure can stay below the target temperature until it has equilibrated over
several inverse friction times (1 ps each at the default Langevin friction).

The Python API does not write VASP compatibility files by default. See the
[Python API guide](https://klxuyfk.github.io/VPMDK/user-guide/python-api/) and
[API reference](https://klxuyfk.github.io/VPMDK/reference/api-reference/).

## Optional Server Mode

For batches that repeatedly use the same model, POSIX systems can keep one
calculator resident in CPU or GPU memory:

```bash
vpmdk serve --dir ./model_config --daemon --idle-timeout 3600
vpmdk run --dir ./calc
vpmdk stop
```

One server processes calculations serially. Read the
[Server Mode guide](https://klxuyfk.github.io/VPMDK/user-guide/server-mode/) before using it in an
automated or shared-system workflow.

## Documentation and Examples

- [Documentation index](https://klxuyfk.github.io/VPMDK/)
- [Quick start](https://klxuyfk.github.io/VPMDK/getting-started/quickstart/)
- [CLI workflows](https://klxuyfk.github.io/VPMDK/user-guide/cli-workflows/)
- [FAQ](https://klxuyfk.github.io/VPMDK/user-guide/faq/)
- [Python API](https://klxuyfk.github.io/VPMDK/user-guide/python-api/)
- [Backend reference](https://klxuyfk.github.io/VPMDK/reference/backends/)
- [Runnable examples](https://github.com/klxuyfk/VPMDK/blob/main/examples/README.md)
- [Report a bug](https://github.com/klxuyfk/VPMDK/issues/new/choose)

## About the name

VPMDK stands for *VASP-Protocol Machine-learning Dynamics Kit*. The name comes
from “VasP-MoDoKi”. In Japanese, *modoki* (もどき) describes something that looks
like the real thing but is not. VPMDK works with VASP-style files, but it is
not VASP.

## Citation

Cite the [Zenodo archive](https://doi.org/10.5281/zenodo.20236617) for VPMDK
and the papers for the potentials you used. For reproducibility, select the
archived release you ran.

## License

VPMDK is distributed under the BSD 3-Clause License. See [LICENSE](https://github.com/klxuyfk/VPMDK/blob/main/LICENSE).
