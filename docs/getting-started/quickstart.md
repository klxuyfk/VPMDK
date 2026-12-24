# Quick Start

## 1. Prepare Input Files in the Current Directory

At minimum, VPMDK needs a `POSCAR` in the current directory. Typical runs also
include `INCAR` and `BCAR`.

```text
./
├── POSCAR
├── INCAR
└── BCAR
```

Compatibility inputs:

- `POTCAR` is optional and can affect species reconciliation and some
  compatibility-output metadata.
- `KPOINTS`, `WAVECAR`, and existing `CHGCAR` files are detected but ignored by
  the force-field run itself.

If `BCAR` is absent, VPMDK defaults to `MLP=CHGNET`.

## 2. Install One Backend

For a first run, CHGNet is the simplest path:

```bash
pip install vpmdk chgnet
```

## 3. Run a Minimal Relaxation

`INCAR`

```text
IBRION = 2
NSW = 200
EDIFFG = -0.02
ISIF = 3
```

`BCAR`

```text
MLP=CHGNET
DEVICE=cpu
```

Run:

```bash
vpmdk
```

Outputs written into the current directory:

- `CONTCAR`
- `OUTCAR`
- `OSZICAR`
- `vasprun.xml`

If you want to launch from outside the calculation directory, use
`vpmdk --dir ./calc_dir`.

## 4. Run a Single-Point Calculation

Single-point mode is selected when either:

- `IBRION < 0`, or
- `NSW <= 0`

Example:

```text
IBRION = -1
NSW = 0
ISIF = 2
```

This still writes the compatibility outputs, but no ionic motion occurs.

## 5. Run Molecular Dynamics

`INCAR`

```text
IBRION = 0
NSW = 100
POTIM = 1.0
TEBEG = 300
TEEND = 300
MDALGO = 3
LANGEVIN_GAMMA = 1.0
```

This example uses a Langevin thermostat. Omitting `MDALGO` and `SMASS`
selects NVE. For single-variable Nosé–Hoover dynamics, use `MDALGO=2` and
`SMASS=0`.

`BCAR`

```text
MLP=MACE
MODEL=/path/to/mace.model
DEVICE=cuda
```

MD writes the usual compatibility files plus `XDATCAR`. If you also set
`WRITE_LAMMPS_TRAJ=1`, VPMDK writes `lammps.lammpstrj`.

For a Prophet checkpoint, use:

```text
MLP=PROPHET
MODEL=/path/to/prophet-oame-mbd.pt
DEVICE=cuda
PROPHET_USE_KERNEL=0
```

The portable e3nn path is the default. The optional kernel path requires a
CUDA device and a `prophet-mlip[kernel]` installation.

## 6. Write CHGCAR

`WRITE_CHGCAR=1` triggers a separate charge-density prediction after the final
structure has been obtained.

```text
MLP=CHGNET
DEVICE=cpu
WRITE_CHGCAR=1
CHARGE_MLP=CHARGE3NET
CHARGE_PYTHON=/path/to/charge-env/bin/python
CHARGE_SOURCE_DIR=/path/to/charge3net
CHARGE_MODEL=/path/to/charge3net_mp.pt
```

The `CHGCAR` grid is derived from `INCAR` using `NGXF/NGYF/NGZF`, then
`NGX/NGY/NGZ`, then `ENCUT`. If `PREC` is omitted, VPMDK falls back to
`PREC=NORMAL`.

## 7. Try the Python API

The library API does not write `OUTCAR` or similar files unless you explicitly
attach compatibility observers.

```python
from ase.io import read
import vpmdk

atoms = read("POSCAR")
backend = vpmdk.BackendConfig(mlp="CHGNET", device="cpu")

sp = vpmdk.single_point(atoms, backend)
relaxed = vpmdk.relax(atoms, backend, steps=100, fmax=0.02)
md_result = vpmdk.md(
    atoms,
    vpmdk.BackendConfig(mlp="MACE", model="/path/to/model"),
    steps=20,
    temperature=300,
    thermostat="langevin",
)
```

Omitting `thermostat` selects NVE, where `temperature` sets only newly
initialized velocities.
The 20-step example shows how to call the API, and a run from a relaxed
structure can stay below the target temperature until it has equilibrated over
several inverse friction times (1 ps each at the default Langevin friction).

See [Python API](../user-guide/python-api.md) for the side-effect model and
compatibility options.

## 8. Scale a Repeated-Model Batch (Optional)

If many calculation directories use the same model, POSIX server mode can keep
the calculator resident instead of loading it once per `vpmdk` process:

```bash
vpmdk serve --dir ./model_config --daemon --idle-timeout 3600
vpmdk run --dir ./calc-001
vpmdk run --dir ./calc-002
vpmdk stop
```

Start with normal one-shot mode unless model loading is a meaningful bottleneck.
Before using the server in automation, read the
[Server Mode guide](../user-guide/server-mode.md), especially its startup BCAR,
timeout, cleanup, and security contracts.

## 9. Use the Bundled Examples

Runnable examples live under [`examples/`](https://github.com/klxuyfk/VPMDK/blob/main/examples/README.md):

- `relax_chgnet`
- `md_mace`
- `neb_nequip_vtst`
- `api_chgnet`
- `chgcar_charge3net`
- `server_batch`
- `uspex_9_4_4_si`

Those examples are the best place to see complete directory layouts and
backend-specific `BCAR` snippets.
