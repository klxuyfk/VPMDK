# BCAR Reference

## Format

`BCAR` is a simple `key=value` file.

Rules:

- keys are normalized to uppercase
- `#` and `!` start comments
- blank lines are ignored
- `NNP` is accepted as a legacy alias for `MLP`
- a line beginning with a known tag requires `=`. Other lines without `=`
  produce a warning and are ignored.

Boolean parsing for tags that expect booleans:

- true: `1`, `true`, `T`, `.TRUE.`, `.T.`, `yes`, `on`
- false: `0`, `false`, `F`, `.FALSE.`, `.F.`, `no`, `off`

Unrecognized boolean values are input errors. Unknown tags are ignored with a warning.

## Core Selection Tags

| Tag | Meaning | Default |
|-----|---------|---------|
| `MLP` | backend name | `CHGNET` |
| `NNP` | legacy alias of `MLP` | none |
| `MODEL` | checkpoint path or named model | backend-dependent |
| `DEVICE` | device hint such as `cpu`, `cuda`, `cuda:0` | auto-detected or backend default; the value is case-folded at parse (`CPU` ≡ `cpu`), matching the server's case-insensitive comparison |

### Interpretation in Server Mode

For `vpmdk serve`, the startup BCAR constructs the resident calculator. A
submitted calculation may omit `MLP`/`NNP`, `MODEL`, `DEVICE`, shared backend
tuning tags, and the force-field backend tags listed below; omission means
inheritance from the server. If a request states one of those construction
tags explicitly, its normalized value must match the resident configuration or
that request is rejected.

Output/compatibility tags, all `CHARGE_*` tags, and
`FORCE_CONSTANTS_DISPLACEMENT` remain per-request. They do not rebuild or alter
the resident force-field calculator. See
[Server Mode](../user-guide/server-mode.md#configuration-authority) for
the complete authority and mismatch behavior.

## Output and Compatibility Tags

| Tag | Meaning | Default |
|-----|---------|---------|
| `WRITE_ENERGY_CSV` | write `energy.csv` during relaxation | `0` |
| `WRITE_LAMMPS_TRAJ` | write `lammps.lammpstrj` during MD (LAMMPS `metal` units: velocities in Å/ps) | `0` |
| `LAMMPS_TRAJ_INTERVAL` | frame interval for the LAMMPS trajectory | `1` |
| `WRITE_PSEUDO_SCF` | echo pseudo electronic-step blocks into compatibility files | `0` |
| `WRITE_OSZICAR_PSEUDO_SCF` | legacy alias of `WRITE_PSEUDO_SCF` | none |
| `WRITE_CHGCAR` | run charge-density prediction after the main run | `0` |
| `WRITE_AECCAR0` | also write a frozen-core `AECCAR0` from the workdir's PAW `POTCAR` on the same grid; requires `WRITE_CHGCAR=1` | `0` |
| `FORCE_CONSTANTS_DISPLACEMENT` | VPMDK finite-difference displacement in Angstrom for `IBRION=7`/`8`; `IBRION=5`/`6` use `POTIM` instead | `0.01`; must be at least `1e-6` Angstrom and a plain number (a corrupted token such as `1D-2` is rejected, not read as its leading digits) |

An empty value for an output flag uses the default.

See
[VASP Force-Constants Compatibility](../development/force-constants.md) for the
finite-difference formula and `vasprun.xml` Hessian convention.

## Shared Backend Tuning Tags

These are interpreted by more than one backend:

| Tag | Applies to | Values |
|-----|------------|--------|
| `GRAPH_CONVERTER` | CHGNet, MatRIS | `fast`, `legacy` |
| `GRAPH_CONVERTER_ALGORITHM` | CHGNet, MatRIS | `fast`, `legacy` |
| `CHGNET_GRAPH_CONVERTER` | CHGNet | `fast`, `legacy` |
| `CHGNET_GRAPH_CONVERTER_ALGORITHM` | CHGNet | `fast`, `legacy` |
| `MATRIS_GRAPH_CONVERTER` | MatRIS | `fast`, `legacy` |
| `MATRIS_GRAPH_CONVERTER_ALGORITHM` | MatRIS | `fast`, `legacy` |

Backend-specific overrides win over the shared graph-converter tags.

## Charge-Density Tags

### Shared Charge Tags

| Tag | Meaning |
|-----|---------|
| `CHARGE_MLP` | charge backend name |
| `CHARGE_BACKEND` | legacy alias of `CHARGE_MLP` |
| `CHARGE_MODEL` | charge checkpoint or model directory |
| `CHARGE_DEVICE` | charge backend device |
| `CHARGE_SOURCE_DIR` | source checkout used by the subprocess runner |
| `CHARGE_PYTHON` | Python interpreter used by the subprocess runner |
| `CHARGE_CUTOFF` | ChargE3Net cutoff override |
| `CHARGE_MAX_PROBES_PER_BATCH` | probe batch size |

A charge configuration that can never work — no checkpoint resolvable through
`CHARGE_MODEL`/environment variables, or a `CHARGE_PYTHON` interpreter that
does not exist — is reported as an input error (exit 1 in both one-shot and
server mode), not as a retryable calculation failure.

### ChargE3Net Model-Config Tags

| Tag | Meaning |
|-----|---------|
| `CHARGE_NUM_INTERACTIONS` | number of message-passing interactions |
| `CHARGE_NUM_NEIGHBORS` | neighbor count / cutoff helper |
| `CHARGE_MUL` | multiplicity parameter |
| `CHARGE_LMAX` | maximum angular momentum |
| `CHARGE_BASIS` | basis family |
| `CHARGE_NUM_BASIS` | basis count |
| `CHARGE_SPIN` | request spin-density output |

### DeepCDP Tags

| Tag | Meaning |
|-----|---------|
| `CHARGE_DEEPCDP_METADATA` | explicit metadata JSON path |
| `CHARGE_DEEPCDP_SPECIES` | comma-separated species list |
| `CHARGE_DEEPCDP_RCUT` | SOAP cutoff |
| `CHARGE_DEEPCDP_NMAX` | SOAP radial basis size |
| `CHARGE_DEEPCDP_LMAX` | SOAP angular basis size |
| `CHARGE_DEEPCDP_SIGMA` | SOAP Gaussian width used in training, required unless supplied as `sigma` in metadata |
| `CHARGE_DEEPCDP_DENSITY_UNIT` | output unit of the checkpoint, `e/bohr3` or `e/A3`. Required unless supplied as `density_unit` in metadata. Use `e/bohr3` for upstream weights |
| `CHARGE_DEEPCDP_PERIODIC` | SOAP periodic flag |
| `CHARGE_DEEPCDP_ACTIVATION` | network activation name |
| `CHARGE_DEEPCDP_WEIGHTING_FUNCTION` | weighting function name |
| `CHARGE_DEEPCDP_WEIGHTING_R0` | weighting parameter |
| `CHARGE_DEEPCDP_WEIGHTING_C` | weighting parameter |
| `CHARGE_DEEPCDP_WEIGHTING_M` | weighting parameter |
| `CHARGE_DEEPCDP_WEIGHTING_D` | weighting parameter |

## Force-Field Backend Tags

### AtomicFlow-F

Use `MLP=ATOMICFLOW` or `MLP=ATOMICFLOW-F` with a local checkpoint file in
`MODEL`. `DEVICE` selects the PyTorch device. See
[AtomicFlow-F](backends.md#atomicflow-f).

### Matlantis

- `MATLANTIS_MODEL_VERSION` (default: pinned stable `v9.0.0`)
- `MODEL_VERSION`
- `MATLANTIS_PRIORITY` (default: `100`; valid range: 1-100)
- `PRIORITY`
- `MATLANTIS_CALC_MODE` (default: `R2SCAN` with the default `v9.0.0`
  model; when another model version is selected, its upstream default is used)
- `CALC_MODE`
- `MATLANTIS_MAX_RETRIES` (default: `10`; non-negative integer)

Model version and calculation mode are explicit defaults so a future upstream
`latest` deployment does not silently change results. Use one calculation mode
for every energy difference. Dispersion-dominated systems (adsorption, liquids,
molecular crystals, and layered materials) generally need a `*_PLUS_D3` mode.

### ORB

- `ORB_MODEL` selects the upstream architecture. With a local checkpoint or
  URL in `MODEL`, VPMDK infers the architecture only from a full registry-key
  match after removing the extension and optional `-YYYYMMDD` suffix and
  normalizing case, hyphens and underscores. Otherwise `ORB_MODEL` is required.
  An explicit value takes precedence and produces a warning if it conflicts
  with a recognized filename. See [ORB](backends.md#orb).
  A resident request using the same `MODEL` can omit `ORB_MODEL` to inherit
  the architecture loaded at startup.
- `ORB_PRECISION`
- `ORB_COMPILE` (default: `0`)

With `orb-models 0.5.5` and PyTorch 2.6.0 on CPU, Inductor can produce
incorrect ORB-v3 energies and forces when it compiles with one Torch thread.
Its FX graph cache can reuse that compiled graph in processes with other
thread counts. In VPMDK 0.5.1, set `ORB_COMPILE=false` in BCAR as a workaround.
For a resident server on 0.5.1, set it in the startup BCAR and restart the server.

Since VPMDK 0.6.0, local runs and resident servers have used the same default. Set
`ORB_COMPILE=1` in the startup BCAR to opt in on a resident server. Before
using compilation, compare energies and forces against `ORB_COMPILE=false`
on the intended model and runtime.

### Eqnorm

- `EQNORM_VARIANT`
- `EQNORM_COMPILE`

### MatRIS

- `MATRIS_TASK`

### MatterSim

- `MATTERSIM_COMPUTE_STRESS`
- `MATTERSIM_STRESS_WEIGHT`

`MODEL` may be an existing local checkpoint or a selector understood by
`MatterSimCalculator.from_checkpoint`, such as `mattersim-v1.0.0-5M`. An
explicit non-path selector is always forwarded; it cannot silently fall back
to the calculator default. Absolute/relative paths, values containing a path
separator, and checkpoint-suffixed values must exist locally. Older MatterSim
builds without `from_checkpoint` may use a declared `load_path` constructor;
otherwise named selectors fail with an explicit compatibility error.

### AlphaNet

- `ALPHANET_CONFIG`
- `ALPHANET_PRECISION`
- `ALPHANET_DTYPE`

### HIENet

- `HIENET_FILE_TYPE`

### Prophet

- `PROPHET_USE_KERNEL` (default: `0`; requires a CUDA `DEVICE` and the upstream
  `kernel` extra when enabled)
- `PROPHET_USE_COMPILE` (default: `0`)

`MODEL` must point to a local Prophet checkpoint. For example:

```text
MLP=PROPHET
MODEL=/path/to/prophet-oame-mbd.pt
DEVICE=cuda
PROPHET_USE_KERNEL=0
```

### Nequix

- `NEQUIX_BACKEND`
- `NEQUIX_USE_KERNEL`
- `NEQUIX_KERNEL`
- `NEQUIX_USE_COMPILE`
- `NEQUIX_COMPILE`
- `NEQUIX_CAPACITY_MULTIPLIER`

### SevenNet / FlashTP

- `SEVENNET_FILE_TYPE`
- `SEVENNET_MODAL`
- `SEVENNET_ENABLE_CUEQ`
- `SEVENNET_ENABLE_FLASH`
- `SEVENNET_ENABLE_OEQ`

### EquFlash / EquFlashV2

EquFlash has no backend-specific BCAR tags. Set `MODEL` to a local GGNN
EquFlash or EquFlashV2 checkpoint and select the device with `DEVICE`. The
checkpoint metadata selects the architecture through the official
`GGNN.common.calculator.UCalculator` runtime. CPU execution is
checkpoint/runtime-dependent; the validated V1 OAM checkpoint requires CUDA
because its `cuequivariance` operators have no CPU kernel. EquFlash 0.0.2 also
cannot select a nonzero logical CUDA index: use `CUDA_VISIBLE_DEVICES=N` with
`DEVICE=cuda`, rather than `DEVICE=cuda:N`. VPMDK rejects the latter instead of
silently using the wrong GPU.

### UPET

- `UPET_VERSION`
- `UPET_NON_CONSERVATIVE`
- `UPET_NEIGHBORLIST_DEVICE`
- `UPET_NL_DEVICE`

### TACE

- `TACE_DTYPE`
- `TACE_SPIN_ON`
- `TACE_NEIGHBORLIST_BACKEND`
- `TACE_FIDELITY_IDX`
- `TACE_LEVEL`

### Mena-LAM-6

| Tag | Meaning | Default |
| --- | --- | --- |
| `MENA_LOT` | Level of theory passed to Mena-Lab, such as `mp` or `matpes_r2scan` | `mp` |

The resident server compares `MENA_LOT` literally except for the case of `mp`,
so use the same spelling as at server startup.
See [Mena-LAM-6](backends.md#mena-lam-6) for checkpoint selection.

### BAM-V2

| Tag | Meaning | Default |
| --- | --- | --- |
| `BAM_V2_EDGE_CHUNK` | Nonnegative edge chunk size for the PyTorch calculator. `0` means unchunked. | `0` |

See [BAM-V2](backends.md#bam-v2) for checkpoint conversion.

### FAIRChem

- `FAIRCHEM_TASK`
- `FAIRCHEM_INFERENCE_SETTINGS`
- `FAIRCHEM_CONFIG`
- `FAIRCHEM_V1_PREDICTOR`

EquiformerV2 / eqV2 checkpoints use the FAIRChem v1/OCP path:

```text
MLP=FAIRCHEM_V1
MODEL=/path/to/eqV2_checkpoint.pt
DEVICE=cuda
```

There is no `MLP=EQUIFORMER_V2` tag. Original Equiformer V1
`graph_attention_transformer` checkpoints are not part of the documented
support surface because they depend on older OCP trainer conventions.

### EquiformerV3

- `EQUIFORMER_V3_MODULE`
- `EQUIFORMER_V3_IMPORT_MODULE`
- `FAIRCHEM_CONFIG`

### GRACE

- `GRACE_PAD_NEIGHBORS_FRACTION`
- `GRACE_PAD_ATOMS_NUMBER`
- `GRACE_MAX_RECOMPILATION`
- `GRACE_MIN_DIST`
- `GRACE_FLOAT_DTYPE`

When `MODEL` is omitted, GRACE selects `GRACE-2L-MP-r6` if it is present in
the installed foundation-model registry, or the registry's first model
otherwise. Server status and `list_backends()` report that effective choice.
An unknown non-path foundation-model name produces a warning and selects the
same effective default. A missing path-shaped value remains an error.

### DeePMD

- `DEEPMD_TYPE_MAP`
- `DEEPMD_HEAD`

For one-shot execution, omitting `DEEPMD_TYPE_MAP` lets VPMDK infer a list from
that calculation's structure. Resident server mode instead requires an
explicit `DEEPMD_TYPE_MAP` in the startup BCAR because one calculator cannot
safely retain an ordering inferred from a startup POSCAR and then process
requests with different species subsets or orderings. List elements must be in
the type-index order expected by the DeepMD model, for example:

```text
DEEPMD_TYPE_MAP=Si,O
```

DPA-family checkpoints use the DeePMD path:

```text
MLP=DEEPMD
MODEL=/path/to/dpa_checkpoint.pt
```

For DPA-4 / DPA4 / SeZM checkpoints, use a `deepmd-kit` environment that
registers the `dpa4` / `SeZM` model type. Some DeepMD environments also need
`LD_LIBRARY_PATH` to include the environment's `lib` directory so MPI-related
shared libraries are resolved consistently.

## Notes on Relative Paths

`MODEL` and most backend-local paths are resolved relative to the active run
directory because the CLI changes into the selected calculation directory
before constructing the calculator.

Server startup is the exception to that one-shot wording: an explicit relative
`MODEL` or configuration path in the startup BCAR is resolved from the
directory containing that BCAR. A request that explicitly repeats a relative
model path resolves it from the request calculation directory before VPMDK
compares it with the resident path. Prefer absolute checkpoint paths when the
startup configuration and calculations live in different directory trees.
Server startup rejects a local-path `MODEL` that does not exist, preventing a
backend's default-model fallback from disagreeing with the resident identity
reported by `vpmdk status`. For local-only backends, extensionless values are
also paths. Non-path named-model identifiers remain supported, including
slash-containing FAIRChem identifiers such as `org/model`.
The same MODEL classifier is used by one-shot builders, server startup, status,
and request compatibility checks. Except for GRACE's documented warning plus
fallback, an explicit MODEL is never changed to the default. Unknown
static-registry names, rejected upstream registry names, missing checkpoints
for local-only selectors, and empty loader results fail explicitly. Backends
whose upstream runtime resolves opaque selectors (MatterSim, all FAIRChem v2
aliases, FAIRChem v1/OCP, and Nequix when `URLS` metadata is absent) receive the
exact explicit name and are responsible for accepting or rejecting it.
MatGL's `M3GNet-PES-MatPES-PBE-2025.2` default is also a named upstream model and is
not resolved relative to the BCAR directory. Other MatGL registry names are
also preserved as opaque model identities and loaded verbatim. Values that are
absolute, explicitly relative, have a checkpoint suffix, contain a path
separator, or already exist are normally treated as filesystem paths. Existing
local paths preserve their lexical spelling for the loader, including symlinks,
while server comparison uses their canonical real path. Matlantis model versions
are always opaque strings. Both FAIRChem generations may delegate unresolved
path-like selectors to their upstream loaders; MatterSim delegates only
non-path preset names. The legacy
`m3gnet` fallback uses its own bundled default only when `MODEL` is omitted;
explicit legacy values must resolve to readable local files and are never
replaced with that default after a load failure.

Charge-environment paths are a special case: relative `CHARGE_*` paths are
handled differently depending on how they are provided:

- explicit `CHARGE_PYTHON`, `CHARGE_SOURCE_DIR`, and `CHARGE_MODEL` values in
  `BCAR` are used as written, so when you use `--dir` they are interpreted
  relative to the selected calculation directory
- environment-variable fallbacks are resolved against the caller's original
  shell working directory

This means that:

```bash
vpmdk --dir /other/location
```

does not make this `BCAR` entry relative to the shell that launched `vpmdk`:

```text
CHARGE_PYTHON=./env/bin/python
```

For that use case, prefer an absolute path or an environment-variable fallback.

## ALIGNN-FF

Select `MLP=ALIGNN`. `MODEL` defaults to `alignn_ff_mptrj`; it also accepts an
upstream force-field registry name, a directory with `best_model.pt` and
`config.json`, or a checkpoint file with a sibling `config.json`. `DEVICE`
accepts the usual PyTorch device strings. No ALIGNN-specific BCAR tags are
required. See the [backend reference](backends.md#alignn-ff).

## MACE-SOYO

| Tag | Meaning | Default |
|-----|---------|---------|
| `MLP` | select `MACE_SOYO` | none |
| `MODEL` | required local `.pth` checkpoint (direct inference) or `.pt2` package (AOTI) | none |
| `DEVICE` | NVIDIA CUDA device; CPU is rejected | auto-detected CUDA when available |
| `MACE_SOYO_HEAD` | case-sensitive checkpoint/package head name | single-head inference |
| `MACE_SOYO_CUEQ_METHOD` | `native` or `naive` for direct checkpoints; `naive` uses PyTorch operations on CUDA | `native` |

Head and method are resident construction settings. `.pt2` fixes its method
at export, so a runtime `naive` override is rejected for that format.
See the [backend reference](backends.md#mace-soyo).
