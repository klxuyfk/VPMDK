# API Reference

## Module-Level Entry Points

All public symbols are re-exported through `vpmdk`.

## Calculator Construction

### `get_calculator(...)`

Builds and returns an ASE calculator from:

- a `BackendConfig`

Accepted high-level arguments:

| Argument | Meaning | Default |
|----------|---------|---------|
| `backend` | `BackendConfig` | required |
| `structure` | optional pymatgen structure for backends that benefit from it | `None` |

### `build_calculator(...)`

Same purpose as `get_calculator(...)`, but intended as the explicit new API
entry point built on top of `BackendConfig`.

## Execution Functions

### `single_point(atoms, ...) -> SinglePointResult`

Runs one energy/forces evaluation, plus stress when exposed by the calculator.
The three execution functions update the supplied `Atoms` in place.
`result.atoms` is a snapshot at return time with the same calculator attached.

Key parameters:

| Parameter | Meaning | Default |
|-----------|---------|---------|
| `atoms` | ASE atoms object | required |
| `backend` | `BackendConfig` | `None` |
| `calculator` | prebuilt calculator or calculator wrapper | `None` |
| `structure` | optional pymatgen structure | `None` |
| `config` | `SinglePointConfig` | `SinglePointConfig()` |
| `observer` | one observer or iterable of observers | `None` |
| `compatibility` | `vpmdk.compat.vasp.VaspCompatConfig` | `None` |

### `relax(atoms, ...) -> RelaxResult`

Runs a BFGS-based geometry optimization.

Convenience arguments when `config` is omitted:

| Parameter | Default |
|-----------|---------|
| `steps` | `200` |
| `fmax` | `0.02` |
| `relax_cell` | `False` |
| `pressure_kbar` | `None` |
| `energy_tolerance` | `None` |

Derived defaults:

- compatibility metadata uses `ISIF=2` when `relax_cell=False`
- compatibility metadata uses `ISIF=3` when `relax_cell=True`

Special semantics:

- `steps=0` is valid and returns one fallback step with `converged=False`

### `md(atoms, ...) -> MDResult`

Runs molecular dynamics through ASE.

Convenience arguments when `config` is omitted:

| Parameter | Default |
|-----------|---------|
| `temperature` | `300.0` |
| `steps` | `1000` |
| `timestep` | `1.0` fs |
| `thermostat` | `nve` |
| `temperature_end` | `None` |
| `thermostat_kwargs` | `{}` |
| `smass` | `None` |
| `initialize_velocities` | `None` |

Special semantics:

- `steps=0` is valid and behaves like a single-point evaluation of the current
  structure without advancing dynamics
- `advanced=False` marks that fallback step
- `initialize_velocities=None` keeps nonzero input velocities and initializes
  an all-zero state from `temperature`. Use `True` to always reinitialize, as
  in 0.6.1 and earlier, or `False` to keep the supplied state even at rest
- `nose_hoover` and `nose_hoover_chain` require positive `temperature` and
  `temperature_end` values
- `thermostat_kwargs` accepts thermostat-specific keys such as
  `ANDERSEN_PROB`, `LANGEVIN_GAMMA`, `CSVR_PERIOD`, `NHC_NCHAINS`, and
  `NHC_PERIOD`

## Charge-Density Functions

### `predict_charge_density(...) -> ChargeDensityResult`

Parameters are grouped into:

- grid selection: `grid_shape`, `incar`, `reference`
- backend selection: `backend`, `model_path`, `device`, `source_dir`, `python_executable`
- ChargE3Net options: `cutoff`, `num_interactions`, `num_neighbors`, `mul`,
  `lmax`, `basis`, `num_basis`, `spin`
- generic batching: `max_probes_per_batch`
- DeepCDP options: `metadata_path`, `charge_species`, `soap_rcut`,
  `soap_nmax`, `soap_lmax`, `soap_sigma`, `soap_periodic`, `activation`,
  `weighting`, `density_unit`. Set `soap_sigma` and `density_unit` explicitly
  or provide `sigma` and `density_unit` in the metadata JSON. Returned density
  is in electrons per cubic ångström. DeepCDP includes the effective settings
  under `metadata["model_config"]`.

### `charge_density(...)`

Backward-compatible alias of `predict_charge_density(...)`.

### `determine_vasp_fft_grid(reference, incar) -> tuple[int, int, int]`

Moved under `vpmdk.compat.vasp.determine_vasp_fft_grid(...)`.

Returns the fine FFT grid derived from VASP-like `INCAR` tags.

### `write_chgcar(path, atoms, density, spin_density=None) -> None`

Moved under `vpmdk.compat.vasp.write_chgcar(...)`.

Writes a VASP-like `CHGCAR` from one or two 3D arrays.

## Capability Helpers

### `list_backends() -> list[BackendSpec]`

Returns known backend entry points, their default models when declared, whether
they support explicit structure input, their capability metadata, and a
best-effort `available` flag based on import/runtime checks.

### `get_backend_capabilities(config_or_name, **backend_kwargs) -> BackendCapabilities`

Returns capability metadata, including configuration-sensitive values such as
the reduced force/stress capability of `MATRIS_TASK=e`.

- `mixed_pbc` indicates support for structures with a mix of periodic and nonperiodic axes.
- `stress_requires_full_pbc` indicates that stress requires periodicity along all three axes.
- `stress_requires_pbc` indicates that stress requires at least one periodic direction.
- `stress_requires_volume` indicates that stress requires a positive cell volume.

## Config Objects

### `BackendConfig`

Fields:

| Field | Type | Default |
|-------|------|---------|
| `mlp` | `str` | `CHGNET` |
| `model` | `str | None` | `None` |
| `device` | `str | None` | `None` |
| `options` | `dict[str, Any]` | `{}` |

Behavior:

- `mlp` is uppercased and must not be empty
- option keys are normalized to uppercase BCAR-style names
- `to_legacy_tags()` converts values into the existing string-based internal tag format

Class helpers:

- `from_mapping(...)`
- `with_options(...)`

### `SinglePointConfig`

| Field | Meaning | Default |
|-------|---------|---------|
| `compat` | `vpmdk.compat.vasp.VaspSinglePointConfig \| None` | `None` |

### `RelaxConfig`

| Field | Default | Notes |
|-------|---------|-------|
| `steps` | `200` | non-negative integer |
| `fmax` | `0.02` | force criterion in eV/Ang |
| `relax_cell` | `False` | upgrades default `isif` to `3` |
| `pressure_kbar` | `None` | mapped to ASE scalar pressure |
| `energy_tolerance` | `None` | threshold for the change in ionic energy in eV, using `E + PV` for variable-volume relaxation under pressure |
| `compat` | `vpmdk.compat.vasp.VaspRelaxConfig \| None` | advanced compatibility metadata |

### `MDConfig`

| Field | Default |
|-------|---------|
| `steps` | `1000` |
| `temperature` | `300.0` |
| `timestep_fs` | `1.0` |
| `thermostat` | `nve` |
| `temperature_end` | `None` |
| `thermostat_kwargs` | `{}` |
| `smass` | `None` |
| `initialize_velocities` | `None` |
| `compat` | `vpmdk.compat.vasp.VaspMDConfig \| None` |

Computed property:

- `effective_mdalgo`: explicit `mdalgo` when set, otherwise the value derived
  from `thermostat`

With `thermostat="nve"`, supplying `temperature_end` rescales velocities
toward the target during the run. INCAR NVE leaves velocities unscaled by `TEEND`.

Nose-Hoover chain notes:

- The Python API interprets `smass` as a damping time in fs. The INCAR
  `SMASS` tag instead selects a velocity mode or specifies a Nosé mass in amu.
- `NHC_PERIOD` is interpreted in MD steps and multiplied by `timestep_fs`
  before ASE receives the damping time
- `NHC_NCHAINS=0` is VASP's NVE switch-off mode; use `thermostat="nve"` or
  `MDALGO=0` instead

## Resident Server Client

Import the synchronous, standard-library-only client without loading the
calculation runtime:

```python
from vpmdk_client import VPMDKClient
```

### `VPMDKClient(socket_path=None, connect_timeout=2.0)`

`socket_path` follows the CLI resolution order: explicit value,
`VPMDK_SOCKET`, then the per-user default.

- `run(workdir=".", *, timeout=0.0, log_callback=None, event_callback=None)`
  submits one calculation and returns its successful terminal event.
- `status(*, timeout=2.0)` returns the server status object.
- `stop(*, force=False, timeout=60.0)` requests shutdown and returns the
  accepted shutdown event.

Positive timeouts cover the complete request exchange. A timed-out client does
not cancel work already accepted by the server. Methods are synchronous and do
not start a server or fall back to one-shot execution.

Client exceptions derive from `VPMDKClientError`:

- `ServerConnectionError` and `ProtocolError`
- `ClientTimeoutError`
- `RemoteCalculationError`, including `RemoteInputError` and
  `RemoteBackendMismatch`

Use [Server Mode](../user-guide/server-mode.md) for lifecycle, configuration,
queueing, and security behavior. The low-level server class and protocol helpers
are implementation-oriented; the CLI and `VPMDKClient` are the supported
lifecycle interfaces.

## Compatibility Types

### `vpmdk.compat.vasp.VaspCompatConfig`

| Field | Default |
|-------|---------|
| `enabled` | `True` |
| `write_pseudo_scf` | `False` |
| `write_contcar` | `True` |
| `write_xdatcar` | `False` |
| `write_lammps_traj` | `False` |
| `lammps_traj_interval` | `1` |
| `lammps_traj_path` | `lammps.lammpstrj` |
| `neb_mode` | `False` |
| `neb_prev_positions` | `None` |
| `neb_next_positions` | `None` |
| `pstress_kbar` | `None` |

When `pstress_kbar` is unset, `relax()` uses the relaxation's `pressure_kbar`
for compatibility output. An explicit `pstress_kbar` overrides the reported
pressure and enthalpy.

### `RunContext`

Observer-facing execution metadata:

- `mode`
- `ibrion`
- `isif`
- `potim`
- `mdalgo`
- `vasp_compat`

## Result Objects

### `SinglePointResult`

Extends `CalculationResult`:

- `atoms`
- `calculator`
- `potential_energy`
- `forces`
- `stress`

### `RelaxResult`

Adds:

- `steps: list[RunStep]`
- `converged: bool | None`

### `MDResult`

Adds:

- `steps: list[RunStep]`

### `ChargeDensityResult`

Fields:

- `atoms`
- `density`
- `grid_shape`
- `backend`
- `spin_density`
- `metadata`

## Metadata Models

### `BackendCapabilities`

Fields:

- `energy`
- `forces`
- `stress`
- `spin`
- `fine_tune`
- `uncertainty`
- `metadata`

### `BackendSpec`

Fields:

- `name`
- `default_model`
- `supports_structure_input`
- `capabilities`
- `available`

## Utility Functions

### `normalize_thermostat_name(value) -> str`

Normalizes aliases such as:

- `velocity_verlet` -> `nve`
- `nosehoover` -> `nose_hoover`
- `nosehooverchain` -> `nose_hoover_chain`
- `csvr` -> `bussi`

### `thermostat_to_mdalgo(value) -> int`

Maps public thermostat names to VASP-style `MDALGO` integers.
