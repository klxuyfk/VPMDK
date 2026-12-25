# Validation Notes

> **Status:** Historical manual validation record. Results apply to the dated
> environments shown below and are not claims about current upstream releases.
> Re-run the relevant smoke or integration tests before relying on an entry for
> a release decision.

## Scope

This page records backend validation that has been run against real upstream
calculators.  It complements the regression tests under `tests/` and the
optional integration tests under `tests/integration/`.

Run the integration commands from the repository root in an environment with
VPMDK installed. To run against the checkout directly, prefix the command with
`PYTHONPATH=src`.

Numerical records and reproducible override pins are collected under
[`validation-data/`](validation-data/README.md) for the dated runs below.

The most recent sweep below was run manually because several backends require
mutually incompatible Python, PyTorch, TensorFlow, DGL, JAX, or CUDA dependency
sets.  A passed single-point entry means the VPMDK wrapper built the real ASE
calculator and completed one evaluation of energy and forces, and stress where
exposed by the upstream calculator.  It is a runnable backend smoke validation,
not a benchmark-quality comparison against reference DFT data.  Blocked entries
record adapter behavior or missing public artifacts rather than successful
calculator evaluation.

## 2026-11-07 ALIGNN-FF Validation

- Source: ALIGNN 2026.11.2 at commit
  `45097bbf48b3ff9528519f1c7379f05c3bd88afe`.
- Hardware: CPU and NVIDIA TITAN V, 12 GiB, logical `cuda:0`. CUDA checks
  verify model parameter placement and compare results against CPU.
- Checkpoints and final integration-suite results:

| Checkpoint | Runtime | CPU | CUDA |
|---|---|---|---|
| `alignn_ff_mptrj` | Python 3.13.5, torch 2.8.0+cu128, ASE 3.27.0; pure PyTorch | 39 passed, 5 skipped | 40 passed, 4 skipped |
| `v12.2.2024_dft_3d_307k` | Python 3.10.19, torch 2.2.1+cu121, DGL 2.1.0+cu121, ASE 3.25.0 | 43 passed, 1 skipped | 44 passed |

The pure-PyTorch environment skips four cases requiring DGL; CPU also skips
GPU comparison. Package versions, checkpoint/config SHA-256 values and
per-device numerical results are recorded in
[`pure-cpu-gpu.json`](validation-data/alignn/pure-cpu-gpu.json) and
[`dgl-cpu-gpu.json`](validation-data/alignn/dgl-cpu-gpu.json).

Both checkpoints passed energy/force/stress checks on diamond Si2
(`a=5.43 Å`, second atom displaced by `0.03 Å` along x), energy finite
differences, CLI static calculation, short ionic
relaxation and MD, resident reuse, and CPU/CUDA comparisons. A one-atom FCC Cu
cell also completed static calculation. Configuration regressions cover
normalization, derivative paths, cutoff/short-range penalties, stress,
resident configuration identity and rejection of nonperiodic inputs.

Supported calculations require fully periodic structures and the
[documented E/F/S profile](../reference/backends.md#alignn-ff).
`v5.27.2024` and `alignnff_fmult` failed gradient consistency checks and are
rejected. This record does not establish support for every registry model.

To reproduce, use the [pure-PyTorch or legacy DGL environment recipe](backend-environments.md#alignn-ff)
and run each checkpoint with `VPMDK_ALIGNN_DEVICE=cpu` and `cuda`:

```bash
OMP_NUM_THREADS=2 VPMDK_TEST_REAL_PYMATGEN=1 \
  VPMDK_ALIGNN_MODEL=/absolute/path/to/model_directory \
  VPMDK_ALIGNN_DEVICE=cuda python -m pytest -q tests/integration/test_alignn.py
```

## 2026-11-06 MACE-SOYO Validation

- Source: MACE-SOYO 0.1.0 at commit
  `3c39bc7e8b7d33c269a1b2f9127988f72a55b9a2`.
- Checkpoint: public [v0.1 MPtraj weights](https://github.com/PrincessHakuryu/MACE-SOYO/releases/download/v0.1/mace_soyo_mptraj.pth),
  head `mptraj`; SHA-256 is recorded in
  [`gpu-validation.json`](validation-data/mace-soyo/gpu-validation.json).
- Hardware: NVIDIA TITAN V, 12 GiB, compute capability 7.0, logical `cuda:0`.
  Model placement was checked explicitly.

| Inference path | Runtime | Integration result |
|---|---|---|
| Direct `.pth`, `naive` | Python 3.13.5, torch 2.12.0+cu126, cuEquivariance 0.12.0, ASE 3.29.0 | 5 passed; compiled comparison not applicable |
| Native AOTI `.pt2` | Python 3.12.3, torch 2.12.0+cu126, cuEquivariance packages 0.6.1, CUDA toolkit 12.6.20 | 6 passed |

Both paths passed energy/force/stress finite differences on diamond Si2
(`a=5.43 Å`, second atom displaced by `0.03 Å` along x), CLI static
calculation, short relaxation and MD, and resident reuse. AOTI
also matched direct inference for 2, 4 and 8 atoms: maximum differences were
`1.49e-7 eV/atom`, `2.80e-6 eV/Å` and `7.44e-8 eV/Å³` for energy, forces
and stress. The exporter completed native CUDA preflight and numerical
verification before publication. Package/checkpoint hashes, target metadata
and comparisons are preserved in
[`aoti-sm70/`](validation-data/README.md#mace-soyo).

The standard cuEquivariance 0.12 native kernels failed on SM 7.0 with
`cudaErrorNoKernelImageForDevice`. Native AOTI passed only with the
[experimental matched 0.6.1 override](backend-environments.md#experimental-sm-70-library-replacement),
which conflicts with upstream pins. No SM 7.5+ GPU was available for a
standard-profile AOTI run. CPU inference is unsupported; these results do
not cover other checkpoints, GPUs or runtime versions.

Reproduction commands are in the [environment recipe](backend-environments.md#mace-soyo)
and [AOTI example](https://github.com/klxuyfk/VPMDK/blob/main/examples/mace_soyo_aoti/README.md). The optional
[`test_mace_soyo.py`](https://github.com/klxuyfk/VPMDK/blob/main/tests/integration/test_mace_soyo.py) suite uses
`VPMDK_MACE_SOYO_MODEL`; compiled comparisons additionally require
`VPMDK_REQUIRE_MACE_SOYO_AOTI=1` and the original weights in
`VPMDK_MACE_SOYO_REFERENCE_MODEL`.

## 2026-10-26 BAM GPU Validation

- Hardware/environment: NVIDIA TITAN V (CUDA device 0), Python 3.13.5,
  PyTorch 2.8.0+cu128, ASE 3.29.0, pymatgen 2026.10.24. Separate virtual
  environments used e3nn 0.5.6 for the original BAM runtime and e3nn 0.6.0
  for the DeNS runtime. Optional cuEquivariance/OpenEquivariance kernels
  were not installed; inference used the upstream e3nn path on CUDA.
- Original runtime: BAM-torch commit
  `9329db2cec33715f89efa3f560d3e0f791b3f528`.
  [BAM-MP-core checkpoint](https://ndownloader.figshare.com/files/65859867):
  MD5 `0d7182820d24ab51a452d475c9e5001d`.
- DeNS runtime: BAM-torch `BAM_DeNS` commit
  `24ed0f042660a1e11ad5d91466b4275955df98c6`.
  [BAM-MP-DeNS checkpoint](https://ndownloader.figshare.com/files/70285206):
  MD5 `06f303110248a263f9ea2f4d2775af93`.
  Both hashes match the Matbench model notes.
- All three combinations passed: original checkpoint/original runtime,
  DeNS checkpoint/DeNS runtime, and original checkpoint/DeNS runtime.
  Calculator device and model parameters were checked to reside on CUDA,
  so a CPU fallback would fail validation.
- The VPMDK BAM builder matched direct `RACECalculator` energy, forces, and
  stress (`rtol=1e-5`, `atol=1e-6`). For the original checkpoint, changing
  to the DeNS runtime gave the same initial energy, with maximum force and
  stress differences of `1.72e-7` eV/Å and `1.31e-8` eV/Å³.
- Each combination completed a single point, three ionic relaxation steps,
  and three NVE MD steps through `run_workdir`, reusing its GPU calculator.
  Test structure: primitive diamond Si2, `a=5.43 Å`, second atom displaced
  by `(0.025, -0.015, 0.010) Å`. Relaxation used `IBRION=2`, `ISIF=2`,
  `POTIM=0.1`, `EDIFFG=-0.0001`, `NSW=3`; MD used `MDALGO=0`,
  `POTIM=0.1`, `TEBEG=TEEND=300`, `NSW=3`.
  These are short execution checks, not converged-relaxation or accuracy claims.
- OUTCAR, OSZICAR, CONTCAR and vasprun.xml were produced for each workflow,
  plus XDATCAR for MD. ASE read back finite energy, forces and stress from
  vasprun.xml; MD contained three frames.
- Independent `python -m vpmdk --dir ...` single-point runs also passed for
  both models, loading `MLP=BAM`, the checkpoint path, and `DEVICE=cuda` from
  BCAR without an injected calculator. GPU property integration tests passed
  for both checkpoints on the DeNS runtime (2 tests) and for the original
  checkpoint on the original runtime (1 test), with no skips.

| Checkpoint / runtime | Initial energy (eV, Si2) | Maximum force before → after relaxation (eV/Å) |
|---|---:|---:|
| BAM-MP-core / original | -10.65976238 | 0.278663 → 0.005861 |
| BAM-MP-DeNS / DeNS | -10.80325603 | 0.167946 → 0.003672 |
| BAM-MP-core / DeNS | -10.65976238 | 0.278663 → 0.005860 |

The optional checkpoint tests can reproduce the GPU property checks in a
DeNS-capable environment with both checkpoint paths set:

```bash
VPMDK_TEST_REAL_PYMATGEN=1 VPMDK_BAM_DEVICE=cuda \
  VPMDK_BAM_MODEL=/path/to/BAM-MP-core.pkl \
  VPMDK_BAM_DENS_MODEL=/path/to/BAM-MP-DeNS-model.pkl \
  python -m pytest -q tests/integration/test_bam.py -rs
```

## 2026-09-19 Prophet Validation

- Environment: Python 3.13.5, ASE 3.29.0, torch 2.8.0+cu128, e3nn 0.6.0,
  torch-geometric 2.8.0.post1, and official `prophet-mlip` 0.1.0 at commit
  `869d567e2abfa1dacd6d0b326bc99a8019fa68b2`.
- Checkpoint: official `prophet-oame-mbd.pt`; `PROPHET_USE_KERNEL=0` selected
  the portable e3nn path.
- The Si2 smoke structure completed single-point calculations and one-step NVE
  MD through the VASP-style work-directory path on both CPU and an NVIDIA
  TITAN V. The MD runs produced nonempty `CONTCAR`, `OUTCAR`, and `XDATCAR`.
- Single-point energy was -10.8567724228 eV on CPU and -10.8567733765 eV on
  CUDA; maximum absolute force was 3.230198e-07 and 3.385358e-07 eV/A,
  respectively. Both paths returned stress.

## 2026-09-19 Matlantis Validation

- Environment: Matlantis VM, Python 3.13.8, ASE 3.29.0, and
  `pfp-api-client 2.5.1`.
- PFP service metadata exposed stable `v9.0.0` plus experimental v10 alpha
  deployments; VPMDK pins stable `v9.0.0` with `R2SCAN` for reproducibility.
- A legacy-selection smoke test completed a Si single point with PFP `v7.0.0`
  and no explicit calc mode (`-9.101191427963512 eV`), confirming that VPMDK
  leaves nondefault model versions on their compatible upstream mode default.
- A boundary-crossing one-step NVE smoke test counted two official PFP
  calculator evaluations (the required initial and final forces) while
  retaining wrapped final coordinates; reading the final energy after
  `Atoms.wrap()` no longer issues a third, physically duplicate request. Cache
  reuse is limited to the official Matlantis calculator (or an explicit
  periodic-invariance opt-in); an absolute-coordinate custom ASE calculator
  retains the safe post-wrap recalculation.
- The Si2 smoke structure completed a one-step NVE MD run and a two-step-limit
  force relaxation through the VASP-style work-directory path.
- A resident Matlantis server completed two inherited-configuration requests
  with one Estimator/Calculator pair; a separate one-shot calculation agreed
  within `1e-5 eV`. Independent PFP requests showed sub-micro-eV variation, so
  the integration test uses numerical tolerances rather than byte equality.
- Six slightly different Si single points took 0.482 s when constructing a new
  Estimator each time and 0.293 s with one serial resident including its
  one-time construction (1.64x for this small host-specific sample).
- Run the three opt-in real-service tests with
  `VPMDK_TEST_MATLANTIS=1 pytest -m integration -k matlantis` inside Matlantis.

## 2026-08-29 EquFlash / EquFlashV2 Validation

The official EquFlash OAM and EquFlashV2 OAM checkpoints were exercised through
the same VPMDK `EQUFLASH` backend on an NVIDIA TITAN V using Python 3.12.14,
torch 2.9.1+cu126, equflash 0.0.2, and fairchem-core 1.3.0.

- EquFlash V1: `EquFlash`, 28,741,188 parameters; five-step Si2 MD passed;
  single-point energy -10.8378000259 eV and maximum force
  2.9237764210e-08 eV/A
- EquFlashV2: `EquFlashV2`, 44,890,492 parameters; five-step Si2 MD passed;
  single-point energy -10.8424844742 eV and maximum force
  6.5944732341e-08 eV/A
- Both models ran on `cuda:0` and returned full 3x3 stress tensors.
- EquFlashV2 also completed the five-step MD test on CPU. The V1 OAM model
  loaded in CPU mode but could not evaluate because equflash 0.0.2 dispatches
  `cuequivariance_ops::segmented_transpose` to a CUDA-only kernel.

## Server-Mode Validation Summary

The v0.5.0 server work was validated with mocked lifecycle tests, real CHGNet
CPU calculations, MACE CUDA calculations, and a GRACE CPU environment. Checks
covered startup readiness, lightweight client imports, FIFO execution,
one-shot output compatibility, status during work, graceful shutdown, socket
cleanup, and resident-model reuse.

The lightweight client path reduced an absent-socket invocation from about
4.1 seconds to about 0.02 seconds on the validation host. These measurements
and the recorded GPU memory values were host-specific observations, not package
performance guarantees. Current behavior is enforced by the unit and optional
integration tests rather than by preserving individual development-run counts.

## 2026-06-03 EquiformerV3 Validation

- Structure: ASE `bulk("Si", "diamond", a=5.43)` (`Si2`)
- API path: `BackendConfig(mlp="EQUIFORMER_V3")` -> `single_point`
- Environment: torch 2.4.1+cu121, fairchem-core 1.10.0,
  official `atomicarchitects/equiformer_v3` source at commit
  `a7300c58df683dc99cb48027d5bfd4c887486c48`
- Checkpoint: local `omat24-mptrj-salex_gradient.pt`
- CPU run: `CUDA_VISIBLE_DEVICES=""`, `DEVICE=cpu`
- CUDA run: `DEVICE=cuda` on NVIDIA TITAN V

| Backend | CPU energy (eV) | CPU max force (eV/A) | CUDA energy (eV) | CUDA max force (eV/A) |
| --- | ---: | ---: | ---: | ---: |
| `EQUIFORMER_V3` | -10.8360443115 | 1.414973e-06 | -10.8360481262 | 1.322957e-06 |

Stress was returned as a full 3x3 tensor in both runs.

## 2026-05-16 Real Backend Sweep

- Structure: `tests/POSCAR` (`Si2`)
- API path: `BackendConfig` -> `build_calculator` -> `single_point`
- CPU runs: `DEVICE=cpu`, with CUDA hidden when the upstream package otherwise
  selected a GPU automatically
- CUDA runs: `DEVICE=cuda` where the builder exposes a device option; otherwise
  CUDA-visible execution is noted explicitly
- GPU host: NVIDIA TITAN V, driver 560.94, CUDA 12.6, compute capability 7.0
- Local checkpoints were stored outside the repository. Only public model
  identifiers or checkpoint filenames are recorded below; private absolute
  paths are intentionally omitted.

| Backend | Validation level | Packages / runtime | Model/checkpoint | CPU | CUDA | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `CHGNET` | Manual real-backend single point | torch 2.8.0+cu128, chgnet 0.4.2 | upstream CHGNet v0.3.0 default | passed | passed | stress returned |
| `MACE` | Manual real-backend single point | torch 2.8.0+cu128, mace 0.3.14 | local `mace_mp_small.model` | passed | passed | stress returned |
| `MATGL` | Manual real-backend single point plus MatGL 2.0 API regression | torch 2.2.1+cu121, matgl 1.3.0, dgl 2.1.0+cu121; MatGL 2.0.6 API audit | local `M3GNet-MP-2021.2.8-PES` model directory | passed | passed | required `DGLBACKEND=pytorch` and CUDA NVRTC library path; regression covers the 2.x `PESCalculator`-only import and required default-potential load |
| `M3GNET` | Manual real-backend single point | same as `MATGL` | same MatGL M3GNet model directory | passed | passed | alias path covered separately |
| `MATTERSIM` | Manual real-backend single point | torch 2.10.0+cu128, mattersim 1.2.0 | upstream `mattersim-v1.0.0-1M.pth` default | passed | passed | `DEVICE` now forwarded when supported |
| `EQNORM` | Manual real-backend single point | torch 2.6.0+cu124, eqnorm 0.1.0 | named `eqnorm-mptrj`, cached as `eqnorm-mptrj.pt` | passed | passed | named model cache already present |
| `MATRIS` | Manual real-backend single point | torch 2.6.0+cu124, matris 0.0.0 | named `matris_10m_oam`, cached as `MatRIS_10M_OAM.pth.tar` | passed | passed | fast graph converter import failed; legacy converter used |
| `ALPHANET` | Manual real-backend single point | torch 2.6.0+cu124, AlphaNet from `zmyybc/AlphaNet@bb83de4` | named `AlphaNet-MATPES-r2scan`, cached as `r2scan_1021.ckpt` plus `matpes.json` | passed | passed | PyPI `alphanet==0.0.20` was the wrong package and was replaced |
| `HIENET` | Manual real-backend single point | torch 2.6.0+cu124, hienet 1.0.1 | named `HIENet-0`, cached as `HIENet-V3.pth` | passed | passed | checkpoint downloaded from OpenMat/AIRS reference |
| `NEQUIX` | Manual real-backend single point | jax 0.5.3, nequix 0.4.5 | upstream `nequix-mp-1.nqx` cache | passed | passed | CPU required `JAX_PLATFORMS=cpu`; CUDA used JAX backend |
| `SEVENNET` | Manual real-backend single point | torch 2.5.1+cu121, sevenn 0.12.1 | upstream `7net-0` | passed | passed | Flash acceleration disabled |
| `FLASHTP` | Manual real-backend single point | torch 2.5.1+cu121, sevenn 0.12.1, flashTP_e3nn 0.1.0 | upstream SevenNet `7net-0` | not applicable | passed | `flashTP_e3nn` built from SNU-ARC/flashTP `0fbbbbae1061afc9285092a939d3f9abd851a758` with `CUDA_ARCH_LIST=70` |
| `NEQUIP` | Manual real-backend single point | torch 2.5.1+cu121, nequip 0.16.2 | local `NequIP-OAM-L-0.1.nequip.pth` | passed | passed | stress returned |
| `ALLEGRO` | Manual real-backend single point | torch 2.5.1+cu121, allegro 1.1.0 | local `Allegro-OAM-L-0.1.nequip.pth` | passed | passed | stress returned |
| `ORB` | Manual real-backend single point and CPU resident-server regression | torch 2.6.0+cu124, orb-models 0.5.5 | local `orb-v3-conservative-20-omat-20250404.ckpt` | passed with compilation disabled | passed in the original sweep | CPU values were remeasured after the [Inductor issue](../reference/bcar-tags.md#orb) was identified |
| `UPET` | Manual real-backend single point | torch 2.6.0+cu124, upet 0.1.2 | local `pet-oam-xl-v1.0.0.ckpt` | passed | passed | CUDA uses model on GPU with metatomic/vesin neighbor-list construction forced to CPU by default |
| `TACE` | Manual real-backend single point | torch 2.6.0+cu124, TACE 0.1.0 | upstream `TACE-v1-OMat24-M` cache | passed | passed | downloaded through TACE foundation model registry |
| `EQUFLASH` | Official-runtime real-backend single points and five-step MD integration tests | Python 3.12.14, torch 2.9.1+cu126, equflash 0.0.2, fairchem-core 1.3.0 | official EquFlash V1 and EquFlashV2 OAM checkpoints | V2 passed; V1 CUDA-only | passed | the same `GGNN.common.calculator.UCalculator` path selected `EquFlash` for V1 and `EquFlashV2` for V2 on `cuda:0`; V1's validated runtime has no CPU kernel for segmented transpose |
| `FAIRCHEM_V1` | Manual real-backend single point | torch 2.4.1+cu121, fairchem-core 1.10.0 | local `schnet_200k.pt` | passed | passed | stress unavailable for this calculator; forces were zero for this Si2 smoke case |
| `FAIRCHEM_V2` | Manual real-backend single point | torch 2.8.0+cu128, fairchem-core 2.13.0 | `uma-s-1`, `FAIRCHEM_TASK=omat` | passed | passed | VPMDK default uses `uma-s-1p1`, which is present in fairchem-core 2.13.0 and current 2.x registries |
| `FAIRCHEM` | Manual real-backend single point | same as `FAIRCHEM_V2` | `uma-s-1`, `FAIRCHEM_TASK=omat` | passed | passed | alias path covered separately |
| `ESEN` | Manual real-backend single point | same as `FAIRCHEM_V2` | `uma-s-1`, `FAIRCHEM_TASK=omat` | passed | passed | alias path covered separately; OC25 ESEN checkpoints require gated HF access |
| `GRACE` | Real single point, MD integration, and resident-server smoke | tensorflow 2.19.1 / 2.20.0, tensorpotential 0.5.7 / 0.6.0 | local `GRACE-2L-MP-r6`; named `GRACE-FS-OAM` | passed | passed | 0.6.0 registry-fallback and server identity passed on CPU; earlier CUDA run used `XLA_FLAGS=--xla_gpu_cuda_data_dir=...` |
| `DEEPMD` | Manual real-backend single point plus resident smoke | torch 2.8.0+cu128 / deepmd-kit 3.1.2; resident retest with deepmd-kit 3.2.0b0 | local `DPA-3.1-3M.pt`, `DEEPMD_HEAD=Omat24` | passed | passed | required `LD_LIBRARY_PATH` to include the DeepMD environment library directory; resident CPU smoke passed with the explicit model type map |
| `MATLANTIS` | Real single point, relaxation, MD, and resident-server smoke | Python 3.13.8, ASE 3.29.0, pfp-api-client 2.5.1 | PFP v9.0.0 / R2SCAN | passed | not applicable | validated in a Matlantis VM on 2026-09-19; service inference is remote |

### Smoke Result Values

The following values are the direct single-point outputs for the Si2 smoke
structure. They are recorded for reproducibility and sanity checking.
The ORB CPU entry was remeasured on the same `tests/POSCAR` with one Torch
thread and compilation disabled. The CUDA values are from
the original sweep.

| Backend | CPU energy (eV) | CPU max force (eV/A) | CUDA energy (eV) | CUDA max force (eV/A) |
| --- | ---: | ---: | ---: | ---: |
| `CHGNET` | -10.6275053024 | 1.493841e-06 | -10.6275072098 | 4.904345e-06 |
| `MACE` | -10.7417467958 | 9.158087e-07 | -10.7417467958 | 9.158087e-07 |
| `MATGL` | -10.8376502991 | 1.089321e-05 | -10.8376502991 | 1.089321e-05 |
| `M3GNET` | -10.8376502991 | 1.089321e-05 | -10.8376502991 | 1.089321e-05 |
| `MATTERSIM` | -10.8289966583 | 1.788139e-06 | -10.8289966583 | 1.386401e-06 |
| `EQNORM` | -10.8511362076 | 7.547401e-07 | -10.8511371613 | 6.998525e-07 |
| `MATRIS` | -10.8466835022 | 2.738554e-06 | -10.8466835022 | 6.884336e-06 |
| `ALPHANET` | -16.9442996979 | 9.610888e-02 | -16.9442996979 | 6.043290e-02 |
| `HIENET` | -10.8296651840 | 4.711328e-07 | -10.8296651840 | 2.671732e-07 |
| `NEQUIX` | -10.8511791229 | 3.837049e-07 | -10.8511886597 | 2.826564e-07 |
| `SEVENNET` | -10.8058500290 | 3.539026e-07 | -10.8058490753 | 2.300596e-07 |
| `FLASHTP` | not applicable | not applicable | -10.8058490753 | 2.249085e-07 |
| `NEQUIP` | -10.8243139964 | 1.559278e-06 | -10.8243212883 | 1.635439e-06 |
| `ALLEGRO` | -10.8531294367 | 1.638958e-06 | -10.8531273177 | 1.421421e-06 |
| `ORB` | -10.8141183853 | 8.637053e-03 | -10.8141174316 | 8.637452e-03 |
| `UPET` | -10.8489933014 | 9.370406e-04 | -10.8489933014 | 9.370324e-04 |
| `TACE` | -10.8671770096 | 2.143905e-06 | -10.8671779633 | 2.177396e-06 |
| `FAIRCHEM_V1` | -0.7721433640 | 0.000000e+00 | -0.7721432447 | 0.000000e+00 |
| `FAIRCHEM_V2` | -10.8600664433 | 3.962317e-07 | -10.8600662347 | 1.560862e-06 |
| `FAIRCHEM` | -10.8600664433 | 3.962317e-07 | -10.8600662645 | 1.542566e-06 |
| `ESEN` | -10.8600664433 | 3.962317e-07 | -10.8600662645 | 1.483705e-06 |
| `GRACE` | -10.8407018830 | 1.684242e-06 | -10.8407018830 | 1.684242e-06 |
| `DEEPMD` | -10.7828680277 | 6.555597e-07 | -10.7828684449 | 8.229474e-07 |

## Current Test Coverage

The fast test suite exercises parser behavior, backend builder argument
forwarding, public API side-effect guarantees, VASP-compatible output
formatting, NEB-like directory handling, MD driver selection, charge-density
grid logic, and subprocess argument construction.

Useful command:

```bash
pytest -m "not integration"
```

The thermostat-conservation regression uses separate local RNGs with seeds
0, 42 and 137 and a 0.5 fs step, preserving 60 fs of dynamics, 40 fs bath
coupling and the tenfold conservation criterion. CI runs Python 3.10–3.12,
minimum dependencies, optional backend regressions with CPU Torch, a real
CHGNet smoke test, and package builds.

`tests/integration/test_integration_md.py` covers short MD workflows for a
backend matrix and skips optional backends unless packages, checkpoints, and
environment variables are available.  The integration tests remain useful for
workflow-level output checks (`CONTCAR`, `OUTCAR`, `XDATCAR`), while the manual
sweep above records the wider real-backend compatibility status.

`tests/integration/test_orb.py` checks CPU energies with a reused calculator and
resident server in two structure orders. Set `VPMDK_ORB_REFERENCE_MODEL` to
`orb-v3-conservative-20-omat-20250404.ckpt` and `OMP_NUM_THREADS=1` to reproduce
the single-thread validation. Server cases require POSIX Unix sockets.

The single-point tests below check finite energy, forces, and stress on a
two-atom silicon cell (5.43 Å lattice constant) from the Python API,
`OUTCAR`, and `vasprun.xml`. For identified reference checkpoints they also
compare the energies with measured reference values. To opt in, set the
corresponding variable in the backend's environment. Use an absolute path
for any local checkpoint. This command runs the Mena case on CPU.

```bash
VPMDK_MENA_MODEL=/path/to/mena-lam6-v1.pt \
  python -m pytest -m integration tests/integration/test_mena.py
```

The checks use CPU. Cases skip when the model variable, local checkpoint, or
optional package is missing.

| Environment recipe | Test under `tests/integration/` | Model variable | Example value |
| --- | --- | --- | --- |
| [AtomicFlow-F](backend-environments.md#atomicflow-f) | `test_atomicflow.py` | `VPMDK_ATOMICFLOW_MODEL` | `/path/to/autonomous_champion.pt` |
| [BAM-V2](backend-environments.md#bam-v2) | `test_bam_v2.py` | `VPMDK_BAM_V2_MODEL` | `/path/to/race-v2.1-torch.pt` |
| [HyFF](backend-environments.md#hyff) | `test_hyff.py` | `VPMDK_HYFF_MODEL` | `mat-pro` or `/path/to/weights.safetensors` |
| [ILMlip](backend-environments.md#ilmlip) | `test_ilmlip.py` | `VPMDK_ILMLIP_MODEL` | `OAM-S-mpa` or `/path/to/OAM-S-mpa.pt` |
| [Mena](backend-environments.md#mena-lam-6) | `test_mena.py` | `VPMDK_MENA_MODEL` | `/path/to/mena-lam6-v1.pt` |
| [Möbius](backend-environments.md#mobius-oam) | `test_mobius.py` | `VPMDK_MOBIUS_MODEL` | `/path/to/model.pt` |

ILMlip code and weights use PolyForm-Noncommercial-1.0.0. Commercial use
requires a separate upstream license.

The one-shot NEB workflow builds a calculator per image. Resident NEB shares
one calculator across serial evaluations, and daemon startup loads it after
fork and exec. These paths don't serialize or copy loaded calculators. The
upstream C++ and JAX ILMlip calculators can't be pickled or deep-copied.

`tests/test_consumer_roundtrip.py` is the consumer round-trip net: it runs the
full `run_workdir` pipeline per run mode in a subprocess with
`VPMDK_TEST_REAL_PYMATGEN=1` (the rest of the suite runs against lightweight
pymatgen stubs from `tests/conftest.py`) and reads every artifact back through
the real `ase.io` and pymatgen readers, asserting cross-artifact consistency.
When adding or changing an output writer, extend this harness rather than
asserting against the writer's own formatting — several historical defects were
only visible to the reader on the other side.

## Interpreting "Validated"

In this project, "validated" means:

- the backend path executed successfully through the VPMDK wrapper
- a real upstream calculator produced energy and forces
- stress was retrieved when the upstream calculator exposed it
- major environment issues encountered during the sweep were recorded

It does not imply:

- benchmark-quality force/energy agreement
- exhaustive testing across all model variants
- support for every upstream package version
- that CPU and CUDA numerics are expected to match exactly for every upstream
  package

## Recommended Validation Workflow for Changes

When backend logic or compatibility output changes:

1. Run `pytest -m "not integration"`.
2. Run the smallest relevant example under `examples/`.
3. Re-run the directly affected backend integration test if that backend is
   available locally.
4. Re-run a manual single-point smoke for the affected backend with the exact
   model/checkpoint and package versions being claimed.
5. Update this page when supported tags, defaults, package caveats, or
   validation results change.
