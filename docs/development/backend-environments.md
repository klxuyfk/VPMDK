# Backend Environment Notes

## General Guidance

Backend dependencies are heterogeneous. In practice, separate environments are
often the cleanest option, especially when mixing:

- FAIRChem v1 and v2
- Torch and JAX/XLA stacks
- charge-density runners with force-field environments

Always align CUDA, PyTorch/JAX, and any compiled extension wheels. Where a
recipe uses a CUDA Torch wheel, choose a build that matches your hardware
and driver, or use the PyTorch CPU wheel index for CPU-only setups. Run each
recipe in its own activated environment with VPMDK installed. VPMDK supports
Python 3.10 and newer. Optional packages may have higher minimum versions.
The HyFF, Mena-LAM-6, Möbius OAM, BAM-V2, and ILMlip recipes were verified
with Python 3.12.

## FAIRChem v1

Practical recipe distilled from the repository's maintainer notes:

```bash
FAIRCHEM_V1_ENV=/path/to/venvs/fairchem-v1
python -m venv "${FAIRCHEM_V1_ENV}"
"${FAIRCHEM_V1_ENV}/bin/pip" install --upgrade pip
"${FAIRCHEM_V1_ENV}/bin/pip" install fairchem-core==1.10.0
"${FAIRCHEM_V1_ENV}/bin/pip" install torch-scatter torch-sparse \
  -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
"${FAIRCHEM_V1_ENV}/bin/pip" install "scipy==1.15.3"
```

Important caveats:

- PyG extras such as `torch-scatter` and `torch-sparse` are required for common
  OCP import paths
- use a SciPy release that still provides `scipy.special.sph_harm`; the pinned
  `1.15.3` recipe remains compatible with Python 3.10 while avoiding the
  removal planned in newer SciPy releases
- `MODEL` is required
- `FAIRCHEM_CONFIG` is usually required as well

## EquiformerV2 / eqV2

EquiformerV2 / eqV2 checkpoints use the FAIRChem v1/OCP runtime, not a
dedicated `EQUIFORMER_V2` backend tag. Start from the FAIRChem v1 environment
above and select:

```text
MLP=FAIRCHEM_V1
MODEL=/path/to/eqV2_checkpoint.pt
DEVICE=cpu
```

This route covers OCP/FAIRChem v1 checkpoints whose model registration is
available from `fairchem-core==1.10.0`, including the `equiformer_v2` and
`hydra` eqV2 checkpoint formats used in the validation environments.

Original Equiformer V1 checkpoints using `graph_attention_transformer` are not
part of the maintained compatibility surface. They depend on older OCP trainer
constructor conventions and older PyG import paths, so do not treat them as
equivalent to EquiformerV2 / eqV2 support.

## EquiformerV3

`MLP=EQUIFORMER_V3` uses the FAIRChem v1/OCP calculator path after importing the
official EquiformerV3 model registration module. Start from the FAIRChem v1
environment above, then make the EquiformerV3 source importable:

```bash
git clone https://github.com/atomicarchitects/equiformer_v3 /path/to/equiformer_v3
export PYTHONPATH=/path/to/equiformer_v3/src:${PYTHONPATH}
```

Typical settings:

```text
MLP=EQUIFORMER_V3
MODEL=/path/to/equiformer_v3_checkpoint.pt
DEVICE=cpu
```

By default VPMDK imports
`fairchem.experimental.models.equiformer_v3.equiformer_v3`. If you package the
model registration under a different module name, set `EQUIFORMER_V3_MODULE`.

## FAIRChem v2 / UMA

Guidance:

- keep this separate from FAIRChem v1
- install from the `fairchem-core` PyPI package, using a 2.x release line
- gated checkpoints may require HuggingFace access
- UMA is a convenient path once access is available

Baseline install pattern:

```bash
FAIRCHEM_V2_ENV=/path/to/venvs/fairchem-v2
python -m venv "${FAIRCHEM_V2_ENV}"
"${FAIRCHEM_V2_ENV}/bin/pip" install --upgrade pip
"${FAIRCHEM_V2_ENV}/bin/pip" install "fairchem-core>=2,<3"
```

If you need strict reproducibility, pin an exact 2.x version in your lockfile
instead of using the open 2.x range.

Typical settings:

```bash
export HF_HOME=/path/to/hf-cache
```

VPMDK's no-`MODEL` default for FAIRChem v2 uses the UMA registry name present in
both the 2.13.0 validation environment and current 2.x releases:

```text
MLP=FAIRCHEM_V2
MODEL=uma-s-1p1
FAIRCHEM_TASK=omat
```

## MatGL and M3GNet

The default `M3GNet-PES-MatPES-PBE-2025.2` checkpoint and
`M3GNet-PES-MatPES-r2SCAN-2025.2` require MatGL 4.1.0 or later. MatGL 4.1.0
introduced the three-body parent-bond fix used to train these versions.
See the [PBE checkpoint revision](https://huggingface.co/materialyze/M3GNet-PES-MatPES-PBE-2025.2/commit/a972e0dd982eaf2a4cf1e5c8de2c9e78c0013f72)
and [r2SCAN manifest](https://huggingface.co/materialyze/M3GNet-PES-MatPES-r2SCAN-2025.2/blob/main/model.json).
Earlier MatGL releases can produce incorrect results with those weights.
With MatGL 4.0.3, the Si energy from the default PBE checkpoint differed
from the result with the three-body fix by about 0.94 eV/atom.

Install PyTorch first from the CPU index or from a CUDA index compatible with
your GPU driver. See the [PyTorch wheel indexes](https://pytorch.org/get-started/previous-versions/).

```bash
PYTORCH_INDEX=https://download.pytorch.org/whl/cpu
# Example for a driver compatible with CUDA 12.8:
# PYTORCH_INDEX=https://download.pytorch.org/whl/cu128
python -m pip install "torch==2.8.0" --index-url "${PYTORCH_INDEX}"
python -m pip install "matgl==4.1.4" "torch-geometric==2.8.1"
```

With Python 3.12, MatGL 4.1.4, PyTorch 2.8.0, and PyTorch Geometric 2.8.1,
VPMDK with `MODEL` omitted agreed with MatGL's ASE calculator on CPU and GPU
for single-point calculations, relaxations, and MD. MatGL 4.2.0 gave the same
results. A separate CPU check with Python 3.13, PyTorch 2.8.0, and ASE 3.27.0
also matched energies, forces, and the full stress tensor on a displaced and
strained diamond Si cell. The integration check runs with real pymatgen in a
subprocess. Enable it with the following command.

```bash
VPMDK_TEST_MATGL_DEFAULT=1 python -m pytest -m integration -k matgl_default_cpu_matches_ase
```

For reproducible runs, download the linked
checkpoint revision and set `MODEL` to its local directory. At runtime,
VPMDK checks the version for an omitted `MODEL` or the default model name.
For other selectors, use a MatGL release compatible with the chosen checkpoint.

Older DGL-based MatGL environments require a matching Torch/DGL stack and a
compatible legacy model directory selected explicitly with `MODEL`. CUDA builds
of DGL must match the active Torch/CUDA stack.

## GRACE / TensorPotential

GRACE uses JAX/XLA under the hood. Missing CUDA toolchain components,
especially `ptxas`, commonly break GPU execution.

Typical fixes:

```bash
conda install -y -c nvidia cuda-nvcc=12.1
export XLA_FLAGS=--xla_gpu_cuda_data_dir="${CONDA_PREFIX}"
```

## DeePMD (PyTorch backend)

Common issue: MPI-related import failures even when using local single-process runs.

Typical fixes:

```bash
conda install -y mpich
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
```

For some installations, DeepMD's own configuration may need MPI probing
disabled.

Multi-head checkpoints can be selected with:

```text
DEEPMD_HEAD=some_head_name
```

DPA-family checkpoints use this same backend:

```text
MLP=DEEPMD
MODEL=/path/to/dpa_checkpoint.pt
```

For DPA-4 / DPA4 / SeZM checkpoints, the `deepmd-kit` environment must include
the PyTorch implementation that registers the `dpa4` / `SeZM` model type. If
the package imports but checkpoint construction fails with an unknown model
type, the installed `deepmd-kit` line is too old for that checkpoint. If import
fails while loading `deepmd_op_pt`, align the PyTorch version with the
`deepmd-kit` wheel or rebuild `deepmd-kit` against the active PyTorch runtime.

## NequIP / Allegro

Many public model artifacts are distributed as `.nequip` archives. VPMDK expects
deployed or compiled model files, so pre-compilation is often necessary:

```bash
nequip-compile \
  --mode torchscript \
  --device cuda \
  --target ase \
  /path/to/model.nequip \
  /path/to/model.pth
```

Then use:

```text
MLP=NEQUIP
MODEL=/path/to/model.pth
```

or `MLP=ALLEGRO` accordingly.

## SevenNet / FlashTP

Guidance:

- prefer the modern `sevenn` package
- `MLP=FLASHTP` is the same integration path as SevenNet but with flash
  acceleration forced on
- make sure the installed SevenNet build actually exposes the requested
  accelerator flags
- on the 2026-05-16 TITAN V validation host, `flashTP_e3nn` needed to be built
  from the FlashTP source tree with `CUDA_ARCH_LIST=70` and CUDA 12.6 headers
  visible via `CUDA_HOME`

`MLP=EQUFLASH` uses the official EquFlash/GGNN runtime, not
`SevenNetCalculator`. Install the package that exposes
`GGNN.common.calculator.UCalculator`, download an upstream EquFlash or
EquFlashV2 checkpoint, and set `MODEL` to that local `.pt` file. The upstream
package currently requires Python 3.12 and a tightly pinned PyTorch/CUDA stack,
so a dedicated environment is recommended.

The following package combination was validated on CUDA 12.6. PyTorch must be
installed from its CUDA wheel index, and the matching PyG extension wheels must
be installed before `equflash`:

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install \
  torch_scatter==2.1.2+pt29cu126 torch_sparse==0.6.18+pt29cu126 \
  --find-links https://data.pyg.org/whl/torch-2.9.1+cu126.html
python -m pip install equflash==0.0.2
```

```text
MLP=EQUFLASH
MODEL=/path/to/equflashv2_oam.pt
DEVICE=cuda
```

EquFlash 0.0.2 does not expose a `device` argument. It can select CPU versus
CUDA, but cannot select a nonzero logical CUDA index. To use a particular GPU,
map it to logical GPU 0 for the VPMDK process and keep `DEVICE=cuda`:

```bash
CUDA_VISIBLE_DEVICES=1 vpmdk --dir ./calc_dir
```

VPMDK rejects `DEVICE=cuda:1` (and other nonzero indices) with this runtime
instead of silently running on `cuda:0`. A future `UCalculator` that explicitly
declares a `device` argument receives the requested index directly.

## BAM-V2

Requires Python 3.12 or newer.

See the [BAM-V2 reference](../reference/backends.md#bam-v2) for model
selection, boundary conditions, and licenses.

VPMDK uses the PyTorch calculator. JAX is unnecessary for conversion and inference.

```bash
python -m pip install 'torch==2.10.0' --index-url https://download.pytorch.org/whl/cu126
python -m pip install 'bam-v2 @ git+https://github.com/myung-group/BAM_V2.git@c1873e0fe14cacb69775fdb54ccb281269fc82d8'
curl --fail --location --remote-name https://github.com/myung-group/BAM_V2/releases/download/race-v2.1/race-v2.1-9m-oam-replay-weights.pkl
python -m race_v2_torch.convert --ckpt race-v2.1-9m-oam-replay-weights.pkl --out race-v2.1-torch.pt
```

Pass the downloaded file name to `--ckpt`. Convert only trusted published
weights. The conversion warning about
`x64 false` and numerical differences of order `1e-6` is harmless.
Set `MODEL=race-v2.1-torch.pt` for `MLP=BAM_V2`. Installing `bam-v2[torch]`
also installs `e3nn`. The tested PyTorch conversion and inference path works
without `e3nn`. For GPU runs,
set `BAM_V2_EDGE_CHUNK=4096` to reduce peak memory. For 64-atom NaCl, chunking
reduced peak memory from 3.8 GiB to 1.0 GiB with similar runtimes and matching
energies, forces, and stress. Unchunked calls took 0.6–1.3 seconds when GPU
memory was available. On shared GPUs or larger systems, unchunked
evaluation can exceed available GPU memory and become much slower.

## ORB

`orb-models` can resolve pretrained weights by model key, but local checkpoints
are often more reproducible and faster for repeated testing.

Example:

```text
MLP=ORB
MODEL=/path/to/orb-v3-conservative-inf-omat-20250404.ckpt
```

Keep the distributed checkpoint filename so VPMDK can identify the registered
architecture. For a renamed checkpoint, set `ORB_MODEL` explicitly. See the
[ORB reference](../reference/backends.md#orb).

## AtomicFlow-F

Use Python 3.12. Install a PyTorch wheel for your platform, then the pinned
AtomicFlow-F package. CPU and CUDA inference were verified with PyTorch
2.8.0+cu126. Upstream automatically selects the optional `openequivariance`
kernels on supported CUDA devices when installed. This recipe and its
validation use the e3nn path without that extension.

```bash
python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu126
python -m pip install 'e3nn>=0.5.6,<0.7' 'atomicflow-f @ git+https://github.com/SuthPhy2Ai/AtomicFlow-F.git@d5941deb724644c4db196e0f0f145253da2bdf11'
curl --fail --location --remote-name https://github.com/SuthPhy2Ai/AtomicFlow-F/releases/download/v1.0.0/autonomous_champion.pt
echo 'acc46b2b81800ad85eeda98c9a098673f84081d588c2d2208459809dc6a3aa9b  autonomous_champion.pt' | sha256sum --check
```

Use `MLP=ATOMICFLOW`, `MODEL=/path/to/autonomous_champion.pt`, and
`DEVICE=cpu` or `DEVICE=cuda` to select the device. See
[AtomicFlow-F](../reference/backends.md#atomicflow-f) for boundary conditions,
element coverage, and licensing.

## HyFF

Requires Python 3.11 or newer.

See the [HyFF reference](../reference/backends.md#hyff) for model selection,
boundary conditions, and licenses.

```bash
python -m pip install 'torch==2.10.0' --index-url https://download.pytorch.org/whl/cu126
python -m pip install 'torch==2.10.0' \
  'hyff[ase] @ git+https://github.com/Tencent-Hunyuan/Hyra-results.git@0cbd49d2a1969b242c3ad647ab42394f1849c0f4#subdirectory=AI4Science/hyff'
```

Use `MODEL=mat-pro` or `MODEL=mat-flash` for upstream downloads. For local
weights, find the JSON at `hyff.registry.PACKAGE_CHECKPOINTS/<name>/weights.json`
and copy it beside the checkpoint under the same stem. A named run places both
`weights.safetensors` and `weights.json` in `$HYFF_HOME/checkpoints/<name>/`
(`HYFF_HOME` defaults to `~/.cache/hyff`). You can set `MODEL` to that cached
`weights.safetensors` directly.

## Mena-LAM-6

See the [Mena-LAM-6 reference](../reference/backends.md#mena-lam-6) for model
selection, boundary conditions, and licenses.

```bash
python -m pip install 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cu126
python -m pip install 'mena-lab @ git+https://github.com/iatecoding/mena-lab.git@1ec64b0bca34bbdf118c0226b082723ec3a5fdf4'
curl --fail --location https://huggingface.co/iatecoding/Mena-LAM-6/resolve/main/mena-lam6-v1.pt -o mena-lam6-v1.pt
```

Place the checkpoint in the calculation directory for `MODEL=mena-lam6-v1.pt`,
or set `MODEL` to its absolute path. The optional `ninja` package and a C++
compiler enable the CPU Dual-CSR kernels. Ensure `ninja` is on `PATH` if installed.
The initial CPU build took about 20–30 seconds. Use only trusted checkpoints.
The upstream loader retries with ordinary pickle deserialization if it cannot
load the file with `weights_only=True`. The tested checkpoint's SHA-256 is
`3662302cab3a8689efeee36d75bb5dffbe92914342916fbb33e498fac2577a85`.
The first CUDA calculation can spend 1–2 minutes on Triton JIT compilation.
Triton caches the compiled kernels in `~/.triton/cache` by default.

## Möbius OAM

See the [Möbius OAM reference](../reference/backends.md#mobius-oam) for model
selection, boundary conditions, and licenses.

```bash
python -m pip install 'torch==2.10.0' --index-url https://download.pytorch.org/whl/cu126
python -m pip install 'rune-mlff @ git+https://github.com/Jonsnow-willow/rune.git@7f2a36c643bb79149b4714c04263002b7aea5f92'
curl --fail --location https://ndownloader.figshare.com/files/71448163 -o model.pt
```

Set `MODEL=model.pt`. Use the direct Figshare download above. The file page can
leave a zero-byte file even when `curl` exits successfully. The checkpoint is
20,036,575 bytes with SHA-256
`971e74ddfea4026d5507bd5158c825ec4ad07fb58d287670cd3d6ecd5bff3712`.

## ILMlip

Requires Python 3.12 or newer.

See the [ILMlip reference](../reference/backends.md#ilmlip) for model selection,
boundary conditions, and licenses.

```bash
python -m pip install 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'ilmlip==1.0.0' 'vesin==0.6.2'
# Optional JAX engine for a compatible NVIDIA GPU
python -m pip install 'jax[cuda12]==0.11.2'
```

Set `DEVICE=cuda` explicitly for the JAX GPU engine with the CPU Torch wheel.
With a JAX GPU available, `DEVICE=cuda` and `DEVICE=auto` can preallocate
75% of GPU memory. With `DEVICE=cpu`, this can happen only if the C++ engine
is unavailable and ILMlip falls back to JAX. Set
`XLA_PYTHON_CLIENT_PREALLOCATE=false` on shared GPUs or `JAX_PLATFORMS=cpu`
for CPU-only jobs. The first GPU compilation can take tens of seconds to
several minutes even for small cells (216 seconds for 64 atoms with XL).
The CPU C++ engine can be faster for small cells. It needs `g++`
with OpenMP, compiles on first use, and uses `OMP_NUM_THREADS` for thread count.
Upstream selects engine, kernels, and dtype. Set `MODEL` to `OAM-S-mpa`,
`OAM-XL-mpa`, or `OAM-XXL-mpa` to select the corresponding upstream checkpoint.
The upstream default in 1.0.0 is `OAM-S-omat`. The
[upstream license](https://github.com/jhaens/ilmlip/blob/main/LICENSE.md)
covers code and weights under PolyForm-Noncommercial-1.0.0. Commercial use
requires a separate license.

## Charge-Density Environments

Keep charge-density runners separate when needed:

- the main force-field environment can stay lean
- `CHARGE_PYTHON` points to a different interpreter
- `CHARGE_SOURCE_DIR` points to a source checkout when importable packages are
  not installed in that interpreter

Typical pattern:

```text
WRITE_CHGCAR=1
CHARGE_PYTHON=/path/to/charge-env/bin/python
CHARGE_SOURCE_DIR=/path/to/backend-checkout
CHARGE_MODEL=/path/to/model
```

## Local Model Cache Convention

Historically, manual validation in this repository has used external model
stores under paths such as:

```text
/path/to/external-model-cache/
```

That is not required by VPMDK, but it is a practical place to centralize large
checkpoints outside the repository.

## ALIGNN-FF

Current upstream source supports pure PyTorch inference without DGL. The
following commit was validated with the public `alignn_ff_mptrj` checkpoint:

```bash
python -m venv /path/to/alignn-env
source /path/to/alignn-env/bin/activate
python -m pip install -e '.[test]'
python -m pip install 'alignn @ git+https://github.com/atomgptlab/alignn@45097bbf48b3ff9528519f1c7379f05c3bd88afe'
python - <<'PYCODE'
from alignn.ff.calculators import get_figshare_model_ff
print(get_figshare_model_ff(model_name="alignn_ff_mptrj"))
PYCODE
```

Validated with Python 3.13.5, PyTorch 2.8.0+cu128, ASE 3.27.0, and
jarvis-tools 2026.6.12 on CPU and NVIDIA TITAN V. Install the PyTorch build
appropriate for your hardware. For older checkpoints using DGL graphs, use
the separately validated stack below.
The adapter is optional and does not add ALIGNN to VPMDK's core dependencies.

```bash
OMP_NUM_THREADS=2 VPMDK_TEST_REAL_PYMATGEN=1 \
  VPMDK_ALIGNN_MODEL=/absolute/path/to/alignn_ff_mptrj \
  python -m pytest -q tests/integration/test_alignn.py
```

Tests skip unless `VPMDK_ALIGNN_MODEL` and the upstream calculator are available.
Set `VPMDK_ALIGNN_DEVICE` to change the test device (default `cpu`). Normal
runs can use named models; use a previously downloaded directory for offline
integration checks. Upstream owns its cache and may invalidate old cache
entries after package upgrades; retain a separate local copy if it must stay
fixed.

### Legacy DGL checkpoints on CPU and CUDA

`v12.2.2024_dft_3d_307k` passed the same CPU and GPU workflows using the
pinned ALIGNN source and editable VPMDK. The tested stack was Python 3.10.19,
torch 2.2.1+cu121, DGL 2.1.0+cu121,
torchdata 0.7.1, NumPy 1.26.4, ASE 3.25.0, pymatgen 2025.10.7,
jarvis-tools 2026.6.12, and ALIGNN 2026.11.2 at the same commit above.

A fresh environment can use these matching versions (Linux x86_64):

```bash
python3.10 -m venv /path/to/alignn-dgl-env
source /path/to/alignn-dgl-env/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy==1.26.4
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install torchdata==0.7.1
python -m pip install 'dgl==2.1.0+cu121' -f https://data.dgl.ai/wheels/cu121/repo.html
python -m pip install ase==3.25.0 pymatgen==2025.10.7 jarvis-tools==2026.6.12
python -m pip install 'alignn @ git+https://github.com/atomgptlab/alignn@45097bbf48b3ff9528519f1c7379f05c3bd88afe'
python -m pip install -e '.[test]'
```

DGL GraphBolt initially failed to import because it could not locate
`libnvrtc.so.12`. Exposing the installed NVIDIA wheel libraries fixed the
import and allowed an actual CUDA DGL graph to run:

```bash
ALIGNN_DGL_SITE=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
export LD_LIBRARY_PATH="${ALIGNN_DGL_SITE}/nvidia/cuda_nvrtc/lib:${ALIGNN_DGL_SITE}/nvidia/cusparse/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python - <<'PYCODE'
import dgl
from alignn.ff.calculators import get_figshare_model_ff
print(dgl.graph(([0, 1], [1, 0])).to("cuda").device)
print(get_figshare_model_ff(model_name="v12.2.2024_dft_3d_307k"))
PYCODE
OMP_NUM_THREADS=2 VPMDK_TEST_REAL_PYMATGEN=1 \
  VPMDK_ALIGNN_MODEL=/absolute/path/to/v12.2.2024_dft_3d_307k \
  VPMDK_ALIGNN_DEVICE=cuda python -m pytest -q tests/integration/test_alignn.py
```

For a venv inheriting packages, use the base environment's `site-packages`
location for `ALIGNN_DGL_SITE`. Set `VPMDK_ALIGNN_DEVICE=cpu` for the CPU run;
the CPU/GPU comparison test then skips. An explicit CUDA request verifies the
model parameters are on CUDA and compares energy, forces and stress against
CPU. The legacy `v5.27.2024` configuration failed gradient consistency checks
and is rejected; do not substitute it for the validated model. See the
[validation record](validation.md#2026-11-07-alignn-ff-validation).

## MACE-SOYO

Use a separate environment: MACE-SOYO has independent dependencies and a
checkpoint format different from `mace-torch`. The source examined here is
commit `3c39bc7e8b7d33c269a1b2f9127988f72a55b9a2` (version 0.1.0).
Its pinned recipe requires Python >=3.12,<3.15 and torch 2.12.0. A CUDA 12.6
build was selected explicitly to retain NVIDIA TITAN V support.

```bash
python3.13 -m venv /path/to/mace-soyo-env
source /path/to/mace-soyo-env/bin/activate
python -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install 'MACE-SOYO @ git+https://github.com/PrincessHakuryu/MACE-SOYO@3c39bc7e8b7d33c269a1b2f9127988f72a55b9a2'
python -m pip install -e '.[test]'
```

The upstream dependencies pin cuEquivariance and its CUDA/Torch ops to 0.12.0,
nvalchemi-toolkit-ops to 0.4.1, warp-lang to 1.13.0, and
TorchSim (`torch-sim-atomistic`) to 0.6.1. Direct `.pth` inference needs no AOTI export. Optional `.pt2` export requires
the target GPU, a matching `nvcc` toolkit and a C++ compiler.
Export was tested with CUDA toolkit 12.6.20.
See the [example export command](https://github.com/klxuyfk/VPMDK/blob/main/examples/mace_soyo_aoti/README.md).

```bash
OMP_NUM_THREADS=2 VPMDK_TEST_REAL_PYMATGEN=1 \
  VPMDK_MACE_SOYO_MODEL=/absolute/path/to/model.pt2 \
  VPMDK_MACE_SOYO_DEVICE=cuda:0 \
  python -m pytest -q tests/integration/test_mace_soyo.py
```

Tests skip unless `VPMDK_MACE_SOYO_MODEL` and the upstream runtime are
available. CPU inference is not supported by MACE-SOYO. Re-export the package
when changing GPU/runtime; the integration never substitutes another model or
switches an explicit CUDA request to CPU.

The cuEquivariance 0.12 binary `libcue_ops.so` contains SM 7.5 and newer
kernels, but no SM 7.0 kernel. The ordinary exporter generated a package on
TITAN V and then failed its execution check with
`cudaErrorNoKernelImageForDevice`. For that GPU use direct checkpoint
inference with `MACE_SOYO_CUEQ_METHOD=naive` in BCAR. For integration tests:

```bash
OMP_NUM_THREADS=2 VPMDK_TEST_REAL_PYMATGEN=1 \
  VPMDK_MACE_SOYO_MODEL=/absolute/path/to/mace_soyo_mptraj.pth \
  VPMDK_MACE_SOYO_CUEQ_METHOD=naive VPMDK_MACE_SOYO_DEVICE=cuda:0 \
  python -m pytest -q tests/integration/test_mace_soyo.py
```

The portable method selects cuEquivariance's PyTorch evaluator during model
construction and retains convolution metadata. Derived polynomial buffers
are kept separate from learned checkpoint entries, which still load strictly.
Installed sources and checkpoint files are unchanged. This remains CUDA
inference and does not use the unsupported accelerated kernels. See the
[validation record](validation.md#2026-11-06-mace-soyo-validation).

### Verified AOTI export

For a GPU supported by the installed CUDA/PyTorch/cuEquivariance stack:

```bash
vpmdk-mace-soyo-export \
  --ckpt-path /absolute/path/to/mace_soyo_mptraj.pth \
  --structure-file examples/mace_soyo_aoti/POSCAR \
  --output-path /absolute/path/to/model.pt2 \
  --device cuda:0 --dtype float32 \
  --max-nodes 128 --max-edges 32768 --max-graphs 16
```

`python -m vpmdk_core.mace_soyo_export` is equivalent. The command runs a
native CUDA preflight, then upstream export and compiled/eager E/F/S checks.
It publishes the package and a `.pt2.json` provenance report only after all
checks pass. Failed exports preserve any existing package. Use `--overwrite`
to explicitly replace one. `--inductor-config key=value` forwards an upstream
compiler option. Export bounds must cover the intended structures.

Use `examples/mace_soyo_aoti/BCAR`, set `MODEL` to the verified package,
and omit the direct-checkpoint `MACE_SOYO_CUEQ_METHOD=naive` tag. To require
compiled inference and compare different atom counts against the checkpoint:

```bash
OMP_NUM_THREADS=2 VPMDK_TEST_REAL_PYMATGEN=1 \
  VPMDK_REQUIRE_MACE_SOYO_AOTI=1 \
  VPMDK_MACE_SOYO_MODEL=/absolute/path/to/model.pt2 \
  VPMDK_MACE_SOYO_REFERENCE_MODEL=/absolute/path/to/mace_soyo_mptraj.pth \
  VPMDK_MACE_SOYO_DEVICE=cuda:0 \
  python -m pytest -q tests/integration/test_mace_soyo.py
```

### Experimental SM 7.0 library replacement

The standard 0.12 library pins are unchanged. An isolated Python 3.12
experiment used the same torch 2.12.0+cu126 and MACE-SOYO source, replacing
all four cuEquivariance packages together. From the repository root, with
that environment activated:

```bash
python -m pip install --no-deps --force-reinstall \
  -r docs/development/validation-data/mace-soyo/requirements-sm70-cueq.txt
```

This intentionally conflicts with MACE-SOYO's declared 0.12 pins; keep it in
a separate environment. The old torch extension has Python 3.10–3.12 wheels,
so it cannot be substituted into the original Python 3.13 environment.
The 0.6.1 library contains SM 7.0 kernels. VPMDK's version-scoped compatibility
context removes a redundant registration where a Linear evaluator is stored
under both `m` and `fallback`, retaining the same objects, tensors and Python
alias. It does not suppress missing learned parameters or use `strict=False`.
The normal 0.12 construction is unaffected.

Compilation requires matching Python development headers. The validation
used headers from an extracted `libpython3.12-dev` package via `CPATH`.
With the SM 7.0 environment activated, set the extracted package directory
and CUDA toolkit directory for your installation:

```bash
export CPATH=/path/to/python-dev/usr/include/python3.12:/path/to/python-dev/usr/include
export CUDA_HOME=/path/to/cuda-12.6
export TORCHINDUCTOR_COMPILE_THREADS=2
```

On another machine, a normal Python installation with matching development
headers can be used instead. See the dated validation record for the actual
results and package hashes; installing an old wheel alone is not evidence
that a full model works.

The 0.6.1 configuration **passed native CUDA execution and all six AOTI
integration tests on TITAN V**, including static, relaxation, MD, resident
reuse, energy gradients, and comparisons for 2/4/8 atoms. The native outputs
also matched the original 0.12 `naive` reference.

The reproducible override pins are in
[`requirements-sm70-cueq.txt`](validation-data/mace-soyo/requirements-sm70-cueq.txt).
The standard 0.12 profile remains the default. A compiled artifact and its
report must stay with the runtime that exported it; changing the libraries
requires a new export and numerical checks.
