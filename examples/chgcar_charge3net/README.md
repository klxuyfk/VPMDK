# CHGCAR With Charge-Density Backends

This directory demonstrates optional `CHGCAR` output from the CLI and Python API.

It uses the final atomic structure from the run and predicts a charge-density grid.
The bundled input uses `CHARGE_MLP=DEEPCDP` and the upstream `bulk-si-4.pt` checkpoint.
Its SOAP settings include `sigma=1.0` and polynomial weighting with `r0=3`,
`c=4`, and `m=2`. The checkpoint produces `e/bohr3`, which VPMDK converts
to electrons per cubic ångström. Match these settings to the training
configuration when using another checkpoint. The CLI also supports
`CHARGE_MLP=CHARGE3NET` and `CHARGE_MLP=DEEPDFT`.

## Files

- `POSCAR`: conventional eight-atom diamond Si cell
- `INCAR`: requests a single-point style run and defines a small explicit fine FFT grid for a quick example run
- `BCAR`: enables `WRITE_CHGCAR` and selects the charge-density backend
- `run.sh`: CLI and API example
- `predict_api.py`: Python API example using `vpmdk.predict_charge_density(...)`
- `reference/`: generated CLI and API reference outputs

## Required Environment

Install PyTorch and DScribe in the charge-density environment. Set the path to
the upstream DeepCDP checkpoint using either environment variable below.

```bash
export VPMDK_DEEPCDP_MODEL=/path/to/bulk-si-4.pt
```

or:

```bash
export VPMDK_CHARGE_MODEL=/path/to/bulk-si-4.pt
```

For ChargE3Net, switch `CHARGE_MLP` and set the corresponding source, Python, and model values, for example:

```bash
export VPMDK_CHARGE_SOURCE_DIR=/path/to/charge3net
export VPMDK_CHARGE_PYTHON=/path/to/charge3net-env/bin/python
export VPMDK_CHARGE_MODEL=/path/to/charge3net/models/charge3net_mp.pt
```

To run a charge-density backend on GPU, set `CHARGE_DEVICE=cuda` in `BCAR` and use a compatible backend environment.

## Run

Run the CLI and API to regenerate both reference grids.

```bash
./examples/chgcar_charge3net/run.sh
```

Run only the API to write `api_CHGCAR` in the example directory by default.
Use `--output` to choose another path.

```bash
python ./examples/chgcar_charge3net/predict_api.py
```

## Notes

- Both reference grids integrate to approximately 32 valence electrons for eight Si atoms.
- This example pins `NGXF/NGYF/NGZF=24` so it finishes quickly. In real calculations you can omit them and let VPMDK derive the fine grid from `PREC`, `ENCUT`, and optional `NGX/NGY/NGZ`.
- The generated `CHGCAR` is VASP-like for the volumetric density block, but does not include PAW augmentation occupancies reconstructed from DFT.
- For DeepDFT, point `CHARGE_MODEL` at a directory with `arguments.json` and `best_model.pth`, and set `CHARGE_SOURCE_DIR` to a DeepDFT checkout if needed.
- For DeepCDP, point `CHARGE_MODEL` at a `.pt` checkpoint and provide SOAP metadata either in JSON or through `CHARGE_DEEPCDP_*` tags.
