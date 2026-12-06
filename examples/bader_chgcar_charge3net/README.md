# Bader Charges From VPMDK CHGCAR

This example predicts a `CHGCAR` for the two-atom primitive cell of diamond Si
and passes it to the Henkelman Bader executable.

The run sequence is:

```bash
vpmdk
bader CHGCAR
```

## Requirements

- A working force backend for `MLP=CHGNET`
- A working charge-density backend environment
- Henkelman's `bader` executable on `PATH`, or `BADER_BIN=/path/to/bader`

Set at least:

```bash
export VPMDK_CHARGE_SOURCE_DIR=/path/to/charge3net
export VPMDK_CHARGE_PYTHON=/path/to/charge3net-env/bin/python
```

Optional:

```bash
export VPMDK_CHARGE_MODEL=/path/to/charge3net/models/charge3net_mp.pt
export BADER_BIN=/path/to/bader
```

Alternatively, edit the commented `CHARGE_*` paths in `BCAR` if you prefer to
keep the charge-backend paths inside the example input deck.

## Run

```bash
./examples/bader_chgcar_charge3net/run.sh
```

Outputs are copied to `examples/bader_chgcar_charge3net/output/`, including
`CHGCAR`, `ACF.dat`, `BCF.dat`, and `bader.log`. The script recreates this directory on each successful run. Keep inputs you
need to retain outside `output/`. Read the outputs after the script completes.
The default valence-only run can warn about more Bader maxima than atoms
because the density can have maxima along bonds.

`reference/` contains representative calculation and analysis results.
The charge-density and Bader numbers depend on the model and checkpoint.

## Optional Frozen-Core Reference

Supply a matching Si PAW `POTCAR` and install the VTST `chgsum.pl` script.
Set `CHGSUM_BIN` if the script is outside `PATH`. Both `CHGSUM_BIN` and
`BADER_BIN` can use paths relative to the directory from which you run the script.

```bash
export VPMDK_BADER_POTCAR=/path/to/Si/POTCAR
./examples/bader_chgcar_charge3net/run.sh
```

With this option, `run.sh` enables `WRITE_AECCAR0=1`, runs
`chgsum.pl AECCAR0 CHGCAR` followed by `bader CHGCAR -ref CHGCAR_sum`,
and also saves `AECCAR0` and `CHGCAR_sum`. Keep the supplied POTCAR outside
`output/`.
The script warns when Bader reports more maxima than atoms. Inspect the basins
for possible non-nuclear maxima, which can persist with the core reference.

## Notes

- The generated `CHGCAR` contains the ML-predicted valence density. This
  example uses that density for both partitioning and charge integration.
- A VASP all-electron Bader reference combines the frozen-core density
  (`AECCAR0`) and the reconstructed valence density (`AECCAR2`).
  See the [VASP documentation for LAECHG](https://vasp.at/wiki/LAECHG).
- The ML frozen-core workflow uses `CHGCAR_sum` for partitioning and integrates
  the predicted valence density in `CHGCAR`. Use CHGCAR files written by VPMDK
  for this example. Bader 1.05 can stop with `Divide by zero in matrix inverse`
  when reading CHGCAR files written by ASE or another writer.
- `NGXF/NGYF/NGZF=24` keeps the example small. Increase the grid dimensions
  until the integrated core charge and Bader charges converge for quantitative work.
