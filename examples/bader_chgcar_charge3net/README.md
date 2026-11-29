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
`CHGCAR`, `ACF.dat`, `BCF.dat`, and `bader.log`.

`reference/` contains representative calculation and analysis results.
The charge-density and Bader numbers depend on the model and checkpoint.

## Notes

- The generated `CHGCAR` contains the ML-predicted valence density. This
  example uses that density for both partitioning and charge integration.
- A VASP all-electron Bader reference combines the frozen-core density
  (`AECCAR0`) and the reconstructed valence density (`AECCAR2`).
  See the [VASP documentation for LAECHG](https://vasp.at/wiki/LAECHG).
- An approximate reference for the ML workflow can be prepared separately by
  reconstructing the frozen-core density from the matching `POTCAR` on the
  same grid and adding it to the predicted valence density. Pass the resulting
  grid as `bader CHGCAR -ref CHGCAR_ref` to use it for partitioning while
  integrating the predicted valence density in `CHGCAR`.
- `NGXF/NGYF/NGZF=24` keeps the example small. Use production grid settings for
  quantitative work.
