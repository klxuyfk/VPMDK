#!/usr/bin/env bash
set -euo pipefail

POTCAR_SOURCE="${VPMDK_BADER_POTCAR:-}"
if [[ -n "${POTCAR_SOURCE}" && "${POTCAR_SOURCE}" != /* ]]; then
  POTCAR_SOURCE="${PWD}/${POTCAR_SOURCE}"
fi
if [[ -z "${VPMDK_CHARGE_SOURCE_DIR:-}" ]]; then
  echo "VPMDK_CHARGE_SOURCE_DIR is not set" >&2
  exit 1
fi

if [[ -z "${VPMDK_CHARGE_PYTHON:-}" ]]; then
  echo "VPMDK_CHARGE_PYTHON is not set" >&2
  exit 1
fi

resolve_executable() {
  local path
  path=$(type -P -- "$1") || return 1
  if [[ "${path}" != /* ]]; then
    path="${PWD}/${path}"
  fi
  printf '%s\n' "${path}"
}

run_logged() {
  local log="$1" status
  shift
  if "$@" > "${log}" 2>&1; then
    return 0
  else
    status=$?
  fi
  printf '%s failed (exit %s).\n' "${1##*/}" "${status}" >&2
  cat "${log}" >&2
  return "${status}"
}

if ! BADER_BIN=$(resolve_executable "${BADER_BIN:-bader}"); then
  echo "bader executable not found. Set BADER_BIN=/path/to/bader or put bader on PATH." >&2
  exit 1
fi
if [[ -n "${POTCAR_SOURCE}" ]]; then
  if [[ ! -f "${POTCAR_SOURCE}" || ! -r "${POTCAR_SOURCE}" ]]; then
    echo "VPMDK_BADER_POTCAR must name a readable PAW POTCAR for this POSCAR." >&2
    exit 1
  fi
  if ! CHGSUM_BIN=$(resolve_executable "${CHGSUM_BIN:-chgsum.pl}"); then
    echo "chgsum.pl not found. Set CHGSUM_BIN=/path/to/chgsum.pl or add it to PATH." >&2
    exit 1
  fi
fi

cd "$(dirname "$0")"
REPO_ROOT=$(cd ../.. && pwd)
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-vpmdk}"

WORK_DIR=$(mktemp -d)
trap 'rm -rf "${WORK_DIR}"' EXIT

for file in POSCAR INCAR BCAR; do
  cp "${file}" "${WORK_DIR}/${file}"
done
if [[ -n "${POTCAR_SOURCE}" ]]; then
  cp "${POTCAR_SOURCE}" "${WORK_DIR}/POTCAR"
  printf '\nWRITE_AECCAR0=1\n' >> "${WORK_DIR}/BCAR"
fi

(
  cd "${WORK_DIR}"
  PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}" run_logged run.log python -m vpmdk
  atom_count=$(python - <<'PY'
from ase.calculators.vasp import VaspChargeDensity

charge = VaspChargeDensity(filename="CHGCAR")
with open("run.log", "a") as log:
    print(f"Validated CHGCAR grid: {charge.chg[-1].shape}", file=log)
print(len(charge.atoms[-1]))
PY
  )
  if [[ -n "${POTCAR_SOURCE}" ]]; then
    run_logged chgsum.log "${CHGSUM_BIN}" AECCAR0 CHGCAR
    cat chgsum.log >> run.log
    run_logged bader.log "${BADER_BIN}" CHGCAR -ref CHGCAR_sum
  else
    run_logged bader.log "${BADER_BIN}" CHGCAR
  fi
  if [[ ! -f ACF.dat || ! -s ACF.dat ]]; then
    echo "Bader did not produce a nonempty ACF.dat." >&2
    cat bader.log >&2
    exit 1
  fi
  maxima=$(awk '/NUMBER OF BADER MAXIMA FOUND/ {print $NF; exit}' bader.log)
  if [[ "${maxima}" =~ ^[0-9]+$ ]] && (( maxima > atom_count )); then
    printf 'Warning: Bader found %s density maxima for %s atoms. Inspect the basins for non-nuclear maxima.\n' \
      "${maxima}" "${atom_count}" | tee -a bader.log >&2
  fi
)

rm -rf output
mkdir -p output

for file in CONTCAR OUTCAR OSZICAR vasprun.xml CHGCAR AECCAR0 CHGCAR_sum ACF.dat BCF.dat AVF.dat AtomVolumes.dat bader.log chgsum.log run.log; do
  if [[ -f "${WORK_DIR}/${file}" ]]; then
    cp "${WORK_DIR}/${file}" "output/${file}"
  fi
done

echo "bader_chgcar_charge3net finished: output/ updated"
