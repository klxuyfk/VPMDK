"""VASP-compatible output writers used across execution modes."""

from __future__ import annotations

import contextlib
import io
import math
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import groupby
from typing import Any, List

import numpy as np
from ase import Atoms, units
from ase.constraints import FixAtoms, FixCartesian, FixScaled
from ase.data import atomic_masses, atomic_numbers

from ..settings.incar import SUPPORTED_INCAR_TAGS, _raw_incar_assignments


def _root():
    return sys.modules["vpmdk_core"]


@dataclass
class _VasprunStep:
    """Container for one ionic step written to ``vasprun.xml``."""

    cell: list[list[float]]
    scaled_positions: list[list[float]]
    forces: list[list[float]]
    stress: list[list[float]] | None
    potential_energy: float
    total_energy: float
    kinetic_energy: float
    thermostat_potential: float
    thermostat_kinetic: float
    temperature: float
    pv_term: float = 0.0
    sc_time: float = 0.0


@dataclass(frozen=True)
class _PseudoScfSettings:
    """Pseudo electronic-step settings used for VASP-compatibility output."""

    enabled: bool = False
    nelm: int = 60
    nelmin: int = 2
    nelmdl: int = 0
    ediff: float = 1.0e-4


_PSEUDO_SCF_INCAR_TAGS = frozenset({"NELM", "NELMIN", "NELMDL", "EDIFF"})
_ACTIVE_PSEUDO_SCF_SETTINGS: _PseudoScfSettings | None = None

_VASP_COMMENT_INFO_KEY = "vasp_comment"
_OUTCAR_INCAR_TAGS = SUPPORTED_INCAR_TAGS - {"LNEBCELL"}
_OUTCAR_INCAR_VALUE = re.compile(r"(?:[\d.+\-EeDd*, \t]+|\.?(?:T|F|TRUE|FALSE)\.?)", re.I)
# ASE and pymatgen identify records by substring, even on a POTCAR line.
_OUTCAR_POTCAR_CONTROL_TEXT = (
    "Iteration",
    "ISPIN",
    "ions per type",
    "NKPTS",
    "k-points in reciprocal lattice and weights",
    "running",
    "serial",
    "=",
    "E-fermi",
    "number of electron",
    "total drift:",
    "soft stop encountered!",
    "average (electrostatic) potential at core",
    "NMR quadrupolar parameters",
    "onsite density matrix",
)


@dataclass(frozen=True)
class _VaspInputPaths:
    """Selected run input paths reused by compatibility writers."""

    incar_path: str | None = None
    potcar_path: str | None = None


_ACTIVE_VASP_INPUT_PATHS: _VaspInputPaths | None = None


def _vasp_comment_from_atoms(atoms) -> str | None:
    """Return preserved POSCAR/CONTCAR comment metadata from ASE atoms."""

    info = getattr(atoms, "info", {})
    for key in (_VASP_COMMENT_INFO_KEY, "comment"):
        if key in info and info[key] is not None:
            return _root()._normalize_vasp_comment(info[key])
    return None


def _atoms_with_writable_selective_dynamics(atoms):
    """Return atoms whose per-axis constraints ASE's POSCAR writer can express.

    ``ase.io.vasp._handle_ase_constraints`` builds the selective-dynamics flags
    from FixScaled / FixAtoms / FixedPlane / FixedLine only. pymatgen's
    AseAtomsAdaptor turns a POSCAR row like ``T T F`` into **FixCartesian**,
    which matches none of them, so a partially constrained atom was written back
    to CONTCAR as fully free (``T T T``) -- while a fully fixed atom (FixAtoms)
    survived, making the corruption partial and easy to miss. The standard
    ``cp CONTCAR POSCAR`` continuation then relaxed an axis the user had frozen,
    with exit 0 and no warning; the constraint itself IS honored during the run,
    so only the recorded flags were wrong.

    The writer reads nothing from a constraint but its mask, and FixScaled's
    branch copies that mask into the flags verbatim, so restating FixCartesian as
    FixScaled ON A COPY reproduces exactly the flags the POSCAR carried. The copy
    is thrown away with the write; the atoms that keep running are untouched.
    """

    root = _root()
    fix_cartesian = getattr(root, "FixCartesian", None)
    fix_scaled = getattr(root, "FixScaled", None)
    if fix_cartesian is None or fix_scaled is None:
        return atoms
    constraints = list(getattr(atoms, "constraints", None) or [])
    if not any(isinstance(item, fix_cartesian) for item in constraints):
        return atoms

    translated = []
    for item in constraints:
        if not isinstance(item, fix_cartesian):
            translated.append(item)
            continue
        indices = getattr(item, "index", None)
        if indices is None:
            indices = getattr(item, "indices", getattr(item, "a", None))
        mask = getattr(item, "mask", None)
        if indices is None or mask is None:
            translated.append(item)
            continue
        wanted = np.asarray(mask, dtype=bool)
        try:
            scaled = fix_scaled(indices, mask=wanted)
            # Old ASE spelled this FixScaled(cell, a, mask); building it from the
            # wrong signature would not raise, it would produce a constraint that
            # silently flags the wrong axes. Only accept an object that came out
            # with the mask and atoms we asked for.
            rebuilt_mask = np.asarray(getattr(scaled, "mask", []), dtype=bool)
            rebuilt_index = np.asarray(getattr(scaled, "index", []), dtype=int)
            if rebuilt_mask.shape != wanted.shape or not np.array_equal(
                rebuilt_mask, wanted
            ):
                raise ValueError("unexpected FixScaled mask")
            if not np.array_equal(
                rebuilt_index, np.asarray(indices, dtype=int).reshape(-1)
            ):
                raise ValueError("unexpected FixScaled index")
        except Exception:
            translated.append(item)
        else:
            translated.append(scaled)

    try:
        writable = atoms.copy()
        writable.set_constraint(translated)
    except Exception:
        # Never lose the structure over a flag refinement.
        return atoms
    return writable


def _require_writable_artifact_path(path: str) -> None:
    """Reject a non-regular entry at an OUTPUT artifact path before open().

    ``open(path, "w")`` on a readerless FIFO blocks until a reader appears,
    which wedged the resident worker permanently (status busy forever, queued
    jobs starved, ``stop --force`` unable to preempt the blocked open) -- the
    write-side sibling of the input-file FIFO guard. A directory keeps its
    established IsADirectoryError classification; any other non-regular entry
    is a deterministic property of the submitted workdir, so it is an input
    error (exit 1), and a dangling symlink stays legal (open() creates the
    target, matching previous behavior).
    """

    import errno
    import stat as stat_lib

    if not os.path.lexists(path):
        return
    try:
        mode = os.stat(path).st_mode
    except OSError:
        return  # dangling symlink: open("w") creates the target
    if stat_lib.S_ISDIR(mode):
        raise IsADirectoryError(errno.EISDIR, "Is a directory", os.path.abspath(path))
    if not stat_lib.S_ISREG(mode):
        raise _root().WorkdirInputError(
            f"Output path {os.path.abspath(path)} is not a regular file; "
            "refusing to open it for writing (a FIFO would block the writer "
            "forever)."
        )


def _write_vasp_structure(path: str, atoms, *, direct: bool = True) -> None:
    """Write POSCAR/CONTCAR-style output preserving the VASP comment line."""

    _require_writable_artifact_path(path)
    buffer = io.StringIO()
    _root().write(buffer, _atoms_with_writable_selective_dynamics(atoms), format="vasp", direct=direct)
    text = buffer.getvalue()
    comment = _vasp_comment_from_atoms(atoms)
    if comment is not None:
        text = comment + "\n" + text.partition("\n")[2]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def _write_contcar_snapshot(atoms) -> None:
    """Wrap a copy for the restart file without moving the live structure."""

    snapshot = atoms.copy()
    snapshot.wrap()
    with _without_internal_isif_freeze(snapshot):
        _root()._write_vasp_structure("CONTCAR", snapshot, direct=True)


@dataclass
class _VaspCompatRecorder:
    """State tracker for VASP-like ``OUTCAR``/``OSZICAR``/``vasprun.xml`` output."""

    symbols: List[str]
    initial_cell: list[list[float]]
    initial_scaled_positions: list[list[float]]
    ibrion: int
    potim: float | None
    mdalgo: int | None
    nfree: int | None = None
    isif: int | None = None
    stress_mode: str = "none"
    neb_mode: bool = False
    pseudo_scf: _PseudoScfSettings = field(default_factory=_PseudoScfSettings)
    pstress_kbar: float | None = None
    nsw_requested: int | None = None
    oszicar_scf_header_written: bool = False
    neb_prev_positions: np.ndarray | None = None
    neb_next_positions: np.ndarray | None = None
    started_at: float = field(default_factory=time.perf_counter)
    previous_energy: float | None = None
    steps: List[_VasprunStep] = field(default_factory=list)
    hessian: np.ndarray | None = None
    smass: float | None = None
    selective_dynamics: np.ndarray | None = None


@dataclass
class _NebImageResult:
    """Final-step summary extracted from one NEB image directory."""

    image_name: str
    atoms: Any
    potential_energy: float
    forces: np.ndarray
    stress: np.ndarray | None


@dataclass
class _NebChainApproximation:
    """Approximate NEB chain components derived from neighboring images."""

    tangential_force: float
    tangent_vectors: np.ndarray
    chain_force_vectors: np.ndarray
    chain_plus_total: np.ndarray


def _coerce_neb_reference_positions(values) -> np.ndarray | None:
    """Return neighbor image positions as ``(n_atoms, 3)`` array when valid."""

    if values is None:
        return None
    try:
        array = np.asarray(values, dtype=float)
    except Exception:
        return None
    if array.ndim != 2 or array.shape[1] != 3:
        return None
    return np.array(array, dtype=float, copy=True)


def _matrix_to_nested_list(values) -> list[list[float]]:
    """Return ``values`` as nested Python ``float`` lists."""

    return np.asarray(values, dtype=float).tolist()


def _safe_get_forces(
    atoms,
    *,
    strict: bool = False,
    apply_constraint: bool = True,
) -> np.ndarray:
    """Return per-atom forces, or fail loudly when the backend has none.

    This used to fall back to ``np.zeros((N, 3))`` whenever the calculator could
    not supply forces, which turned "there are no forces" into "every force is
    exactly zero" -- the one value a VASP consumer reads as PERFECTLY CONVERGED.
    An energy-only backend selection (the documented ``MATRIS_TASK=e``, whose
    calculator stores ``results['forces'] = None`` so ``get_forces()`` returns
    None rather than raising) therefore wrote an all-zero TOTAL-FORCE table,
    ``FORCES: max atom, RMS 0.00000000 0.00000000`` and an all-zero forces varray
    for a structure with ~0.9 eV/A residual forces, then exited 0 with
    ``Calculation completed.``. Every consumer of these files -- VTST, custodian,
    a plain ``grep 'FORCES: max atom'`` -- accepted it.

    Nothing in this code base can use fabricated forces: every call site either
    writes them into VASP-format output or computes physics from them. So the
    fallback is gone and ``strict`` now only selects the wording; no test ever
    entered the fallback branch (measured), so nothing depended on the zeros.
    """

    try:
        try:
            raw_forces = atoms.get_forces(apply_constraint=apply_constraint)
        except TypeError:
            if not apply_constraint and getattr(atoms, "calc", None) is not None:
                raw_forces = atoms.calc.get_forces(atoms)
            else:
                raw_forces = atoms.get_forces()
        forces = np.asarray(raw_forces, dtype=float)
    except Exception as exc:
        raise RuntimeError(
            "VASP-compatible force output requires an ASE calculator that "
            "returns per-atom forces."
        ) from exc
    if forces.shape != (len(atoms), 3):
        if strict:
            raise RuntimeError(
                "VASP-compatible force output expected force shape "
                f"({len(atoms)}, 3), got {forces.shape}."
            )
        raise RuntimeError(
            "the backend returned no usable forces (expected shape "
            f"({len(atoms)}, 3), got {forces.shape}). A backend configured for "
            "energy only -- for example BCAR MATRIS_TASK=e -- cannot produce the "
            "forces every VASP-format output reports."
        )
    return forces


def _stress_mode_from_isif(isif: int | None) -> str:
    """Return stress output mode from VASP ``ISIF`` semantics."""

    if isif is None:
        return "none"
    if isif <= 0:
        return "none"
    if isif == 1:
        return "trace"
    return "full"


def _voigt_to_full_stress(stress_voigt: np.ndarray) -> np.ndarray:
    """Convert ASE Voigt stress ``[xx, yy, zz, yz, xz, xy]`` to 3x3 matrix."""

    xx, yy, zz, yz, xz, xy = [float(v) for v in stress_voigt]
    return np.array(
        [
            [xx, xy, xz],
            [xy, yy, yz],
            [xz, yz, zz],
        ],
        dtype=float,
    )


def _full_to_voigt_stress(stress_matrix: np.ndarray) -> np.ndarray:
    """Convert full 3x3 stress matrix to ASE Voigt convention."""

    return np.array(
        [
            float(stress_matrix[0, 0]),
            float(stress_matrix[1, 1]),
            float(stress_matrix[2, 2]),
            float(stress_matrix[1, 2]),
            float(stress_matrix[0, 2]),
            float(stress_matrix[0, 1]),
        ],
        dtype=float,
    )


def _safe_get_stress_matrix(atoms, *, mode: str) -> np.ndarray | None:
    """Return stress matrix in eV/A^3 based on output mode."""

    if mode == "none":
        return None

    try:
        raw = np.asarray(atoms.get_stress(voigt=True), dtype=float)
    except Exception:
        return None

    if raw.shape == (6,):
        stress_voigt = raw
    elif raw.shape == (3, 3):
        stress_voigt = _full_to_voigt_stress(raw)
    else:
        return None

    if mode == "trace":
        mean_pressure = float(np.mean(stress_voigt[:3]))
        stress_voigt = np.array([mean_pressure, mean_pressure, mean_pressure, 0.0, 0.0, 0.0])

    return _voigt_to_full_stress(stress_voigt)


def _minimum_image_displacement(displacement: np.ndarray, cell, pbc) -> np.ndarray:
    """Return the shortest periodic image of ``displacement``, like ASE's NEB.

    ase.mep.neb builds its tangent through ``Spring._find_mic`` ->
    ``ase.geometry.find_mic``. Skipping that here made VPMDK's reported tangent
    describe a different band from the one the optimizer actually relaxed.
    Falls back to the raw difference whenever the cell/pbc are unknown or ASE's
    helper is unavailable, so callers that legitimately have no cell (bare
    position arrays) keep their previous behavior.
    """

    if cell is None or pbc is None:
        return displacement
    try:
        if not np.any(np.asarray(pbc, dtype=bool)):
            return displacement
        cell_array = np.asarray(cell, dtype=float)
        if cell_array.shape != (3, 3) or not np.any(cell_array):
            return displacement
        find_mic = getattr(_root(), "find_mic", None)
        if find_mic is None:
            return displacement
        wrapped, _ = find_mic(np.asarray(displacement, dtype=float), cell_array, pbc)
    except Exception:
        return displacement
    return np.asarray(wrapped, dtype=float)


def _estimate_neb_chain_approximation(
    *,
    positions: np.ndarray,
    forces: np.ndarray,
    prev_positions: np.ndarray | None,
    next_positions: np.ndarray | None,
    cell=None,
    pbc=None,
    neb_forces: np.ndarray | None = None,
    total_forces: np.ndarray | None = None,
) -> _NebChainApproximation | None:
    """Estimate NEB chain vectors from neighboring image displacements.

    ``cell``/``pbc`` select the MINIMUM-IMAGE difference between neighbouring
    images. Without them the tangent came from a raw coordinate subtraction, so
    for any band whose migrating atom crosses a periodic face -- the normal way
    VASP writes fractional coordinates, and unavoidable here because
    _read_neb_image_atoms wraps every image into [0, 1) -- the OUTCAR TANGENT,
    CHAIN-FORCE and "tangential force (eV/A)" block pointed the wrong way
    (measured: 116 degrees off, z sign inverted, |tangent| 5.04 A where the
    physical image separation is 0.78 A), while ASE's own NEB engine in the very
    same run used the minimum-image tangent. Every other number in the file was
    correct, so nothing looked wrong.
    """

    if positions.shape != forces.shape or positions.ndim != 2 or positions.shape[1] != 3:
        return None

    prev = prev_positions if prev_positions is not None and prev_positions.shape == positions.shape else None
    nxt = next_positions if next_positions is not None and next_positions.shape == positions.shape else None

    if prev is not None and nxt is not None:
        tangent_raw = _minimum_image_displacement(nxt - prev, cell, pbc)
    elif nxt is not None:
        tangent_raw = _minimum_image_displacement(nxt - positions, cell, pbc)
    elif prev is not None:
        tangent_raw = _minimum_image_displacement(positions - prev, cell, pbc)
    else:
        tangent_raw = np.zeros_like(forces)

    tangent_norm = float(np.linalg.norm(tangent_raw.ravel()))
    if tangent_norm <= 1e-14:
        tangent_vectors = np.zeros_like(forces)
        tangential_force = 0.0
        chain_force_vectors = np.zeros_like(forces)
    else:
        tangent_vectors = tangent_raw / tangent_norm
        tangential_force = float(np.dot(forces.ravel(), tangent_vectors.ravel()))
        chain_force_vectors = -tangent_vectors * tangential_force

    actual = forces if total_forces is None else total_forces
    if neb_forces is None:
        chain_plus_total = actual + chain_force_vectors
    else:
        chain_force_vectors = neb_forces - actual
        chain_plus_total = neb_forces

    return _NebChainApproximation(
        tangential_force=tangential_force,
        tangent_vectors=tangent_vectors,
        chain_force_vectors=chain_force_vectors,
        chain_plus_total=chain_plus_total,
    )


def _extract_potcar_titles(path: str) -> list[str]:
    """Return POTCAR TITEL strings from ``path`` when available."""

    if not os.path.exists(path):
        return []
    titles: list[str] = []
    try:
        handle = open(path, encoding="utf-8", errors="ignore")
    except OSError:
        # POTCAR titles are optional header metadata, as in read_structure.
        return []
    with handle:
        for line in handle:
            if "TITEL" not in line or "=" not in line:
                continue
            title = line.split("=", 1)[1].strip()
            if title:
                titles.append(title)
    return titles


def _outcar_incar_lines(path: str | None, *, pseudo_scf_enabled: bool) -> list[str]:
    """Return supported settings safe to echo into the parser-facing header."""

    if path is None or not os.path.isfile(path):
        return []
    try:
        assignments = _raw_incar_assignments(path, continuation_values=True)
    except OSError:
        return []
    tags = _OUTCAR_INCAR_TAGS
    if pseudo_scf_enabled:
        tags = tags | _PSEUDO_SCF_INCAR_TAGS
    # Unimplemented flags may make readers expect nonexistent output blocks.
    # Numeric and logical values also keep free-form text out of the preamble.
    lines = []
    for key, raw_value in assignments.items():
        if key in tags and _OUTCAR_INCAR_VALUE.fullmatch(raw_value):
            # Numeric commas may delimit a list or terminate its last value.
            value = " ".join(raw_value.replace(",", " ").split())
            if value:
                lines.append(f"   {key} = {value}\n")
    return lines


def _outcar_potcar_element(title: str) -> str:
    """Normalize a POTCAR title's element as ASE's OUTCAR reader does."""

    # PAW_PBE H1.25 07Sep2000 and the all-electron H 1/r potential both identify H.
    symbol_index = 0 if "1/r potential" in title else 1
    fields = title.split()
    if len(fields) <= symbol_index:
        return ""
    symbol = fields[symbol_index].split("_", 1)[0]
    return "".join(char for char in symbol if char.isalpha())


def _append_outcar_metadata_header(handle, atoms, *, pseudo_scf_enabled: bool) -> None:
    """Append VASP-like metadata/header blocks to ``OUTCAR``."""

    paths = _ACTIVE_VASP_INPUT_PATHS or _VaspInputPaths("INCAR", "POTCAR")
    incar_echo = _outcar_incar_lines(paths.incar_path, pseudo_scf_enabled=pseudo_scf_enabled)
    if incar_echo:
        handle.write(" INCAR:\n")
        handle.writelines(incar_echo)

    # POSCAR species blocks in file order (consecutive runs of one symbol). VASP
    # prints one POTCAR per block and an "ions per type" line; ase.io.read
    # (vasp-out) rebuilds the chemical symbols from exactly these two lines and
    # takes the FIRST HALF of the "POTCAR:" lines because VASP prints each one
    # twice. Without them every ASE read of this OUTCAR raised ParseError.
    blocks = [
        (symbol, sum(1 for _ in group))
        for symbol, group in groupby(atoms.get_chemical_symbols())
    ]
    potcar_titles = _extract_potcar_titles(paths.potcar_path) if paths.potcar_path else []
    title_elements = [_outcar_potcar_element(title) for title in potcar_titles]
    if title_elements != [symbol for symbol, _ in blocks]:
        potcar_titles = [f"PAW_PBE {symbol}" for symbol, _ in blocks]
    else:
        potcar_titles = [
            f"PAW_PBE {symbol}"
            if any(marker in title for marker in _OUTCAR_POTCAR_CONTROL_TEXT)
            else title
            for title, (symbol, _) in zip(potcar_titles, blocks, strict=True)
        ]
    for _ in range(2):
        for title in potcar_titles:
            handle.write(f" POTCAR:    {title}\n")
    if blocks:
        handle.write(
            "   ions per type =      "
            + " ".join(f"{count:4d}" for _, count in blocks)
            + "\n"
        )

    cell = np.asarray(atoms.get_cell().array, dtype=float)
    if abs(np.linalg.det(cell)) > 1e-14:
        reciprocal = np.linalg.inv(cell).T
    else:
        reciprocal = np.zeros((3, 3), dtype=float)
    handle.write("      direct lattice vectors                 reciprocal lattice vectors\n")
    for direct, recip in zip(cell, reciprocal):
        handle.write(
            f"  {direct[0]:12.9f} {direct[1]:12.9f} {direct[2]:12.9f}"
            f"   {recip[0]:12.9f} {recip[1]:12.9f} {recip[2]:12.9f}\n"
        )

    handle.write(" k-points in reciprocal lattice and weights: Gamma\n")
    handle.write("   0.00000000   0.00000000   0.00000000      1.00000000\n\n")
    # pymatgen < 2026 Outcar requires the per-k-point plane-wave table; the
    # '******' overflow marker makes it record "unknown" (None) instead of a
    # fabricated number.
    handle.write("\n\n" + "-" * 104 + "\n\n\n")
    handle.write(" k-point   1 :   0.0000 0.0000 0.0000  plane waves:  ******\n\n")
    handle.write(" maximum and minimum number of plane-waves per node :    ******   ******\n\n")


def _append_kpoints_xml(parent) -> None:
    """Append a minimal Gamma-only ``kpoints`` section."""

    kpoints = ET.SubElement(parent, "kpoints")
    ET.SubElement(kpoints, "generation", {"param": "Gamma"})
    kpointlist = ET.SubElement(kpoints, "varray", {"name": "kpointlist"})
    ET.SubElement(kpointlist, "v").text = "       0.00000000       0.00000000       0.00000000 "
    weights = ET.SubElement(kpoints, "varray", {"name": "weights"})
    ET.SubElement(weights, "v").text = "       1.00000000 "


def _pseudo_scf_settings_from_incar(incar, *, enabled: bool) -> _PseudoScfSettings:
    """Return pseudo-SCF settings derived from the selected run ``INCAR``."""

    if not enabled:
        return _PseudoScfSettings(enabled=False)

    if not hasattr(incar, "get"):
        return _PseudoScfSettings(enabled=enabled)

    def _parse_int_tag(key: str, default: int) -> int:
        raw = incar.get(key, default)
        try:
            return int(float(raw))
        except (TypeError, ValueError, OverflowError):
            # OverflowError: int(float("inf"))/a huge value raises it, not
            # ValueError. This helper tolerates a malformed tag by returning the
            # default, so catch that class too instead of letting it escape.
            return default

    def _parse_float_tag(key: str, default: float) -> float:
        raw = incar.get(key, default)
        try:
            parsed = float(raw)
        except (TypeError, ValueError, OverflowError):
            return default
        if not math.isfinite(parsed):
            # A non-finite EDIFF reached the OUTCAR header writer, where
            # f"{inf:.8E}" is 'INF' and the mantissa/exponent split raises a bare
            # ValueError DURING the run -- reported as calculation_error (exit 2,
            # documented RETRYABLE) for a permanently invalid INCAR. This helper
            # already tolerates unparseable values by falling back to the
            # documented default; treat nan/inf the same way.
            print(f"Warning: Unable to parse {key}; ignoring value {raw}")
            return default
        return parsed

    nelm = max(1, _parse_int_tag("NELM", 60))
    nelmin = min(max(1, _parse_int_tag("NELMIN", 2)), nelm)
    nelmdl = _parse_int_tag("NELMDL", 0)
    ediff = max(_parse_float_tag("EDIFF", 1.0e-4), 0.0)
    return _PseudoScfSettings(
        enabled=enabled,
        nelm=nelm,
        nelmin=nelmin,
        nelmdl=nelmdl,
        ediff=ediff,
    )


@contextmanager
def _active_pseudo_scf_settings(settings: _PseudoScfSettings):
    """Temporarily expose pseudo-SCF settings to nested output writers."""

    global _ACTIVE_PSEUDO_SCF_SETTINGS
    previous = _ACTIVE_PSEUDO_SCF_SETTINGS
    _ACTIVE_PSEUDO_SCF_SETTINGS = settings
    try:
        yield
    finally:
        _ACTIVE_PSEUDO_SCF_SETTINGS = previous


@contextmanager
def _active_vasp_input_paths(paths: _VaspInputPaths):
    """Temporarily expose selected run input paths to compatibility writers."""

    global _ACTIVE_VASP_INPUT_PATHS
    previous = _ACTIVE_VASP_INPUT_PATHS
    _ACTIVE_VASP_INPUT_PATHS = paths
    try:
        yield
    finally:
        _ACTIVE_VASP_INPUT_PATHS = previous


def _selected_incar_path() -> str:
    """Return the active run ``INCAR`` path or the caller's local ``INCAR``."""

    paths = _ACTIVE_VASP_INPUT_PATHS or _VaspInputPaths()
    return paths.incar_path or "INCAR"


def _resolve_pseudo_scf_settings(*, enabled: bool) -> _PseudoScfSettings:
    """Return pseudo-SCF settings from the active run or selected ``INCAR``."""

    if _ACTIVE_PSEUDO_SCF_SETTINGS is not None:
        active = _ACTIVE_PSEUDO_SCF_SETTINGS
        return _PseudoScfSettings(
            enabled=enabled,
            nelm=active.nelm,
            nelmin=active.nelmin,
            nelmdl=active.nelmdl,
            ediff=active.ediff,
        )
    if not enabled:
        return _PseudoScfSettings(enabled=False)
    return _pseudo_scf_settings_from_incar(_root()._load_incar(_selected_incar_path()), enabled=True)


def _format_outcar_ediff(value: float) -> str:
    """Return VASP-like scientific notation for ``EDIFF`` lines in ``OUTCAR``."""

    if value == 0.0:
        return "0.0E+00"
    mantissa_text, exponent_text = f"{value:.8E}".split("E")
    digits = mantissa_text.replace(".", "").rstrip("0")
    exponent = int(exponent_text) + 1
    return f"0.{digits or '0'}E{exponent:+03d}"


def _initialize_vasp_compat_outputs(
    atoms,
    *,
    ibrion: int,
    potim: float | None = None,
    nfree: int | None = None,
    mdalgo: int | None = None,
    smass: float | None = None,
    isif: int | None = None,
    neb_mode: bool = False,
    write_oszicar_pseudo_scf: bool = False,
    neb_prev_positions: np.ndarray | None = None,
    neb_next_positions: np.ndarray | None = None,
    pstress_kbar: float | None = None,
    nsw_requested: int | None = None,
    preflight_artifacts: tuple = (),
    write_initial_contcar: bool = False,
) -> _VaspCompatRecorder:
    """Initialize compatibility outputs and return recorder state."""

    pseudo_scf = _resolve_pseudo_scf_settings(enabled=write_oszicar_pseudo_scf)
    initial_cell = _matrix_to_nested_list(atoms.get_cell().array)
    initial_scaled_positions = _matrix_to_nested_list(atoms.get_scaled_positions())
    current_positions = np.asarray(atoms.get_positions(), dtype=float)
    prev_positions = _coerce_neb_reference_positions(neb_prev_positions)
    if prev_positions is not None and prev_positions.shape != current_positions.shape:
        prev_positions = None
    next_positions = _coerce_neb_reference_positions(neb_next_positions)
    if next_positions is not None and next_positions.shape != current_positions.shape:
        next_positions = None
    recorder = _VaspCompatRecorder(
        symbols=list(atoms.get_chemical_symbols()),
        initial_cell=initial_cell,
        initial_scaled_positions=initial_scaled_positions,
        ibrion=ibrion,
        potim=potim,
        nfree=nfree,
        mdalgo=mdalgo,
        smass=smass,
        isif=isif,
        stress_mode=_stress_mode_from_isif(isif),
        neb_mode=neb_mode,
        pseudo_scf=pseudo_scf,
        neb_prev_positions=prev_positions,
        neb_next_positions=next_positions,
        pstress_kbar=pstress_kbar,
        nsw_requested=nsw_requested,
        selective_dynamics=_selective_dynamics_mask(atoms),
    )

    # One pre-computation choke point for the WRITE half of the FIFO surface
    # (the input half is _require_regular_input_file): open(..., "w") on a
    # readerless FIFO blocks forever, so a FIFO planted at any fixed artifact
    # name wedged the worker exactly like the input-side case -- and checking
    # here fails BEFORE the calculation is paid for. ONLY the artifacts every
    # mode writes are checked unconditionally: XDATCAR is MD-only and
    # CHGCAR/energy.csv are flag-gated, and checking those regardless aborted
    # an ordinary static run over an ignored CHGCAR directory that
    # _print_unused_input_notices itself calls unused.
    # The sites that KNOW they will write a conditional artifact preflight it
    # themselves (the MD observer via preflight_artifacts, run_relaxation for
    # energy.csv, run_workdir's WRITE_CHGCAR branch for CHGCAR).
    for artifact_name in (
        "OUTCAR",
        "OSZICAR",
        "vasprun.xml",
        "CONTCAR",
        *preflight_artifacts,
    ):
        _require_writable_artifact_path(artifact_name)

    with open("OUTCAR", "w", encoding="utf-8") as handle:
        with open("vasprun.xml", "w", encoding="utf-8"):
            pass
        # The suffix marks files that follow VASP's PSTRESS conventions (raw
        # stress rows, enthalpy in OSZICAR F=/E0=). Consumers that had to
        # compensate for older VPMDK output (e.g. by adding PSTRESS back
        # to the 'in kB' diagonal and P*V to OSZICAR F=) must skip their
        # workaround when it is present.
        handle.write(
            " vasp.6.x compatible output generated by VPMDK"
            " (PSTRESS: VASP convention)\n"
        )
        handle.write(f"   IBRION = {ibrion:6d}\n")
        if isif is not None:
            handle.write(f"   ISIF   = {isif:6d}\n")
        if mdalgo is not None:
            handle.write(f"   MDALGO = {mdalgo:6d}\n")
        if smass is not None:
            handle.write(f"   SMASS  = {smass}    Nose mass-parameter (am)\n")
        if potim is not None:
            handle.write(f"   POTIM  = {potim:6.4f}    time-step for ionic-motion\n")
        if nfree is not None:
            handle.write(f"   NFREE  = {nfree:6d}\n")
        if pseudo_scf.enabled:
            handle.write(" Electronic Relaxation 1\n")
            handle.write(
                f"   NELM   = {pseudo_scf.nelm:6d};   NELMIN={pseudo_scf.nelmin:3d};"
                f" NELMDL={pseudo_scf.nelmdl:3d}     # of ELM steps \n"
            )
            handle.write(
                f"   EDIFF  = {_format_outcar_ediff(pseudo_scf.ediff):>10s}"
                "   stopping-criterion for ELM\n"
            )
        handle.write(f"   ICHAIN = {0:6d}\n")
        handle.write(
            "   k-points           NKPTS =      1   k-points in BZ     NKDIM =      1"
            "   number of bands    NBANDS=      1\n"
        )
        # pymatgen's Outcar requires both NBANDS and NPLWV; '******' is VASP's
        # own overflow marker and pymatgen maps it to None (no plane waves here).
        handle.write("   total plane-waves  NPLWV = ******\n")
        handle.write(
            f"   number of dos      NEDOS =    301   number of ions     NIONS = {len(atoms):6d}\n"
        )
        handle.write("\n")
        _append_outcar_metadata_header(handle, atoms, pseudo_scf_enabled=pseudo_scf.enabled)

    with open("OSZICAR", "w", encoding="utf-8"):
        pass
    if "XDATCAR" in preflight_artifacts:
        try:
            with open("XDATCAR", "r+b") as trajectory:
                trajectory.truncate(0)
        except FileNotFoundError:
            pass
    if write_initial_contcar:
        _write_contcar_snapshot(atoms)

    return recorder


def _append_outcar_compat_step(
    step_index: int,
    atoms,
    forces: np.ndarray,
    stress_matrix: np.ndarray | None,
    pseudo_scf: _PseudoScfSettings,
    potential_energy: float,
    total_energy: float,
    kinetic_energy: float,
    thermostat_potential: float,
    thermostat_kinetic: float,
    neb_mode: bool = False,
    neb_chain: _NebChainApproximation | None = None,
    pstress_kbar: float | None = None,
    pv_term: float = 0.0,
    summary_forces: np.ndarray | None = None,
) -> None:
    """Append a VTST-friendly ionic-step block to ``OUTCAR``."""

    positions = np.asarray(atoms.get_positions(), dtype=float)
    if summary_forces is None:
        summary_forces = forces
    if summary_forces.size:
        norms = np.linalg.norm(summary_forces, axis=1)
        force_max = float(np.max(norms))
        force_rms = float(np.sqrt(np.mean(norms * norms)))
    else:
        force_max = 0.0
        force_rms = 0.0

    with open("OUTCAR", "a", encoding="utf-8") as handle:
        handle.write(
            f"\n--------------------------------------- Ionic step {step_index:8d}  -------------------------------------------\n\n"
        )
        handle.write(
            f"\n--------------------------------------- Iteration {step_index:6d}(   1)  ---------------------------------------\n"
        )
        # VASP prints the current cell in every ionic step, BEFORE the step's
        # POSITION/TOTAL-FORCE block; ase.io.read takes each frame's cell from
        # it (required property) and VASP-layout consumers (e.g. force
        # archives) pair step i with the block that precedes its forces.
        cell = np.asarray(atoms.get_cell().array, dtype=float)
        if abs(np.linalg.det(cell)) > 1e-14:
            reciprocal = np.linalg.inv(cell).T
        else:
            reciprocal = np.zeros((3, 3), dtype=float)
        handle.write(" VOLUME and BASIS-vectors are now :\n")
        handle.write(" -----------------------------------------------------------------------------\n")
        # Fixed-offset readers expect this VASP row before the volume. The
        # model supplies no plane-wave cutoff.
        handle.write("  energy-cutoff  :      ******\n")
        handle.write(f"  volume of cell : {abs(float(np.linalg.det(cell))):11.2f}\n")
        handle.write("      direct lattice vectors                 reciprocal lattice vectors\n")
        for direct, recip in zip(cell, reciprocal):
            handle.write(
                f"  {direct[0]:12.9f} {direct[1]:12.9f} {direct[2]:12.9f}"
                f"   {recip[0]:12.9f} {recip[1]:12.9f} {recip[2]:12.9f}\n"
            )
        handle.write("\n")
        handle.write(" POSITION                                       TOTAL-FORCE (eV/Angst)\n")
        handle.write(" -----------------------------------------------------------------------------------\n")
        for position, force in zip(positions, forces):
            handle.write(
                f" {position[0]:16.8f} {position[1]:16.8f} {position[2]:16.8f}"
                f" {force[0]:16.8f} {force[1]:16.8f} {force[2]:16.8f}\n"
            )
        handle.write(" -----------------------------------------------------------------------------------\n")
        drift = np.sum(forces, axis=0) if forces.size else np.zeros(3, dtype=float)
        handle.write(
            "    total drift:                               "
            f"{drift[0]:12.6f} {drift[1]:12.6f} {drift[2]:12.6f}\n\n"
        )
        handle.write(f" FORCES: max atom, RMS {force_max:16.8f} {force_rms:16.8f}\n\n")
        if stress_matrix is not None:
            xx = float(stress_matrix[0, 0])
            yy = float(stress_matrix[1, 1])
            zz = float(stress_matrix[2, 2])
            xy = float(stress_matrix[0, 1])
            yz = float(stress_matrix[1, 2])
            zx = float(stress_matrix[2, 0])
            # This block reproduces VASP's convention, NOT ASE's. The header says
            # "FORCE on cell =-STRESS", and VASP writes:
            #   Total  -> -sigma * V   in eV
            #   in kB  -> -sigma       in kBar
            # i.e. the sign is OPPOSITE to ase's tension-positive get_stress(), so a
            # COMPRESSED cell gets a POSITIVE external pressure. ASE's own OUTCAR
            # parser encodes exactly that (`stress_arr = -np.array(stress)` then
            # `* 1e-1 * ase.units.GPa`), so emitting +sigma here made every reader
            # see the stress, the pressure and all six components sign-inverted --
            # and drove "expand while the pressure is positive" lattice loops the
            # wrong way. `stress_matrix` stays ASE-signed eV/A^3 everywhere inside
            # VPMDK; the flip belongs to the VASP file format only.
            to_kbar = -1.0 / _root().KBAR_TO_EV_PER_A3
            volume = -float(atoms.get_volume())
            # PSTRESS, as VASP prints it (force.F, FORMAT 7262): the 'Total' and
            # 'in kB' rows are the RAW stress tensor TSIF (no PSTRESS term), the
            # 'external pressure' is trace/3 - PSTRESS (~0 for a cell
            # equilibrated at PSTRESS) and the 'Pullay stress' field echoes
            # PSTRESS. vasprun.xml's stress varray is the same raw TSIF
            # (main.F: XML_STRESS(TSIF*EVTOJ*1E22/OMEGA)).
            pullay_kbar = float(pstress_kbar) if pstress_kbar is not None else 0.0
            ext_pressure = (xx + yy + zz) / 3.0 * to_kbar - pullay_kbar
            handle.write("  FORCE on cell =-STRESS in cart. coord.  units (eV):\n")
            handle.write("  Direction    XX          YY          ZZ          XY          YZ          ZX\n")
            handle.write("  -------------------------------------------------------------------------------------\n")
            handle.write(
                f"  Total   {xx * volume:11.5f}"
                f" {yy * volume:11.5f}"
                f" {zz * volume:11.5f}"
                f" {xy * volume:11.5f} {yz * volume:11.5f} {zx * volume:11.5f}\n"
            )
            handle.write(
                f"  in kB   {xx * to_kbar:11.2f}"
                f" {yy * to_kbar:11.2f}"
                f" {zz * to_kbar:11.2f}"
                f" {xy * to_kbar:11.2f} {yz * to_kbar:11.2f} {zx * to_kbar:11.2f}\n"
            )
            handle.write(
                f"  external pressure = {ext_pressure:11.2f} kB  Pullay stress ="
                f" {pullay_kbar:11.2f} kB\n\n"
            )
        if neb_mode:
            if neb_chain is None:
                tangential_force = 0.0
                tangent_vectors = np.zeros_like(forces)
                chain_force_vectors = np.zeros_like(forces)
                chain_plus_total = forces
            else:
                tangential_force = float(neb_chain.tangential_force)
                tangent_vectors = np.asarray(neb_chain.tangent_vectors, dtype=float)
                if tangent_vectors.shape != forces.shape:
                    tangent_vectors = np.zeros_like(forces)
                chain_force_vectors = np.asarray(neb_chain.chain_force_vectors, dtype=float)
                if chain_force_vectors.shape != forces.shape:
                    chain_force_vectors = np.zeros_like(forces)
                chain_plus_total = np.asarray(neb_chain.chain_plus_total, dtype=float)
                if chain_plus_total.shape != forces.shape:
                    chain_plus_total = forces

            handle.write(
                # VTST expects exactly two numeric fields and reads the final
                # field as the signed tangential force used by nebspline.pl.
                " NEB: projections on to tangent (spring, REAL) "
                f"{0.0:12.6f} {tangential_force:12.6f}\n\n"
            )
        handle.write("  FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\n")
        handle.write("  ---------------------------------------------------\n")
        handle.write(f"  free  energy   TOTEN  = {potential_energy:18.8f} eV\n")
        # VASP leaves one blank line here; ASE reads energy(sigma->0) from the
        # 4th line after the header and otherwise hit 'kinetic energy EKIN'.
        handle.write("\n")
        handle.write(
            f"  energy  without entropy={potential_energy:18.8f}  "
            f"energy(sigma->0) ={potential_energy:18.8f}\n"
        )
        handle.write(f"  kinetic energy EKIN   = {kinetic_energy:16.6f}\n")
        handle.write(f"  nose potential ES     = {thermostat_potential:16.6f}\n")
        handle.write(f"  nose kinetic   EPS    = {thermostat_kinetic:16.6f}\n")
        handle.write(f"  total energy   ETOTAL = {total_energy:16.6f} eV\n\n")
        if pstress_kbar:
            # main.F FORMAT 7264: VASP adds PSTRESS*V to TOTEN and prints it.
            handle.write(
                f"  enthalpy is  TOTEN    = {potential_energy + pv_term:18.8f} eV   P V={pv_term:18.8f}\n\n"
            )
        if neb_mode:
            handle.write(f"  tangential force (eV/A) {tangential_force:16.6f}\n")
            handle.write(" TANGENT                                        CHAIN-FORCE (eV/Angst)\n")
            handle.write(" -------------------------------------------------------------------------------\n")
            for tangent, chain_force in zip(tangent_vectors, chain_force_vectors):
                handle.write(
                    f" {tangent[0]:12.6f} {tangent[1]:12.6f} {tangent[2]:12.6f}"
                    f" {chain_force[0]:16.6f} {chain_force[1]:12.6f} {chain_force[2]:12.6f}\n"
                )
            handle.write(" -------------------------------------------------------------------------------\n\n")
            handle.write(" CHAIN + TOTAL  (eV/Angst)\n")
            handle.write(" ----------------------------------------------\n")
            for force in chain_plus_total:
                handle.write(f" {force[0]:12.5f} {force[1]:12.5f} {force[2]:12.5f}\n")
            handle.write(" ----------------------------------------------\n\n")


def _append_oszicar_compat_step(
    recorder: _VaspCompatRecorder,
    step_index: int,
    *,
    potential_energy: float,
    total_energy: float,
    kinetic_energy: float,
    thermostat_potential: float,
    thermostat_kinetic: float,
    temperature: float,
    forces: np.ndarray | None = None,
    pv_term: float = 0.0,
) -> None:
    """Append one ionic step to ``OSZICAR``."""

    # VASP adds PV after the electronic steps and before writing the ionic
    # summary, including the F and E0 columns in MD.
    enthalpy = potential_energy + pv_term
    delta = 0.0 if recorder.previous_energy is None else enthalpy - recorder.previous_energy
    recorder.previous_energy = enthalpy

    with open("OSZICAR", "a", encoding="utf-8") as handle:
        if recorder.pseudo_scf.enabled:
            if not recorder.oszicar_scf_header_written:
                handle.write("       N       E                     dE             d eps       ncg     rms          rms(c)\n")
                recorder.oszicar_scf_header_written = True
            if forces is not None and forces.size:
                force_rms = float(np.sqrt(np.mean(np.sum(forces * forces, axis=1))))
                ncg = max(1, int(12 * len(forces)))
            else:
                force_rms = 0.0
                ncg = 1
            handle.write(
                f"DAV: {1:3d} {potential_energy:21.12E} "
                f"{_root()._format_oszicar_residual(0.0):>14s} {_root()._format_oszicar_residual(0.0):>14s} "
                f"{ncg:7d} {_root()._format_oszicar_residual(force_rms):>12s}\n"
            )

        if recorder.ibrion == 0:
            handle.write(
                f"{step_index:7d} T={temperature:8.1f} "
                f"E= {_root()._format_oszicar_energy(total_energy)} "
                f"F= {_root()._format_oszicar_energy(enthalpy)} "
                f"E0= {_root()._format_oszicar_energy(enthalpy)}  "
                f"EK= {_root()._format_oszicar_energy(kinetic_energy)} "
                f"SP= {_root()._format_oszicar_energy(thermostat_potential)} "
                f"SK= {_root()._format_oszicar_energy(thermostat_kinetic)}\n"
            )
        else:
            handle.write(
                f"{step_index:4d} F= {_root()._format_oszicar_energy(enthalpy)} "
                f"E0= {_root()._format_oszicar_energy(enthalpy)}  "
                f"d E = {_root()._format_oszicar_energy(delta)}\n"
            )


def _pressure_volume_energy(atoms: Atoms, pstress_kbar: float | None) -> float:
    """Return the pressure–volume term in eV for the current structure."""

    if not pstress_kbar:
        return 0.0
    volume = abs(float(np.linalg.det(atoms.get_cell().array)))
    return pstress_kbar * _root().KBAR_TO_EV_PER_A3 * volume


_INTERNAL_ISIF_FREEZE_MARKER = "_vpmdk_internal_isif_freeze"


@contextlib.contextmanager
def _without_internal_isif_freeze(atoms):
    """Preserve the user's selective-dynamics flags in CONTCAR."""

    constraints = getattr(atoms, "constraints", None)
    if not constraints:
        yield
        return
    try:
        constraint_list = list(constraints)
    except TypeError:
        constraint_list = [constraints]
    remaining = [
        item
        for item in constraint_list
        if not getattr(item, _INTERNAL_ISIF_FREEZE_MARKER, False)
    ]
    if len(remaining) == len(constraint_list):
        yield
        return
    atoms.set_constraint(remaining)
    try:
        yield
    finally:
        atoms.set_constraint(constraint_list)


def _record_vasp_compat_step(
    recorder: _VaspCompatRecorder,
    atoms,
    *,
    step_index: int,
    potential_energy: float,
    total_energy: float,
    kinetic_energy: float = 0.0,
    thermostat_potential: float = 0.0,
    thermostat_kinetic: float = 0.0,
    temperature: float = 0.0,
    sc_time: float = 0.0,
    strict_forces: bool = False,
    apply_force_constraints: bool = True,
    neb_forces: np.ndarray | None = None,
) -> None:
    """Capture step data and append compatibility records."""

    forces = _safe_get_forces(atoms, strict=strict_forces, apply_constraint=False)
    summary_forces = forces
    if apply_force_constraints and getattr(atoms, "constraints", None):
        summary_forces = forces.copy()
        for constraint in atoms.constraints:
            if not getattr(constraint, _INTERNAL_ISIF_FREEZE_MARKER, False):
                constraint.adjust_forces(atoms, summary_forces)
    stress_matrix = _safe_get_stress_matrix(atoms, mode=recorder.stress_mode)
    cell = atoms.get_cell().array
    pv_term = _pressure_volume_energy(atoms, recorder.pstress_kbar)
    if recorder.ibrion == 0:
        total_energy += pv_term
    neb_chain = None
    if recorder.neb_mode:
        neb_chain = _estimate_neb_chain_approximation(
            positions=np.asarray(atoms.get_positions(), dtype=float),
            forces=summary_forces,
            prev_positions=recorder.neb_prev_positions,
            next_positions=recorder.neb_next_positions,
            cell=np.asarray(atoms.get_cell(), dtype=float),
            pbc=np.asarray(atoms.get_pbc(), dtype=bool),
            neb_forces=neb_forces,
            total_forces=forces,
        )
    _append_outcar_compat_step(
        step_index,
        atoms,
        forces,
        stress_matrix,
        recorder.pseudo_scf,
        potential_energy,
        total_energy,
        kinetic_energy,
        thermostat_potential,
        thermostat_kinetic,
        recorder.neb_mode,
        neb_chain=neb_chain,
        pstress_kbar=recorder.pstress_kbar,
        pv_term=pv_term,
        summary_forces=neb_forces if neb_forces is not None else summary_forces,
    )
    _append_oszicar_compat_step(
        recorder,
        step_index,
        potential_energy=potential_energy,
        total_energy=total_energy,
        kinetic_energy=kinetic_energy,
        thermostat_potential=thermostat_potential,
        thermostat_kinetic=thermostat_kinetic,
        temperature=temperature,
        forces=summary_forces,
        pv_term=pv_term,
    )
    recorder.steps.append(
        _VasprunStep(
            cell=_matrix_to_nested_list(cell),
            scaled_positions=_matrix_to_nested_list(atoms.get_scaled_positions()),
            forces=forces.tolist(),
            stress=None if stress_matrix is None else stress_matrix.tolist(),
            potential_energy=float(potential_energy),
            total_energy=float(total_energy),
            kinetic_energy=float(kinetic_energy),
            thermostat_potential=float(thermostat_potential),
            thermostat_kinetic=float(thermostat_kinetic),
            temperature=float(temperature),
            pv_term=pv_term,
            sc_time=float(sc_time),
        )
    )


def _append_structure_xml(
    parent,
    *,
    cell: list[list[float]],
    scaled_positions: list[list[float]],
    name: str | None = None,
    selective_dynamics: np.ndarray | None = None,
):
    """Append a minimal VASP-like ``structure`` node."""

    attrs = {"name": name} if name is not None else {}
    structure = ET.SubElement(parent, "structure", attrs)
    crystal = ET.SubElement(structure, "crystal")

    basis = ET.SubElement(crystal, "varray", {"name": "basis"})
    cell_array = np.asarray(cell, dtype=float)
    for vector in cell_array:
        ET.SubElement(basis, "v").text = (
            f"{vector[0]:16.8f} {vector[1]:16.8f} {vector[2]:16.8f}"
        )

    volume = float(abs(np.linalg.det(cell_array)))
    ET.SubElement(crystal, "i", {"name": "volume"}).text = f"{volume:16.8f}"

    rec_basis = ET.SubElement(crystal, "varray", {"name": "rec_basis"})
    if abs(np.linalg.det(cell_array)) > 1e-14:
        reciprocal = np.linalg.inv(cell_array).T
    else:
        reciprocal = np.zeros((3, 3), dtype=float)
    for vector in reciprocal:
        ET.SubElement(rec_basis, "v").text = (
            f"{vector[0]:16.8f} {vector[1]:16.8f} {vector[2]:16.8f}"
        )

    positions = ET.SubElement(structure, "varray", {"name": "positions"})
    for row in scaled_positions:
        ET.SubElement(positions, "v").text = f"{row[0]:16.8f} {row[1]:16.8f} {row[2]:16.8f}"
    if selective_dynamics is not None:
        flags = ET.SubElement(structure, "varray", {"name": "selective", "type": "logical"})
        for row in selective_dynamics:
            ET.SubElement(flags, "v", {"type": "logical"}).text = "  ".join("T" if free else "F" for free in row)

    return structure


def _build_atominfo_xml(parent, symbols: List[str]) -> None:
    """Append a compact ``atominfo`` section."""

    atominfo = ET.SubElement(parent, "atominfo")
    ET.SubElement(atominfo, "atoms").text = str(len(symbols))

    type_runs: list[tuple[str, int]] = []
    for symbol in symbols:
        if type_runs and type_runs[-1][0] == symbol:
            previous_symbol, previous_count = type_runs[-1]
            type_runs[-1] = (previous_symbol, previous_count + 1)
        else:
            type_runs.append((symbol, 1))
    ET.SubElement(atominfo, "types").text = str(len(type_runs))

    atom_array = ET.SubElement(atominfo, "array", {"name": "atoms"})
    ET.SubElement(atom_array, "field", {"type": "string"}).text = "element"
    atom_set = ET.SubElement(atom_array, "set")
    for symbol in symbols:
        row = ET.SubElement(atom_set, "rc")
        ET.SubElement(row, "c").text = symbol

    type_array = ET.SubElement(atominfo, "array", {"name": "atomtypes"})
    ET.SubElement(type_array, "field", {"type": "int"}).text = "atomspertype"
    ET.SubElement(type_array, "field", {"type": "string"}).text = "element"
    ET.SubElement(type_array, "field", {"type": "float"}).text = "mass"
    ET.SubElement(type_array, "field", {"type": "float"}).text = "valence"
    ET.SubElement(type_array, "field", {"type": "string"}).text = "pseudopotential"
    type_set = ET.SubElement(type_array, "set")
    for symbol, count in type_runs:
        atomic_number = atomic_numbers.get(symbol, 0)
        mass = (
            float(atomic_masses[atomic_number])
            if atomic_number > 0
            else 1.0
        )
        row = ET.SubElement(type_set, "rc")
        ET.SubElement(row, "c").text = str(count)
        ET.SubElement(row, "c").text = symbol
        ET.SubElement(row, "c").text = f"{mass:8.4f}"
        ET.SubElement(row, "c").text = f"{0.0:8.4f}"
        ET.SubElement(row, "c").text = f"PAW_PBE {symbol}"


def _vasp_element_masses(symbols: list[str]) -> list[float]:
    numbers = [atomic_numbers.get(symbol, 0) for symbol in symbols]
    return [float(atomic_masses[number]) if number > 0 else 1.0 for number in numbers]


def _mass_normalized_hessian(
    force_constants: np.ndarray,
    symbols: list[str],
) -> np.ndarray:
    """Return a symmetric VASP-style mass-normalized Hessian."""

    fc = np.asarray(force_constants, dtype=float)
    num_atoms = len(symbols)
    expected_shape = (num_atoms, num_atoms, 3, 3)
    if fc.shape != expected_shape:
        raise ValueError(
            "force constants must have shape "
            f"{expected_shape}, got {fc.shape}."
        )

    masses = _vasp_element_masses(symbols)
    hessian = np.zeros((num_atoms * 3, num_atoms * 3), dtype=float)
    for i in range(num_atoms):
        for j in range(num_atoms):
            scale = np.sqrt(masses[i] * masses[j])
            hessian[i * 3 : (i + 1) * 3, j * 3 : (j + 1) * 3] = (
                -fc[i, j] / scale
            )
    return (hessian + hessian.T) * 0.5


def _append_dynmat_xml(parent, recorder: _VaspCompatRecorder) -> None:
    """Append VASP-like dynamical-matrix data for phonopy ``--fc`` parsing."""

    if recorder.hessian is None:
        return
    dynmat = ET.SubElement(parent, "dynmat")
    varray = ET.SubElement(dynmat, "varray", {"name": "hessian"})
    for row in recorder.hessian:
        ET.SubElement(varray, "v").text = " ".join(f"{value:18.10f}" for value in row)


def _selective_dynamics_mask(atoms: Atoms) -> np.ndarray | None:
    free = np.ones((len(atoms), 3), dtype=bool)
    for constraint in getattr(atoms, "constraints", ()):
        if isinstance(constraint, FixAtoms):
            free[constraint.get_indices()] = False
        elif isinstance(constraint, (FixCartesian, FixScaled)):
            free[constraint.get_indices()] &= ~constraint.mask
    return free if not free.all() else None


def _append_outcar_vibrations(atoms: Atoms, hessian: np.ndarray) -> None:
    """Print normal modes for the free Cartesian components of the Hessian."""

    free = _selective_dynamics_mask(atoms)
    if free is None:
        free = np.ones((len(atoms), 3), dtype=bool)
    free_components = free.ravel()
    if not free_components.all():
        hessian = hessian[np.ix_(free_components, free_components)]
    # The XML Hessian is the negative of the usual dynamical matrix. Ascending
    # eigenvalues therefore give real frequencies in descending order first.
    eigenvalues, eigenvectors = np.linalg.eigh(hessian)
    thz = np.sqrt(np.abs(eigenvalues)) * (1000.0 * units.fs / (2.0 * np.pi))
    mev = thz * (1e15 * units._hplanck / units._e)
    positions = atoms.get_positions()
    vector = np.zeros((len(atoms), 3))
    with open("OUTCAR", "a", encoding="utf-8") as handle:
        handle.write(" \n Eigenvectors and eigenvalues of the dynamical matrix\n")
        handle.write(" ----------------------------------------------------\n \n \n")
        for index, (value, frequency, energy) in enumerate(zip(eigenvalues, thz, mev)):
            label = "f/i=" if value > 0.0 else "f  ="
            handle.write(
                f"{index + 1:4d} {label}{frequency:12.6f} THz "
                f"{2.0 * np.pi * frequency:12.6f} 2PiTHz"
                f"{energy / (1000.0 * units.invcm):12.6f} cm-1 {energy:12.6f} meV\n"
            )
            handle.write("             X         Y         Z           dx          dy          dz\n")
            vector[free] = eigenvectors[:, index]
            for (x, y, z), displacement, free_axes in zip(positions, vector, free):
                components = "".join(
                    f"{value:12.6f}" if is_free else f"{0:12d}"
                    for value, is_free in zip(displacement, free_axes)
                )
                handle.write(f"{x:14.6f}{y:10.6f}{z:10.6f} {components}  \n")
            handle.write(" \n")


def _append_scstep_xml(parent, step: _VasprunStep) -> None:
    """Append the ``scstep`` block every VASP XML reader expects.

    Written for EVERY ionic step, not just when pseudo-SCF output is enabled.
    ``scstep`` is not decoration: ase.io.vasp.read_vasp_xml does
    ``step.findall("scstep/energy")[-1]`` with no guard, so a vasprun.xml without
    it raised IndexError and could not be opened by ASE AT ALL -- and pymatgen
    does not even fail, it warns once and returns ``inf eV`` from
    ``Vasprun.final_energy``, which a formation-energy or phase-diagram pipeline
    ingests silently. Since WRITE_PSEUDO_SCF defaults to 0, that was the DEFAULT
    output of this tool. The repo's own tests never saw it because they re-parse
    the file with ElementTree instead of round-tripping through either reader.

    What stays behind the pseudo-SCF gate is the fabricated SCF *ladder*
    (NELM/NELMIN/EDIFF metadata, the ``totalsc`` timing, the OUTCAR iteration
    blocks); one scstep carrying the ionic step's converged energy is simply what
    makes the file readable.
    """

    scstep = ET.SubElement(parent, "scstep")
    ET.SubElement(scstep, "time", {"name": "dav"}).text = f"{step.sc_time:8.2f} {step.sc_time:8.2f}"
    ET.SubElement(scstep, "time", {"name": "total"}).text = (
        f"{step.sc_time:8.2f} {step.sc_time:8.2f}"
    )
    energy = ET.SubElement(scstep, "energy")
    ET.SubElement(energy, "i", {"name": "e_fr_energy"}).text = f"{step.potential_energy:16.8f}"
    ET.SubElement(energy, "i", {"name": "e_wo_entrp"}).text = f"{step.potential_energy:16.8f}"
    ET.SubElement(energy, "i", {"name": "e_0_energy"}).text = f"{step.potential_energy:16.8f}"


def _write_vasprun_xml(
    recorder: _VaspCompatRecorder, final_atoms, *, neb_converged: bool | None = None,
) -> None:
    """Write a minimal ``vasprun.xml`` with ionic-step data."""

    root = ET.Element("modeling")
    generator = ET.SubElement(root, "generator")
    ET.SubElement(generator, "i", {"name": "program", "type": "string"}).text = "VPMDK"
    ET.SubElement(generator, "i", {"name": "version", "type": "string"}).text = "0"

    incar = ET.SubElement(root, "incar")
    ET.SubElement(incar, "i", {"name": "IBRION", "type": "int"}).text = str(recorder.ibrion)
    if recorder.isif is not None:
        ET.SubElement(incar, "i", {"name": "ISIF", "type": "int"}).text = str(recorder.isif)
    # The REQUESTED NSW, not the performed step count: pymatgen's
    # Vasprun.converged_ionic rule is 'converged iff len(ionic_steps) <
    # NSW', exactly what real VASP's echo satisfies -- echoing len(steps)
    # made every converged relaxation read converged=False (constant,
    # information-free), so custodian/atomate2-style gates re-ran healthy
    # runs. Fallback to len(steps) only for direct library callers that
    # never knew the INCAR value.
    ET.SubElement(incar, "i", {"name": "NSW", "type": "int"}).text = str(
        recorder.nsw_requested
        if recorder.nsw_requested is not None
        else len(recorder.steps)
    )
    if recorder.pseudo_scf.enabled:
        ET.SubElement(incar, "i", {"name": "NELM", "type": "int"}).text = str(recorder.pseudo_scf.nelm)
        ET.SubElement(incar, "i", {"name": "NELMIN", "type": "int"}).text = str(recorder.pseudo_scf.nelmin)
        ET.SubElement(incar, "i", {"name": "NELMDL", "type": "int"}).text = str(recorder.pseudo_scf.nelmdl)
        ET.SubElement(incar, "i", {"name": "EDIFF", "type": "float"}).text = (
            f"{recorder.pseudo_scf.ediff:.8E}"
        )
    if recorder.potim is not None:
        ET.SubElement(incar, "i", {"name": "POTIM", "type": "float"}).text = f"{recorder.potim:.6f}"
    if recorder.nfree is not None:
        ET.SubElement(incar, "i", {"name": "NFREE", "type": "int"}).text = str(recorder.nfree)
    if recorder.mdalgo is not None:
        ET.SubElement(incar, "i", {"name": "MDALGO", "type": "int"}).text = str(recorder.mdalgo)
    if recorder.smass is not None:
        ET.SubElement(incar, "i", {"name": "SMASS", "type": "float"}).text = str(recorder.smass)
    if recorder.pstress_kbar is not None:
        # Real VASP echoes PSTRESS in BOTH <incar> and <parameters>, and ASE's
        # read_vasp_xml depends on parameters['pstress'] to subtract the PV
        # term it knows the calculation-level energies contain (MR 2685).
        # This echo and the PV term in the energy fields below must always
        # land TOGETHER: either half alone shifts every ASE reader by +-PV.
        ET.SubElement(incar, "i", {"name": "PSTRESS", "type": "float"}).text = (
            f"{recorder.pstress_kbar:.8f}"
        )

    _append_structure_xml(
        root,
        name="primitive_cell",
        cell=recorder.initial_cell,
        scaled_positions=recorder.initial_scaled_positions,
    )
    primitive_index = ET.SubElement(root, "varray", {"name": "primitive_index"})
    for index in range(1, len(recorder.symbols) + 1):
        ET.SubElement(primitive_index, "v").text = f"{index:9d} "

    _append_kpoints_xml(root)

    parameters = ET.SubElement(root, "parameters")
    electronic = ET.SubElement(parameters, "separator", {"name": "electronic"})
    ET.SubElement(electronic, "i", {"name": "NELM", "type": "int"}).text = str(
        recorder.pseudo_scf.nelm
    )
    if recorder.pseudo_scf.enabled:
        ET.SubElement(electronic, "i", {"name": "NELMDL", "type": "int"}).text = str(
            recorder.pseudo_scf.nelmdl
        )
        ET.SubElement(electronic, "i", {"name": "NELMIN", "type": "int"}).text = str(
            recorder.pseudo_scf.nelmin
        )
        ET.SubElement(electronic, "i", {"name": "EDIFF", "type": "float"}).text = (
            f"{recorder.pseudo_scf.ediff:.8E}"
        )
        ET.SubElement(electronic, "i", {"name": "NBANDS", "type": "int"}).text = str(
            max(1, 4 * len(recorder.symbols))
        )
    ionic = ET.SubElement(parameters, "separator", {"name": "ionic"})
    ET.SubElement(ionic, "i", {"name": "IBRION", "type": "int"}).text = str(recorder.ibrion)
    if recorder.isif is not None:
        ET.SubElement(ionic, "i", {"name": "ISIF", "type": "int"}).text = str(recorder.isif)
    nsw = recorder.nsw_requested if recorder.nsw_requested is not None else len(recorder.steps)
    if neb_converged is not None:
        # The NEB summary lists images, not optimizer steps. Encode convergence
        # for pymatgen's len(ionic_steps) < parameters['NSW'] check.
        nsw = len(recorder.steps) + int(neb_converged)
    ET.SubElement(ionic, "i", {"name": "NSW", "type": "int"}).text = str(nsw)
    if recorder.potim is not None:
        ET.SubElement(ionic, "i", {"name": "POTIM", "type": "float"}).text = f"{recorder.potim:.6f}"
    if recorder.nfree is not None:
        ET.SubElement(ionic, "i", {"name": "NFREE", "type": "int"}).text = str(recorder.nfree)
    if recorder.pstress_kbar is not None:
        # See the <incar> echo above: ASE reads parameters['pstress'] (names
        # are lowercased by its parser) to undo the PV term.
        ET.SubElement(ionic, "i", {"name": "PSTRESS", "type": "float"}).text = (
            f"{recorder.pstress_kbar:.8f}"
        )

    _build_atominfo_xml(root, recorder.symbols)
    _append_dynmat_xml(root, recorder)
    _append_structure_xml(
        root,
        name="initialpos",
        cell=recorder.initial_cell,
        scaled_positions=recorder.initial_scaled_positions,
        selective_dynamics=recorder.selective_dynamics,
    )

    for step in recorder.steps:
        calculation = ET.SubElement(root, "calculation")
        _append_scstep_xml(calculation, step)
        _append_structure_xml(
            calculation,
            cell=step.cell,
            scaled_positions=step.scaled_positions,
        )

        forces = ET.SubElement(calculation, "varray", {"name": "forces"})
        for row in step.forces:
            ET.SubElement(forces, "v").text = f"{row[0]:16.8f} {row[1]:16.8f} {row[2]:16.8f}"
        if step.stress is not None:
            # VASP writes this varray in kBar with the sign opposite to ASE's
            # tension-positive stress: ase.io.vasp.read_vasp_xml converts it with
            # `stress *= -0.1 * GPa`. Emitting the raw ASE eV/A^3 matrix therefore
            # handed every standard reader (ASE, pymatgen) a stress scaled by
            # -1/1602.18 with no error at all. _read_last_vasprun_step undoes this
            # when VPMDK reads its own NEB image output back.
            stress = ET.SubElement(calculation, "varray", {"name": "stress"})
            stress_to_kbar = -1.0 / _root().KBAR_TO_EV_PER_A3
            # Raw tensor, like OUTCAR's 'in kB' row: VASP writes
            # XML_STRESS(TSIF*EVTOJ*1E22/OMEGA) without any PSTRESS term.
            for row in step.stress:
                ET.SubElement(stress, "v").text = (
                    f"{row[0] * stress_to_kbar:16.8f}"
                    f" {row[1] * stress_to_kbar:16.8f}"
                    f" {row[2] * stress_to_kbar:16.8f}"
                )

        energy = ET.SubElement(calculation, "energy")
        # Real VASP writes the ENTHALPY E + PSTRESS*V into the calculation-
        # level energy fields when PSTRESS is set, while scstep and OUTCAR
        # keep the plain E (measured on ASE's real-VASP testdata
        # vasprun_pstress.xml: calculation e_fr_energy differs from the last
        # scstep by exactly PSTRESS*V). pymatgen's Vasprun applies no
        # correction, so writing plain E here made every enthalpy/EOS
        # consumer differ from a real VASP run by PSTRESS*V per structure;
        # ASE's reader subtracts parameters['pstress']*V (MR 2685), which the
        # echoes above make available -- both halves must stay together.
        enthalpy = step.potential_energy + step.pv_term
        ET.SubElement(energy, "i", {"name": "e_fr_energy"}).text = f"{enthalpy:16.8f}"
        ET.SubElement(energy, "i", {"name": "e_wo_entrp"}).text = f"{enthalpy:16.8f}"
        ET.SubElement(energy, "i", {"name": "e_0_energy"}).text = f"{enthalpy:16.8f}"
        ET.SubElement(energy, "i", {"name": "kinetic"}).text = f"{step.kinetic_energy:16.8f}"
        ET.SubElement(energy, "i", {"name": "nosepot"}).text = f"{step.thermostat_potential:16.8f}"
        ET.SubElement(energy, "i", {"name": "nosekinetic"}).text = f"{step.thermostat_kinetic:16.8f}"
        ET.SubElement(energy, "i", {"name": "total"}).text = f"{step.total_energy:16.8f}"
        if recorder.pseudo_scf.enabled:
            ET.SubElement(calculation, "time", {"name": "totalsc"}).text = (
                f"{step.sc_time:8.2f} {step.sc_time:8.2f}"
            )

    _append_structure_xml(
        root,
        name="finalpos",
        cell=_matrix_to_nested_list(final_atoms.get_cell().array),
        scaled_positions=_matrix_to_nested_list(final_atoms.get_scaled_positions()),
        selective_dynamics=_selective_dynamics_mask(final_atoms),
    )

    tree = ET.ElementTree(root)
    ET.indent(tree, space=" ")
    tree.write("vasprun.xml", encoding="utf-8", xml_declaration=True)


def _append_outcar_footer(recorder: _VaspCompatRecorder) -> None:
    """Append simplified VASP-like timing/memory footer to ``OUTCAR``."""

    elapsed = max(time.perf_counter() - recorder.started_at, 0.0)
    peak_memory_kb = 0.0
    minor_page_faults = 0
    major_page_faults = 0
    voluntary_context_switches = 0
    involuntary_context_switches = 0
    if _root().resource is not None:
        try:
            usage = _root().resource.getrusage(_root().resource.RUSAGE_SELF)
            peak_memory_kb = float(usage.ru_maxrss)
            if sys.platform.startswith("darwin"):
                peak_memory_kb /= 1024.0
            minor_page_faults = int(getattr(usage, "ru_minflt", 0))
            major_page_faults = int(getattr(usage, "ru_majflt", 0))
            voluntary_context_switches = int(getattr(usage, "ru_nvcsw", 0))
            involuntary_context_switches = int(getattr(usage, "ru_nivcsw", 0))
        except Exception:
            peak_memory_kb = 0.0
            minor_page_faults = 0
            major_page_faults = 0
            voluntary_context_switches = 0
            involuntary_context_switches = 0

    with open("OUTCAR", "a", encoding="utf-8") as handle:
        handle.write(" General timing and accounting informations for this job:\n")
        handle.write(" ========================================================\n")
        handle.write(
            f"   Total CPU time used (sec):{elapsed:16.3f}\n"
            f"   User time (sec):{elapsed:25.3f}\n"
            f"   System time (sec):{0.0:23.3f}\n"
            f"   Elapsed time (sec):{elapsed:22.3f}\n"
            f"   Maximum memory used (kb):{peak_memory_kb:15.1f}\n"
            f"   Average memory used (kb):{peak_memory_kb:15.1f}\n"
            f"   Number of ionic steps:{len(recorder.steps):21d}\n\n"
            f"   Minor page faults:{minor_page_faults:25d}\n"
            f"   Major page faults:{major_page_faults:25d}\n"
            f"   Voluntary context switches:{voluntary_context_switches:15d}\n"
            f"   Involuntary context switches:{involuntary_context_switches:13d}\n\n"
        )
