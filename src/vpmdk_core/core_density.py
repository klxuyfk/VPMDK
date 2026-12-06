"""Read PAW frozen cores and superpose them on a periodic CHGCAR grid."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, prod
from pathlib import Path
import re
from typing import Iterator, Sequence

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers

from .io.inputs import (
    _cleaned_poscar_lines,
    _normalize_species_labels,
    _paw_label_element,
    _poscar_declares_trailing_species,
    _reject_absurd_poscar_ion_counts,
    _require_regular_input_file,
    _scan_poscar_species_counts,
)


_FROZEN_CORE_TILE_EDGE = 256
_FROZEN_CORE_DENSITY_CUTOFF = 1e-10  # electrons/Å³
_MAX_FROZEN_CORE_SAMPLES = 10_000_000_000
_MAX_FROZEN_CORE_TILES = 1_000_000
# Leave room for the exclusive arange endpoint and exactly representable indices.
_FROZEN_CORE_INDEX_LIMIT = min(2**53, np.iinfo(np.intp).max - 1)


@dataclass(frozen=True)
class FrozenCore:
    label: str
    radii: np.ndarray
    density: np.ndarray
    paw_hash: str | None = None

    @property
    def element(self) -> str:
        return _paw_label_element(self.label)


def _read_radial_block(lines: list[str], name: str, count: int) -> np.ndarray:
    start = lines.index(name) + 1
    values: list[float] = []
    for line in lines[start:]:
        values.extend(
            float(token.replace("D", "E").replace("d", "e")) for token in line.split()
        )
        if len(values) >= count:
            break
    if len(values) != count:
        raise ValueError(f"expected {count} values in {name}, found {len(values)}")
    result = np.asarray(values)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"non-finite data in {name}")
    return result


def _read_potcar_cores(path: str) -> list[FrozenCore]:
    _require_regular_input_file(path, "POTCAR")
    text = Path(path).read_text(encoding="utf-8", errors="surrogateescape")
    *blocks, trailing = re.split(
        r"^[ \t]*End of Dataset[ \t]*$", text, flags=re.MULTILINE
    )
    if not blocks or trailing.strip():
        raise ValueError("POTCAR must contain complete PAW datasets ending in 'End of Dataset'.")

    cores = []
    for number, block in enumerate(blocks, start=1):
        lines = [line.strip() for line in block.splitlines()]
        try:
            title = next(line for line in lines if re.match(r"^TITEL\s*=", line))
            start = next(
                index for index, line in enumerate(lines) if line.startswith("PAW radial sets")
            )
            label = title.split("=", 1)[1].split()[1]
            element = _paw_label_element(label)
            if element not in atomic_numbers or element == "X":
                raise ValueError(f"unrecognized element {element!r}")
            paw_hash = next(
                (match[1].lower() for line in lines[:start]
                 if (match := re.match(r"^SHA256\s*=\s*([0-9a-fA-F]{64})(?:\s|$)", line))),
                None,
            )
            count = int(lines[start + 1].split()[0])
            if count < 2:
                raise ValueError("the radial grid must have at least two points")
            radii = _read_radial_block(lines[start:], "grid", count)
            weighted = _read_radial_block(lines[start:], "core charge-density", count)
            if radii[0] < 0 or np.any(np.diff(radii) <= 0):
                raise ValueError("the radial grid must be nonnegative and strictly increasing")
            # POTCAR tabulates r² rho_00. The spherical harmonic Y_00 is 1/sqrt(4π).
            positive = radii > 0
            radii = radii[positive]
            density = weighted[positive] / (np.sqrt(4.0 * np.pi) * radii**2)
            if not np.all(np.isfinite(density)):
                raise ValueError("invalid frozen-core density")
        except StopIteration as exc:
            raise ValueError(
                f"POTCAR dataset {number} is not a PAW dataset (missing TITEL or PAW radial sets)."
            ) from exc
        except (IndexError, ValueError) as exc:
            raise ValueError(f"Invalid frozen-core data in POTCAR dataset {number}: {exc}") from exc
        # Keep one sample beyond the last significant point for interpolation.
        significant = np.flatnonzero(np.abs(density) > _FROZEN_CORE_DENSITY_CUTOFF)
        end = int(significant[-1]) + 2 if significant.size else 0
        cores.append(FrozenCore(label, radii[:end].copy(), density[:end].copy(), paw_hash))
    return cores


def read_workdir_frozen_cores(potcar_path: str, poscar_path: str) -> tuple[FrozenCore, ...]:
    """Assign POTCAR datasets to ions before POSCAR/POTCAR reconciliation."""

    try:
        cores = _read_potcar_cores(potcar_path)
    except FileNotFoundError as exc:
        raise FileNotFoundError("WRITE_AECCAR0 requires a POTCAR in the calculation directory.") from exc
    _require_regular_input_file(poscar_path, "POSCAR")
    _reject_absurd_poscar_ion_counts(poscar_path)
    text = Path(poscar_path).read_text(encoding="utf-8", errors="surrogateescape")
    lines = _cleaned_poscar_lines(text)
    labels_with_hashes, count_tokens, mode_index = _scan_poscar_species_counts(lines)
    counts = list(map(int, count_tokens))
    if len(cores) != len(counts) or any(count < 0 for count in counts):
        raise ValueError("POTCAR must have one PAW dataset per POSCAR ion group.")

    elements = [core.element for core in cores]
    label_parts = [token.partition("/") for token in labels_with_hashes]
    labels = [label for label, _, _ in label_parts]
    if labels and (
        _normalize_species_labels(labels) != elements
        or any(label not in (core.element, core.label) for label, core in zip(labels, cores))
    ):
        raise ValueError(
            f"POTCAR element order or PAW labels {[core.label for core in cores]} "
            f"do not match POSCAR {labels}."
        )
    for group, ((label, _, hash_prefix), core) in enumerate(zip(label_parts, cores), start=1):
        if hash_prefix and core.paw_hash and not core.paw_hash.startswith(hash_prefix.lower()):
            raise ValueError(f"POTCAR PAW hash does not match POSCAR for ion group {group} ({label}).")
    site_cores = tuple(core for core, count in zip(cores, counts) for _ in range(count))
    if not labels and _poscar_declares_trailing_species(poscar_path):
        selective = lines[mode_index][:1].lower() == "s"
        first_site = mode_index + (2 if selective else 1)
        symbol_index = 6 if selective else 3
        site_labels = [
            line.split()[symbol_index] for line in lines[first_site:first_site + len(site_cores)]
        ]
        if site_labels != [core.element for core in site_cores]:
            raise ValueError("POTCAR element order does not match the POSCAR coordinate labels.")
    return site_cores


def _check_frozen_core_work(
    core: FrozenCore, widths: tuple[int, ...], work: tuple[int, int],
) -> tuple[int, int]:
    total_samples, total_tiles = work
    total_samples += prod(widths)
    # A narrow search can still spend too long in the Python tile loops.
    total_tiles += widths[0] * prod((width - 1) // _FROZEN_CORE_TILE_EDGE + 1 for width in widths[1:])
    if total_samples > _MAX_FROZEN_CORE_SAMPLES or total_tiles > _MAX_FROZEN_CORE_TILES:
        raise ValueError(
            f"POTCAR frozen cores exceed the AECCAR0 sampling work limit at {core.label} "
            f"({total_samples:,} samples across the per-atom search boxes, {total_tiles:,} tiles). "
            "Work depends on the FFT grid resolution and the extent of each POTCAR's frozen core. "
            "Use a coarser FFT grid or a smaller system."
        )
    return total_samples, total_tiles


def validate_fixed_cell_frozen_core_grid(
    atoms: Atoms, grid_shape: tuple[int, int, int], site_cores: Sequence[FrozenCore],
) -> None:
    """Reject a grid whose minimum work already exceeds the limits at any position."""

    shape = np.asarray(grid_shape)
    reciprocal_lengths = np.hypot.reduce(np.linalg.inv(atoms.cell), axis=0)
    work = (0, 0)
    for core in site_cores:
        if not np.any(core.density):
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            extent = (core.radii[-1] * reciprocal_lengths) * shape
        if not np.all(extent < _FROZEN_CORE_INDEX_LIMIT):
            raise ValueError(f"POTCAR frozen core {core.label} has out-of-range FFT grid bounds.")
        # An interval of length L needs at least ceil(L) + 1 grid points under
        # floor/ceil rounding. Allow for roundoff in the translated endpoints.
        span = np.maximum(0.0, 2.0 * extent - 8 * np.spacing(extent + shape))
        widths = tuple(ceil(length) + 1 for length in span)
        work = _check_frozen_core_work(core, widths, work)


def validate_frozen_core_geometry(atoms: Atoms) -> None:
    """Reject non-finite structures before determining the grid or sampling bounds."""

    if not (np.isfinite(atoms.positions).all() and np.isfinite(atoms.cell).all()):
        raise ValueError(
            "Cannot sample frozen-core density: the structure has non-finite positions or lattice values."
        )


def _frozen_core_grid_bounds(
    atoms: Atoms, grid_shape: tuple[int, int, int], site_cores: Sequence[FrozenCore],
) -> Iterator[tuple[np.ndarray, FrozenCore, tuple[int, ...], tuple[int, ...]]]:
    """Check the periodic search bounds and count samples and tile iterations."""

    validate_frozen_core_geometry(atoms)
    shape = np.asarray(grid_shape)
    centers = atoms.get_scaled_positions(wrap=False) % 1.0
    reciprocal_lengths = np.hypot.reduce(np.linalg.inv(atoms.cell), axis=0)
    work = (0, 0)
    for center, core in zip(centers, site_cores, strict=True):
        if not np.any(core.density):
            continue
        # Bound the support in each fractional direction, then test actual
        # Cartesian distances. Modulo folds the unwrapped grid into the cell
        # without losing images whose supports overlap or cross oblique faces.
        with np.errstate(over="ignore", invalid="ignore"):
            extent = core.radii[-1] * reciprocal_lengths
            lower = (center - extent) * shape
            upper = (center + extent) * shape
        if not (np.all(lower > -_FROZEN_CORE_INDEX_LIMIT) and np.all(upper < _FROZEN_CORE_INDEX_LIMIT)):
            raise ValueError(f"POTCAR frozen core {core.label} has out-of-range FFT grid bounds.")

        start = tuple(map(floor, lower))
        stop = tuple(map(ceil, upper))
        widths = tuple(hi - lo + 1 for lo, hi in zip(start, stop))
        work = _check_frozen_core_work(core, widths, work)
        yield center, core, start, stop


def validate_frozen_core_grid(
    atoms: Atoms, grid_shape: tuple[int, int, int], site_cores: Sequence[FrozenCore],
) -> None:
    """Check frozen-core work limits without allocating the FFT grid."""

    for _ in _frozen_core_grid_bounds(atoms, grid_shape, site_cores):
        pass


def frozen_core_density(
    atoms: Atoms, grid_shape: tuple[int, int, int], site_cores: Sequence[FrozenCore]
) -> np.ndarray:
    """Sample the frozen cores in electrons/Å³, including every periodic image."""

    cell = np.asarray(atoms.cell)
    nx, ny, nz = grid_shape
    bounds = list(_frozen_core_grid_bounds(atoms, grid_shape, site_cores))
    density = np.zeros(grid_shape)
    for center, core, start, stop in bounds:
        # Both transverse axes can include many periodic images. Tile both so
        # the working arrays stay bounded even on a fine or highly skewed grid.
        for y_start in range(start[1], stop[1] + 1, _FROZEN_CORE_TILE_EDGE):
            y = np.arange(y_start, min(y_start + _FROZEN_CORE_TILE_EDGE, stop[1] + 1))
            y_offsets = (y / ny - center[1])[:, None, None] * cell[1]
            for z_start in range(start[2], stop[2] + 1, _FROZEN_CORE_TILE_EDGE):
                z = np.arange(z_start, min(z_start + _FROZEN_CORE_TILE_EDGE, stop[2] + 1))
                transverse = y_offsets + (z / nz - center[2])[None, :, None] * cell[2]
                yz = (y[:, None] % ny, z[None, :] % nz)
                for ix in range(start[0], stop[0] + 1):
                    offsets = transverse + (ix / nx - center[0]) * cell[0]
                    distances = np.linalg.norm(offsets, axis=2)
                    sampled = np.interp(distances, core.radii, core.density, right=0.0)
                    np.add.at(density[ix % nx], yz, sampled)
    return density
