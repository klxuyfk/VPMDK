from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from vpmdk_core import core_density
from vpmdk_core.core_density import FrozenCore, frozen_core_density, read_workdir_frozen_cores


@pytest.mark.parametrize("header", ["PAW radial sets\n", "TITEL = H_AE\n"])
def test_potcar_reports_missing_paw_dataset_markers(tmp_path: Path, header: str):
    potcar = tmp_path / "POTCAR"
    potcar.write_text(header + "End of Dataset\n")
    with pytest.raises(ValueError, match="POTCAR dataset 1 is not a PAW dataset"):
        read_workdir_frozen_cores(str(potcar), str(tmp_path / "POSCAR"))


def test_potcar_tail_trimming_preserves_charge_and_bounds(tmp_path: Path, monkeypatch):
    poscar = tmp_path / "POSCAR"
    poscar.write_text("Si\n1\n4 0 0\n0 4 0\n0 0 4\nSi\n1\nDirect\n.99 .5 .5\n")
    potcar = tmp_path / "POTCAR"
    atoms = Atoms("Si", scaled_positions=[[0.99, 0.5, 0.5]], cell=[4, 4, 4], pbc=True)
    electrons = 10
    alpha = 20
    shape = (80, 80, 80)
    work_estimates = []
    check_work = core_density._check_frozen_core_work

    def record_work(core, widths, work):
        result = check_work(core, widths, work)
        work_estimates.append(result)
        return result

    monkeypatch.setattr(core_density, "_check_frozen_core_work", record_work)
    for outer_radius in (5, 20):
        radii = np.arange(1, outer_radius * 100 + 1) / 100
        density = electrons * (alpha / np.pi)**1.5 * np.exp(-alpha * radii**2)
        weighted = density * np.sqrt(4 * np.pi) * radii**2
        potcar.write_text(
            f"TITEL = PAW_PBE Si\nPAW radial sets\n{len(radii)}\ngrid\n"
            + " ".join(map(str, radii)) + "\ncore charge-density\n"
            + " ".join(map(str, weighted)) + "\nEnd of Dataset\n"
        )
        cores = read_workdir_frozen_cores(str(potcar), str(poscar))
        (core,) = cores
        last_significant = np.flatnonzero(density > core_density._FROZEN_CORE_DENSITY_CUTOFF)[-1]
        assert core.radii[-1] == radii[last_significant + 1]

        core_density.validate_fixed_cell_frozen_core_grid(atoms, shape, cores)
        sampled = frozen_core_density(atoms, shape, cores)
        assert sampled.mean() * atoms.get_volume() == pytest.approx(electrons, rel=1e-3)

    # Both the fixed-cell lower bound and the exact sampling estimate are unchanged.
    assert work_estimates[:2] == work_estimates[2:]


def test_frozen_core_grid_preserves_integrated_charge():
    cutoff = 1.0
    radii = np.linspace(0, cutoff, 101)
    core = FrozenCore("Si", radii, 1.0 - (radii / cutoff)**2)
    atoms = Atoms("Si", scaled_positions=[[0.99, 0.5, 0.5]], cell=[4, 4, 4], pbc=True)
    density = frozen_core_density(atoms, (80, 80, 80), [core])
    expected = 8 * np.pi * cutoff**3 / 15
    assert density.mean() * atoms.get_volume() == pytest.approx(expected, rel=1e-3)


def test_frozen_core_grid_sums_overlapping_images_in_a_skew_cell():
    cell = [[2, 0, 0], [1.8, 0.6, 0], [0, 0, 5]]
    center = np.array([0.49, 0.49, 0])
    atoms = Atoms("Si", scaled_positions=[center], cell=cell, pbc=True)
    core = FrozenCore("Si", np.array([0.1, 0.4, 0.8]), np.ones(3))
    density = frozen_core_density(atoms, (1, 1, 1), [core])
    # Both fractional displacements to (1,0,0) and (0,1,0) are inside
    # the radial cutoff. Component-wise wrapping misses both images.
    assert density.item() == pytest.approx(2.0)


def test_frozen_core_uses_bounded_tiles_and_matches_periodic_reference(monkeypatch):
    cell = np.array([[1.2, 0, 0], [0.55, 0.8, 0], [0.15, 0.2, 0.9]])
    center = np.array([0.47, 0.9, 0.14])
    shape = (3, 5, 6)
    atoms = Atoms("Si", scaled_positions=[center], cell=cell, pbc=True)
    core = FrozenCore("Si", np.array([0.05, 0.51, 1.03]), np.array([1.2, 0.4, 0.0]))
    points = np.indices(shape).transpose(1, 2, 3, 0) / shape
    expected = np.zeros(shape)
    for shift in np.ndindex(7, 7, 7):
        distances = np.linalg.norm((points - center + np.array(shift) - 3) @ cell, axis=-1)
        expected += np.interp(distances, core.radii, core.density, right=0.0)

    interpolate = np.interp
    tiles = []

    def check_tile(values, *args, **kwargs):
        tiles.append(values.shape)
        assert values.shape[0] <= 2 and values.shape[1] <= 2
        return interpolate(values, *args, **kwargs)

    monkeypatch.setattr(core_density, "_FROZEN_CORE_TILE_EDGE", 2)
    monkeypatch.setattr(core_density.np, "interp", check_tile)
    assert frozen_core_density(atoms, shape, [core]) == pytest.approx(expected, abs=1e-12)
    assert tiles.count((2, 2)) > shape[0]


@pytest.mark.parametrize(("radius", "diagnostic"), [
    (1e5, "exceed the.*work limit"),
    (1e20, "out-of-range FFT grid bounds"),
])
def test_frozen_core_rejects_excessive_periodic_bounds_before_sampling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, radius: float, diagnostic: str,
):
    poscar = tmp_path / "POSCAR"
    poscar.write_text("Si\n1\n4 0 0\n0 4 0\n0 0 4\nSi\n1\nDirect\n0 0 0\n")
    potcar = tmp_path / "POTCAR"
    potcar.write_text(
        f"TITEL = PAW_PBE Si\nPAW radial sets\n2\ngrid\n.1 {radius}\n"
        "core charge-density\n.01 0\nEnd of Dataset\n"
    )
    cores = read_workdir_frozen_cores(str(potcar), str(poscar))
    atoms = Atoms("Si", positions=[[0, 0, 0]], cell=[4, 4, 4], pbc=True)

    def unexpected_sampling(*args, **kwargs):
        pytest.fail("invalid frozen core reached the sampling loops")

    monkeypatch.setattr(core_density.np, "arange", unexpected_sampling)
    with pytest.raises(ValueError, match=diagnostic):
        frozen_core_density(atoms, (2, 2, 2), cores)


@pytest.mark.parametrize("limit", ["_MAX_FROZEN_CORE_SAMPLES", "_MAX_FROZEN_CORE_TILES"])
def test_frozen_core_checks_total_work_for_all_sites_before_sampling(monkeypatch, limit):
    atoms = Atoms("Si2", positions=[[0, 0, 0], [2, 2, 2]], cell=[4, 4, 4], pbc=True)
    core = FrozenCore("Si", np.array([0.1, 0.3]), np.ones(2))
    # Each site bounds 3³ points and uses three tiles, one per x index.
    monkeypatch.setattr(core_density, limit, 30 if limit.endswith("SAMPLES") else 4)

    def unexpected_sampling(*args, **kwargs):
        pytest.fail("sampling started before checking the combined work")

    monkeypatch.setattr(core_density.np, "arange", unexpected_sampling)
    with pytest.raises(ValueError, match="exceed the.*work limit"):
        frozen_core_density(atoms, (2, 2, 2), [core, core])


def test_frozen_core_sampling_limit_counts_all_search_box_samples():
    core = FrozenCore("Si", np.array([0.1, 0.3]), np.ones(2))
    work = core_density._check_frozen_core_work(core, (1000, 10000, 1000), (0, 0))
    assert work[0] == 10_000_000_000
    with pytest.raises(ValueError, match="10,000,000,001 samples across the per-atom search boxes"):
        core_density._check_frozen_core_work(core, (1, 1, 1), work)


def test_potcar_core_order_is_checked_before_parsing_the_structure(tmp_path: Path):
    poscar = tmp_path / "POSCAR"
    poscar.write_text("AlP\n1\n4 0 0\n0 4 0\n0 0 4\nAl P\n1 1\nDirect\n0 0 0\n.5 .5 .5\n")
    potcar = tmp_path / "POTCAR"
    block = (
        "TITEL = PAW_PBE {}\nPAW radial sets\n3\ngrid\n.1 .4 .8\n"
        "core charge-density\n.01 .16 0\nEnd of Dataset\n"
    )
    potcar.write_text(block.format("P") + block.format("Al"))
    with pytest.raises(ValueError, match="POTCAR element order.*do not match POSCAR"):
        read_workdir_frozen_cores(str(potcar), str(poscar))

    potcar.write_text(block.format("Al_pv") + block.format("P"))
    cores = read_workdir_frozen_cores(str(potcar), str(poscar))
    assert [core.element for core in cores] == ["Al", "P"]
    assert cores[0].density[:2] == pytest.approx(np.full(2, 1.0 / np.sqrt(4 * np.pi)))

    poscar.write_text(poscar.read_text().replace("Al P\n", "Al_sv P\n"))
    with pytest.raises(ValueError, match="PAW labels.*do not match POSCAR"):
        read_workdir_frozen_cores(str(potcar), str(poscar))


@pytest.mark.parametrize("label", ["H.5", "H1.25"])
def test_fractional_hydrogen_potcar_keeps_its_paw_label(tmp_path: Path, label: str):
    poscar = tmp_path / "POSCAR"
    structure = "Hydrogen\n1\n4 0 0\n0 4 0\n0 0 4\n{}\n1\nDirect\n0 0 0\n"
    potcar = tmp_path / "POTCAR"
    potcar.write_text(
        f"TITEL = PAW_PBE {label}\nPAW radial sets\n3\ngrid\n.1 .4 .8\n"
        "core charge-density\n0 0 0\nEnd of Dataset\n"
    )
    for species in ("H", label):
        poscar.write_text(structure.format(species))
        core, = read_workdir_frozen_cores(str(potcar), str(poscar))
        assert core.element == "H"
        assert core.label == label

    poscar.write_text(structure.format("H.75"))
    with pytest.raises(ValueError, match="PAW labels.*do not match POSCAR"):
        read_workdir_frozen_cores(str(potcar), str(poscar))


@pytest.mark.parametrize("potcar_has_hash", [False, True])
def test_vasp6_poscar_paw_hash_prefix_is_checked_when_available(tmp_path: Path, potcar_has_hash: bool):
    poscar = tmp_path / "POSCAR"
    structure = "Si\n1\n4 0 0\n0 4 0\n0 0 4\nSi/{prefix}\n1\nDirect\n0 0 0\n"
    poscar.write_text(structure.format(prefix="ABCDef"))
    potcar = tmp_path / "POTCAR"
    sha256 = "abcdef" + "0123456789" * 5 + "01234567"
    hash_header = f"SHA256 = {sha256} Si/POTCAR\n" if potcar_has_hash else ""
    potcar.write_text(
        "TITEL = PAW_PBE Si\n" + hash_header
        + "PAW radial sets\n3\ngrid\n.1 .4 .8\ncore charge-density\n.01 .16 0\nEnd of Dataset\n"
    )
    cores = read_workdir_frozen_cores(str(potcar), str(poscar))
    assert [core.element for core in cores] == ["Si"]

    poscar.write_text(structure.format(prefix="abcdea"))
    if potcar_has_hash:
        with pytest.raises(ValueError, match=r"POTCAR PAW hash.*group 1 \(Si\)"):
            read_workdir_frozen_cores(str(potcar), str(poscar))
    else:
        assert len(read_workdir_frozen_cores(str(potcar), str(poscar))) == 1
