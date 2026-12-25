"""vpmdk: Run machine-learning potentials using VASP style inputs.

The utility consumes VASP-style inputs (POSCAR, INCAR, POTCAR, BCAR) and
executes single-point, relaxation, or molecular dynamics runs with the selected
neural-network potential. Multiple ASE calculators are supported (CHGNet,
M3GNet/MatGL, MACE, Prophet, MatterSim, Matlantis, Eqnorm, MatRIS, AlphaNet, HIENet,
Nequix, SevenNet, FlashTP, EquFlash, UPET, TACE, EquiformerV3) and the expected
VASP outputs such as CONTCAR and OUTCAR-style energy logs are produced.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import math
import os
import re
import shutil
import sys
import time
import urllib.request
from typing import Any, Callable, Dict, Iterable, List

import numpy as np
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp import Incar, Poscar, Potcar

try:
    from chgnet.model import CHGNet as CHGNetModel
    from chgnet.model import CHGNetCalculator
except Exception:
    CHGNetModel = None  # type: ignore
    CHGNetCalculator = None  # type: ignore

LegacyM3GNet = None
LegacyM3GNetPotential = None
MatGLLoadModel = None


def _select_matgl_calculator_class(matgl_ase_module: Any) -> Any:
    """Return the ASE calculator class across MatGL API generations."""

    return getattr(matgl_ase_module, "M3GNetCalculator", None) or getattr(
        matgl_ase_module, "PESCalculator", None
    )


try:
    _matgl_ase = importlib.import_module("matgl.ext.ase")
    M3GNetCalculator = _select_matgl_calculator_class(_matgl_ase)  # type: ignore
    if M3GNetCalculator is None:
        raise ImportError("MatGL ASE calculator class is unavailable")

    try:
        import matgl

        MatGLLoadModel = getattr(matgl, "load_model", None)
    except Exception:
        MatGLLoadModel = None

    _USING_LEGACY_M3GNET = False
except Exception:
    try:
        from m3gnet.models import M3GNet as LegacyM3GNet  # type: ignore
        from m3gnet.models import M3GNetCalculator  # type: ignore
        from m3gnet.models import Potential as LegacyM3GNetPotential  # type: ignore

        _USING_LEGACY_M3GNET = True
    except Exception:
        M3GNetCalculator = None  # type: ignore
        LegacyM3GNet = None  # type: ignore
        LegacyM3GNetPotential = None  # type: ignore
        _USING_LEGACY_M3GNET = False

try:
    from mace.calculators import MACECalculator
except Exception:
    MACECalculator = None  # type: ignore

try:
    from prophet import KairosCalculator as ProphetCalculator
except Exception:
    ProphetCalculator = None  # type: ignore

try:
    from mattersim.forcefield import MatterSimCalculator
except Exception:
    MatterSimCalculator = None  # type: ignore

try:
    from pfp_api_client.pfp.calculators.ase_calculator import (
        ASECalculator as MatlantisASECalculator,
    )
    from pfp_api_client.pfp.estimator import Estimator as MatlantisEstimator
    from pfp_api_client.pfp.estimator import EstimatorCalcMode
except Exception:
    MatlantisEstimator = None  # type: ignore
    MatlantisASECalculator = None  # type: ignore
    EstimatorCalcMode = None  # type: ignore

try:
    from orb_models.forcefield.calculator import ORBCalculator
    from orb_models.forcefield.pretrained import ORB_PRETRAINED_MODELS
except Exception:
    ORBCalculator = None  # type: ignore
    ORB_PRETRAINED_MODELS = None  # type: ignore

try:
    from matris.applications.base import MatRISCalculator
    from matris.model.model import MatRIS as MatRISModel
except Exception:
    MatRISCalculator = None  # type: ignore
    MatRISModel = None  # type: ignore

try:
    from eqnorm.calculator import EqnormCalculator
except Exception:
    EqnormCalculator = None  # type: ignore

try:
    from alphanet.config import All_Config as AlphaNetAllConfig
    from alphanet.infer.calc import AlphaNetCalculator
except Exception:
    AlphaNetCalculator = None  # type: ignore
    AlphaNetAllConfig = None  # type: ignore

try:
    from hienet.hienet_calculator import HIENetCalculator
except Exception:
    HIENetCalculator = None  # type: ignore

try:
    from nequix.calculator import NequixCalculator
except Exception:
    NequixCalculator = None  # type: ignore

try:
    from upet.calculator import UPETCalculator
except Exception:
    UPETCalculator = None  # type: ignore

try:
    from tace.foundations import tace_foundations
except Exception:
    tace_foundations = None  # type: ignore

try:
    from tace.interface.ase import TACEAseCalc
except Exception:
    TACEAseCalc = None  # type: ignore

try:
    from fairchem.core.calculate.ase_calculator import FAIRChemCalculator  # type: ignore
except Exception:
    FAIRChemCalculator = None  # type: ignore

FAIRChemV1Calculator = None  # type: ignore
FAIRChemV1Predictor = None  # type: ignore

try:
    from tensorpotential.calculator.asecalculator import TPCalculator
except Exception:
    TPCalculator = None  # type: ignore

try:
    from tensorpotential.calculator.foundation_models import (
        MODELS_NAME_LIST as GRACE_MODEL_NAMES,
        grace_fm,
    )
except Exception:
    GRACE_MODEL_NAMES: List[str] = []
    grace_fm = None  # type: ignore

try:
    from deepmd.calculator import DP as DeePMDCalculator
except Exception:
    DeePMDCalculator = None  # type: ignore

SevenNetCalculator = None  # type: ignore
_SEVENNET_PACKAGE = None
try:
    from sevenn.calculator import SevenNetCalculator

    _SEVENNET_PACKAGE = "sevenn"
except Exception:
    _sevennet_spec = importlib.util.find_spec("sevennet")
    if _sevennet_spec is not None:
        try:
            from sevennet.ase import SevenNetCalculator

            _SEVENNET_PACKAGE = "sevennet"
        except Exception:
            SevenNetCalculator = None  # type: ignore
            _SEVENNET_PACKAGE = None

from ase import units
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write
from ase.io.lammpsdata import Prism
from ase.io.vasp import write_vasp_xdatcar
try:
    from ase.mep import NEB
except ImportError:
    from ase.neb import NEB  # type: ignore
from ase.optimize import BFGS, FIRE, LBFGS, MDMin

try:
    from ase.constraints import FixAtoms, StrainFilter, UnitCellFilter
except ImportError:
    from ase.constraints import FixAtoms
    from ase.filters import StrainFilter, UnitCellFilter  # type: ignore

try:
    # Exact volume conservation for ISIF=4/5 (deformation gradient exp(traceless));
    # UnitCellFilter's constant_volume is only first-order (~0.1 % drift).
    from ase.filters import FrechetCellFilter
except ImportError:  # pragma: no cover - ASE < 3.23
    FrechetCellFilter = None  # type: ignore

# The minimum-image helper ASE's own NEB uses for its tangent
# (ase.mep.neb.Spring._find_mic), needed so VPMDK's reported NEB tangent
# describes the same band the optimizer relaxed.
try:
    from ase.geometry import find_mic
except ImportError:  # pragma: no cover - very old ASE
    find_mic = None  # type: ignore

# Per-axis selective dynamics: pymatgen reads a POSCAR ``T T F`` row as
# FixCartesian, and ASE's POSCAR writer only understands FixScaled -- both names
# are needed to write the flags back out (see
# _atoms_with_writable_selective_dynamics).
try:
    from ase.constraints import FixCartesian, FixScaled
except ImportError:  # pragma: no cover - very old ASE
    FixCartesian = None  # type: ignore
    FixScaled = None  # type: ignore

from ase.md import velocitydistribution
from ase.md.verlet import VelocityVerlet

try:
    import resource
except Exception:
    resource = None  # type: ignore

try:
    from ase.md.andersen import Andersen
except Exception:
    Andersen = None  # type: ignore

try:
    from ase.md.langevin import Langevin
except Exception:
    Langevin = None  # type: ignore

try:
    from ase.md.bussi import Bussi
except Exception:
    Bussi = None  # type: ignore

try:
    from ase.md.nose_hoover_chain import NoseHooverChainNVT
except Exception:
    NoseHooverChainNVT = None  # type: ignore

_nequip_spec = importlib.util.find_spec("nequip")
_nequip_ase_spec = importlib.util.find_spec("nequip.ase") if _nequip_spec else None
if _nequip_ase_spec is not None:
    from nequip.ase import NequIPCalculator
else:
    NequIPCalculator = None  # type: ignore

try:
    # Kept below the MACE import: mace's own __init__ sets
    # TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD, which older e3nn releases (< 0.5)
    # need to import at all under torch >= 2.6 -- bam_torch imports e3nn.
    from bam_torch.tase.base_calculator import RACECalculator as BAMCalculator
except Exception:
    BAMCalculator = None  # type: ignore

DEFAULT_ORB_MODEL = "orb-v3-conservative-20-omat"
# Pin Matlantis' current stable defaults instead of delegating to ``latest``.
# The explicit values make results reproducible when the service deploys a new
# model and keep server-mode identity reporting aligned with the calculator we
# actually construct.
DEFAULT_MATLANTIS_MODEL_VERSION = "v9.0.0"
DEFAULT_MATLANTIS_CALC_MODE = "R2SCAN"
DEFAULT_MATLANTIS_PRIORITY = 100
DEFAULT_MATLANTIS_MAX_RETRIES = 10
# The classic "M3GNet-MP-2021.2.8-PES" name was removed from current matgl
# (4.x) -- matgl.load_model() raises "Bad ... model name" for it -- so a default
# (no-MODEL) MatGL/M3GNet run could not be built. Use the modern PBE M3GNet PES
# checkpoint, which matgl.get_available_pretrained_models() lists and load_model()
# resolves. Users needing a specific checkpoint still set MODEL explicitly.
DEFAULT_MATGL_MODEL = "M3GNet-PES-MatPES-PBE-2025.2"
DEFAULT_SEVENNET_MODEL = "7net-0"
DEFAULT_EQNORM_MODEL = "eqnorm-mptrj"
DEFAULT_MATRIS_MODEL = "matris_10m_oam"
DEFAULT_ALPHANET_MODEL = "AlphaNet-MATPES-r2scan"
DEFAULT_HIENET_MODEL = "HIENet-0"
DEFAULT_NEQUIX_MODEL = "nequix-mp-1"
DEFAULT_FAIRCHEM_MODEL = "uma-s-1p1"
DEFAULT_FAIRCHEM_TASK = "omat"
DEFAULT_GRACE_MODEL = "GRACE-2L-MP-r6"

_SEVENNET_FILE_TYPES = frozenset({"checkpoint", "torchscript"})
_GRAPH_CONVERTER_ALGORITHMS = frozenset({"fast", "legacy"})
_EQNORM_VARIANT_ALIASES: Dict[str, List[str]] = {
    DEFAULT_EQNORM_MODEL: [DEFAULT_EQNORM_MODEL, "eqnorm", "eqnormmptrj"],
    "eqnorm-omat": ["eqnorm-omat", "eqnormomat", "omat"],
    "eqnorm-max-mptrj": ["eqnorm-max-mptrj", "eqnormmaxmptrj", "max-mptrj", "maxmptrj"],
}
_EQNORM_NAMED_MODELS: Dict[str, Dict[str, Any]] = {
    DEFAULT_EQNORM_MODEL.casefold(): {
        "display_name": DEFAULT_EQNORM_MODEL,
        "aliases": ["eqnorm"],
        "model_name": "eqnorm",
        "model_variant": DEFAULT_EQNORM_MODEL,
        "checkpoint_filename": f"{DEFAULT_EQNORM_MODEL}.pt",
        "checkpoint_url": "https://ndownloader.figshare.com/files/55429685",
        "article_api_url": "https://api.figshare.com/v2/articles/29153315",
    },
}
_MATRIS_NAMED_MODEL_DOWNLOADS: Dict[str, tuple[str, str]] = {
    DEFAULT_MATRIS_MODEL: (
        "MatRIS_10M_OAM.pth.tar",
        "https://api.figshare.com/v2/file/download/59142728",
    ),
    "matris_10m_mp": (
        "MatRIS_10M_MP.pth.tar",
        "https://api.figshare.com/v2/file/download/59143058",
    ),
}
_ALPHANET_NAMED_MODELS: Dict[str, Dict[str, Any]] = {
    DEFAULT_ALPHANET_MODEL.casefold(): {
        "display_name": DEFAULT_ALPHANET_MODEL,
        "aliases": ["matpes"],
        "checkpoint_filename": "r2scan_1021.ckpt",
        "checkpoint_url": (
            "https://raw.githubusercontent.com/zmyybc/AlphaNet/jax_and_zbl/pretrained/"
            "MATPES/r2scan_1021.ckpt"
        ),
        "config_filename": "matpes.json",
        "config_url": (
            "https://raw.githubusercontent.com/zmyybc/AlphaNet/jax_and_zbl/pretrained/"
            "MATPES/matpes.json"
        ),
    },
    "alphanet-aqcat25".casefold(): {
        "display_name": "AlphaNet-AQCAT25",
        "aliases": ["aqcat25"],
        "checkpoint_filename": "aqcat_1021.ckpt",
        "checkpoint_url": (
            "https://raw.githubusercontent.com/zmyybc/AlphaNet/jax_and_zbl/pretrained/"
            "AQCAT25/aqcat_1021.ckpt"
        ),
        "config_filename": "aqcat.json",
        "config_url": (
            "https://raw.githubusercontent.com/zmyybc/AlphaNet/jax_and_zbl/pretrained/"
            "AQCAT25/aqcat.json"
        ),
    },
    "alphanet-mptrj-v1".casefold(): {
        "display_name": "AlphaNet-MPtrj-v1",
        "aliases": ["mptrj", "mptrj-v1"],
        "checkpoint_filename": "alphanet_mptrj_v1.ckpt",
        "checkpoint_url": "https://api.figshare.com/v2/file/download/53851133",
        "config_filename": "mp.json",
        "config_url": (
            "https://raw.githubusercontent.com/zmyybc/AlphaNet/jax_and_zbl/pretrained/"
            "MPtrj/mp.json"
        ),
    },
    "alphanet-oma-v1".casefold(): {
        "display_name": "AlphaNet-oma-v1",
        "aliases": ["oma", "oma-v1"],
        "checkpoint_filename": "alphanet_oma_v1.ckpt",
        "checkpoint_url": "https://api.figshare.com/v2/file/download/53851139",
        "config_filename": "oma.json",
        "config_url": (
            "https://raw.githubusercontent.com/zmyybc/AlphaNet/jax_and_zbl/pretrained/"
            "OMA/oma.json"
        ),
    },
}
_HIENET_NAMED_MODELS: Dict[str, Dict[str, Any]] = {
    DEFAULT_HIENET_MODEL.casefold(): {
        "display_name": DEFAULT_HIENET_MODEL,
        "aliases": ["hienet", "hienet-0", "hienet-v3", "v3"],
        "checkpoint_filename": "HIENet-V3.pth",
        "checkpoint_url": (
            "https://raw.githubusercontent.com/divelab/AIRS/"
            "f7b0bde44400e2be8de0488009ee9f46925d6885/OpenMat/HIENet/checkpoints/HIENet-V3.pth"
        ),
    },
}

_FAIRCHEM_V1_IMPORT_PATHS = (
    "fairchem_core.common.relaxation.ase_utils",
    "ocpmodels.common.relaxation.ase_utils",
    "fairchem.core.common.relaxation.ase_utils",
    "fairchem.common.relaxation.ase_utils",
)
_FAIRCHEM_V1_PREDICTOR_IMPORT_PATHS = (
    "fairchem_core.common.relaxation.predictor",
    "ocpmodels.common.relaxation.predictor",
    "fairchem.core.common.relaxation.predictor",
    "fairchem.common.relaxation.predictor",
)
_FAIRCHEM_V1_PREDICTOR_CLASS_NAMES = (
    "Predictor",
    "OCPredictor",
    "OCPPredictor",
)

from .backend_common import (
    BackendModelPolicy,
    ModelReference,
    ModelReferenceKind,
    _BACKEND_MODEL_POLICIES,
    _CONFIG_PATH_SUFFIXES,
    _MODEL_PATH_SUFFIXES,
    _callable_declares_parameter,
    _has_path_separator_shape,
    _callable_supports_parameter,
    _coerce_bool_tag,
    _coerce_int_tag,
    _download_file_to_path,
    _grace_substitutes_unknown_model,
    _parse_optional_bool_tag,
    _require_loaded_model,
    _resolve_backend_model_reference,
    _resolve_device,
    _resolve_model_reference,
)
from .api import (
    build_calculator,
    get_calculator,
    get_backend_capabilities,
    list_backends,
    md,
    relax,
    single_point,
)
from .backends.alphanet import (
    _alphanet_named_model_cache_paths,
    _build_alphanet_calculator,
    _ensure_alphanet_named_model_files,
    _infer_alphanet_config_path,
    _load_alphanet_config,
    _resolve_alphanet_named_model_spec,
)
from .backends.alignn import _build_alignn_calculator, _get_alignn_calculator_cls
from .backends.mace_soyo import _build_mace_soyo_calculator, _get_mace_soyo_calculator_cls
from .backends.bam import _build_bam_calculator
from .backends import bam_v2 as _bam_v2_backend
from .backends import atomicflow as _atomicflow_backend
from .backends import hyff as _hyff_backend
from .backends import ilmlip as _ilmlip_backend
from .backends import mena as _mena_backend
from .backends import mobius as _mobius_backend
from .backends.chgnet import _build_chgnet_calculator, _load_chgnet_model
from .backends.eqnorm import (
    _build_eqnorm_calculator,
    _ensure_eqnorm_named_model_checkpoint,
    _ensure_eqnorm_torch_safe_globals,
    _match_eqnorm_variant,
    _normalize_eqnorm_key,
    _normalize_eqnorm_variant,
    _resolve_eqnorm_download_url,
    _resolve_eqnorm_named_model_spec,
    _resolve_eqnorm_variant,
)
from .backends.fairchem import (
    _FairChemV1PredictorCalculator,
    _EQUIFORMER_V3_IMPORT_PATHS,
    _as_numpy,
    _build_equiformer_v3_calculator,
    _build_fairchem_calculator,
    _build_fairchem_v1_calculator,
    _build_fairchem_v1_predictor,
    _equiformer_v3_import_candidates,
    _fairchem_model_registered,
    _get_fairchem_v1_calculator_cls,
    _get_fairchem_v1_predictor_cls,
    _import_equiformer_v3_model,
    _is_equiformer_v3_available,
    _normalize_fairchem_prediction,
    _pick_fairchem_prediction_value,
    _run_fairchem_v1_prediction,
)
from .backends.hienet import (
    _build_hienet_calculator,
    _ensure_hienet_named_model_checkpoint,
    _resolve_hienet_named_model_spec,
)
from .backends.m3gnet import (
    _build_m3gnet_calculator,
    _build_mace_calculator,
    _load_matgl_potential,
    _matgl_calculator_requires_potential,
)
from .backends.matris import (
    _build_matris_calculator,
    _ensure_matris_named_model_checkpoint,
    _instantiate_matris_calculator,
    _load_matris_checkpoint_model,
)
from .backends.misc import (
    _GRACE_DEVICE_IGNORED_WARNING,
    _build_deepmd_calculator,
    _build_equflash_calculator,
    _build_grace_calculator,
    _build_matlantis_calculator,
    _build_mattersim_calculator,
    _build_orb_calculator,
    _build_tace_calculator,
    _build_upet_calculator,
    _default_matlantis_calc_mode_for_model,
    _get_equflash_calculator_cls,
    _normalize_upet_neighborlist_device,
    _list_matlantis_calc_modes,
    _resolve_grace_foundation_model,
    _resolve_matlantis_calc_mode,
)
from .backends.nequix import (
    _build_nequix_calculator,
    _list_nequix_named_models,
    _normalize_nequix_backend,
    _resolve_nequix_model_name,
)
from .backends.nequip_family import (
    _build_allegro_calculator,
    _build_nequip_calculator,
    _build_nequip_family_calculator,
    _override_model_graph_converter_algorithm,
    _resolve_graph_converter_algorithm,
)
from .backends.prophet import _build_prophet_calculator
from .backends.sevennet_family import (
    _build_flashtp_calculator,
    _build_sevennet_calculator,
    _build_sevennet_family_calculator,
    _is_sevennet_flash_available,
    _resolve_sevennet_accelerators,
)
from .charge_density import (
    _CHARGE_ENV_BASE_DIR_VAR,
    _CHGCAR_GRID_INCAR_TAGS,
    _SUPPORTED_CHARGE_BACKENDS,
    _charge_density_options_from_bcar,
    _normalize_charge_backend_name,
    charge_density,
    determine_vasp_fft_grid,
    predict_charge_density,
)
from . import compat
from .io.inputs import (
    _apply_vasp_comment_from_structure,
    _apply_initial_magnetization,
    _expand_magmom_to_atoms,
    _flatten,
    _infer_type_map,
    _normalize_vasp_comment,
    _normalize_species_labels,
    _parse_magmom_values,
    _reject_broken_input_link,
    _warn_unknown_bcar_tags,
    _require_regular_input_file,
    _warn_potcar_pomass_ignored,
    _resolve_mlp_tag,
    _validate_finite_geometry,
    parse_key_value_file,
    read_structure,
)
from .io.trajectories import (
    _XDATCAR_STATE,
    _append_variable_cell_configuration,
    _append_xdatcar_configuration,
    _count_symbols_in_order,
    _initialize_xdatcar_state,
    _rewrite_first_xdatcar_frame,
    _write_lammps_trajectory_step,
    _write_xdatcar_step,
)
from .io.vasp_compat import (
    _ACTIVE_PSEUDO_SCF_SETTINGS,
    _ACTIVE_VASP_INPUT_PATHS,
    _NebChainApproximation,
    _NebImageResult,
    _PSEUDO_SCF_INCAR_TAGS,
    _PseudoScfSettings,
    _VaspCompatRecorder,
    _VaspInputPaths,
    _VasprunStep,
    _active_pseudo_scf_settings,
    _active_vasp_input_paths,
    _append_kpoints_xml,
    _append_dynmat_xml,
    _append_oszicar_compat_step,
    _append_outcar_compat_step,
    _append_outcar_footer,
    _append_outcar_metadata_header,
    _append_scstep_xml,
    _require_writable_artifact_path,
    _append_structure_xml,
    _build_atominfo_xml,
    _coerce_neb_reference_positions,
    _estimate_neb_chain_approximation,
    _extract_potcar_titles,
    _format_outcar_ediff,
    _full_to_voigt_stress,
    _initialize_vasp_compat_outputs,
    _matrix_to_nested_list,
    _mass_normalized_hessian,
    _pseudo_scf_settings_from_incar,
    _record_vasp_compat_step,
    _atoms_with_writable_selective_dynamics,
    _resolve_pseudo_scf_settings,
    _safe_get_forces,
    _safe_get_stress_matrix,
    _selected_incar_path,
    _stress_mode_from_isif,
    _voigt_to_full_stress,
    _write_vasp_structure,
    _write_vasprun_xml,
)
from .models import (
    BackendCapabilities,
    BackendConfig,
    BackendSpec,
    CalculationResult,
    ChargeDensityResult,
    MDConfig,
    MDResult,
    RelaxConfig,
    RelaxResult,
    RunContext,
    RunStep,
    SinglePointConfig,
    SinglePointResult,
    coerce_backend_config,
    normalize_thermostat_name,
    run_steps_to_energy_rows,
    thermostat_to_mdalgo,
)
from .observers import (
    CompositeObserver,
    PrintProgressObserver,
    RunObserver,
    VaspCompatObserver,
    coerce_observer,
)
from .runtime.common import (
    _calculator_candidates,
    _extract_numeric_attribute,
    _thermostat_energy_terms,
    _resolve_calculator,
    _working_directory,
)
from .runtime.md import (
    _estimate_tdamp,
    _rescale_velocities,
    _select_md_dynamics,
    _set_nose_hoover_chain_temperature,
    _thermalize_momenta,
    _warn_md_is_fixed_cell,
    run_md,
)
from .runtime.neb import (
    _collect_neb_image_results,
    _construct_ase_neb,
    _discover_neb_image_directories,
    _parse_neb_ichain,
    _parse_neb_spring_constant,
    _parse_vasprun_varray_rows,
    _read_last_vasprun_step,
    _run_ase_neb_relaxation,
    _resolve_neb_image_structure_path,
    _select_neb_optimizer,
    _write_neb_parent_aggregate_outputs,
    run_neb_images,
)
from .runtime.registry import (
    _CALCULATOR_BUILDERS,
    _SIMPLE_CALCULATORS,
    _attach_fallback_calculator,
    _build_calculator_from_tags,
    _build_calculator_from_init_factory,
)
from .runtime.relax import (
    _EnergyConvergenceMonitor,
    _make_relaxation_builder,
    _temporarily_freeze_atoms,
    run_relaxation,
)
from .runtime.single import (
    _finite_difference_force_constants,
    _force_constants_displacement_from_bcar,
    run_force_constants,
    run_single_point,
)
from .settings.incar import (
    KBAR_TO_EV_PER_A3,
    IncarSettings,
    SUPPORTED_INCAR_TAGS,
    SUPPORTED_ISIF_VALUES,
    _get_lammps_trajectory_interval,
    _is_neb_like_incar,
    _is_truthy_flag,
    _load_incar,
    _load_incar_settings,
    _normalize_isif,
    _parse_neb_image_count,
    _parse_optional_float,
    _parse_vtst_ichain,
    _reject_unsupported_vtst_modes,
    _should_write_chgcar,
    _should_write_energy_csv,
    _should_write_lammps_trajectory,
    _should_write_oszicar_pseudo_scf,
    _should_write_pseudo_scf,
    _warn_for_unsupported_incar_tags,
)
from .cli import (
    UnsupportedInputError,
    WorkdirInputError,
    _build_workdir_calculator,
    _check_backend_output_capabilities,
    _check_backend_species_coverage,
    _check_model_declared_species_coverage,
    _print_unused_input_notices,
    main,
    run_workdir,
)
from .server import (
    BACKEND_CONFIGURATION_TAGS,
    PROTOCOL_VERSION,
    BackendConfigurationMismatch,
    ServerAlreadyRunning,
    VPMDKServer,
    backend_identity,
    default_socket_path,
    resolve_socket_path,
    validate_request_backend,
)
from .client import (
    ClientTimeoutError,
    ProtocolError,
    RemoteBackendMismatch,
    RemoteCalculationError,
    RemoteInputError,
    ServerConnectionError,
    VPMDKClient,
    VPMDKClientError,
)

_build_atomicflow_calculator = _atomicflow_backend._build_atomicflow_calculator
_get_atomicflow_calculator_cls = _atomicflow_backend._get_atomicflow_calculator_cls
_build_bam_v2_calculator = _bam_v2_backend._build_bam_v2_calculator
_get_bam_v2_calculator_cls = _bam_v2_backend._get_bam_v2_calculator_cls
_build_hyff_calculator = _hyff_backend._build_hyff_calculator
_get_hyff_calculator_cls = _hyff_backend._get_hyff_calculator_cls
_build_ilmlip_calculator = _ilmlip_backend._build_ilmlip_calculator
_get_ilmlip_calculator_loader = _ilmlip_backend._get_ilmlip_calculator_loader
_build_mena_calculator = _mena_backend._build_mena_calculator
_get_mena_calculator_cls = _mena_backend._get_mena_calculator_cls
_build_mobius_calculator = _mobius_backend._build_mobius_calculator
_get_mobius_calculator_builder = _mobius_backend._get_mobius_calculator_builder


def _format_energy_value(value: float) -> str:
    """Return energy in VASP-like ``E`` notation with mantissa < 1."""

    if value == 0:
        return "+.00000000E+00"

    if not math.isfinite(value):
        # f"{nan:.8e}" is 'nan' and f"{inf:.8e}" is 'inf', so the mantissa/exponent
        # split below raised "not enough values to unpack (expected 2, got 1)" --
        # an error that names neither the energy nor the divergence that produced it,
        # from a formatter the caller never suspects. Fail with what actually
        # happened instead. Deliberately still an exception rather than a 'NaN'
        # token: emitting one would let a diverged run finish with exit 0 and a
        # plausible-looking OSZICAR, which is the silent-success class this project
        # has repeatedly had to remove.
        raise ValueError(
            f"The calculation diverged: energy is {value}, which cannot be reported "
            "in VASP's OSZICAR/stdout format."
        )

    mantissa_str, exponent_str = f"{value:.8e}".split("e")
    mantissa = float(mantissa_str) / 10.0
    exponent = int(exponent_str) + 1
    formatted = f"{mantissa:+.8f}".replace("+0.", "+.").replace("-0.", "-.")
    return f"{formatted}E{exponent:+03d}"


def _format_oszicar_energy(value: float) -> str:
    """Return right-aligned OSZICAR energy token."""

    return f"{_format_energy_value(value):>15s}"


def _format_oszicar_residual(value: float) -> str:
    """Return VASP-like residual notation used in electronic step lines."""

    return f"{value:+.3E}".replace("+0.", "+.").replace("-0.", "-.")
