"""BAM-V2 PyTorch calculator adapter."""

from __future__ import annotations

import sys
from typing import Any, Mapping

from ..backend_common import _declare_species, _import_optional_calculator


DEFAULT_BAM_V2_EDGE_CHUNK = 0


def _get_bam_v2_calculator_cls() -> Any:
    return _import_optional_calculator("BAM_V2", "race_v2_torch.calculator", "RACEv2Calculator", "bam-v2")


def _build_bam_v2_calculator(tags: Mapping[str, str]) -> Any:
    root = sys.modules["vpmdk_core"]
    model = root._resolve_backend_model_reference("BAM_V2", tags.get("MODEL"))
    value = tags.get("BAM_V2_EDGE_CHUNK")
    edge_chunk = root._coerce_int_tag(value, "BAM_V2_EDGE_CHUNK") if value else DEFAULT_BAM_V2_EDGE_CHUNK
    if edge_chunk < 0:
        raise ValueError("BAM_V2_EDGE_CHUNK must be nonnegative.")
    build = root._get_bam_v2_calculator_cls()
    calculator = build(model.value, device=root._resolve_device(tags.get("DEVICE") or None), edge_chunk=edge_chunk)
    _declare_species(calculator, lambda: calculator.model.atomic_numbers)
    return calculator
