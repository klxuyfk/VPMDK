from pathlib import Path

import pytest

from tests.integration._force_field_checks import check_single_point_outputs


@pytest.mark.integration
def test_bam_v2_single_point_outputs(tmp_path: Path) -> None:
    check_single_point_outputs("BAM_V2", "race_v2_torch.calculator", tmp_path)
