from pathlib import Path

import pytest

from tests.integration._force_field_checks import check_single_point_outputs


@pytest.mark.integration
def test_hyff_single_point_outputs(tmp_path: Path) -> None:
    check_single_point_outputs("HYFF", "hyff.calculator", tmp_path)
