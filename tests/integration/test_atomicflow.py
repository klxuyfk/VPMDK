from pathlib import Path

import pytest

from tests.integration._force_field_checks import check_single_point_outputs


@pytest.mark.integration
def test_atomicflow_single_point(tmp_path: Path) -> None:
    check_single_point_outputs("ATOMICFLOW", "prophet_flow.calculator", tmp_path)
