from pathlib import Path

import pytest

from tests.integration._force_field_checks import check_single_point_outputs


@pytest.mark.integration
def test_mobius_single_point_outputs(tmp_path: Path) -> None:
    check_single_point_outputs("MOBIUS", "rune.mobius.plugin", tmp_path)
