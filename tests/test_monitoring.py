"""Check PSI boundaries using small datasets that are safe for CI."""

import pandas as pd
import pytest

from warehouse_mlops.monitoring import population_stability_index


def test_psi_counts_values_outside_reference_range():
    reference = pd.Series(range(10))
    assert population_stability_index(reference, reference, bins=10) == pytest.approx(0.0)
    shifted = pd.Series(range(10, 20))
    assert population_stability_index(reference, shifted, bins=10) > 0


def test_psi_handles_tied_quantiles_and_missing_values():
    reference = pd.Series([4, 4, 4, None])
    assert population_stability_index(reference, pd.Series([4, 4]), bins=10) == pytest.approx(0.0)
    assert population_stability_index(reference, pd.Series([5, 5]), bins=10) > 0


def test_psi_detects_shift_when_deciles_tie_at_the_minimum():
    reference = pd.Series([0] * 19 + [1])
    later = pd.Series([0] + [1] * 19)
    assert population_stability_index(reference, later, bins=10) > 0
