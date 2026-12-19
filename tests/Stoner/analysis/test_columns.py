#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test fitting mixin classes. Much of the code is also tested by the doc/samples scripts - so this is just
filling in some gaps.

Created on Sat Aug 24 22:56:59 2019

@author: phygbu
"""
import numpy as np
import pytest

from Stoner import Data

x = np.linspace(1, 10, 10)
y = 2 * x - 3
dy = np.abs(y / 100)
z = x + 4
dz = np.abs(z / 100)
selfd_master = Data(np.column_stack((x, y, dy, z, dz)), column_headers=["Tine", "Signal 1", "d1", "Signal 2", "d2"])


def test_add():
    selfd = selfd_master.clone
    selfd.add(1, 3, header="Add")
    assert np.all(selfd // "Add" == (selfd // "Signal 1" + selfd // "Signal 2")), "Failed to add column correctly"
    selfd.add((1, 2), (3, 4), header="Add", index="Add", replace=True)
    d_man = np.sqrt((selfd // "d1") ** 2 + (selfd // "d2") ** 2)
    assert np.allclose(selfd // -1, d_man), "Failed to calculate error in add"
    selfd.add(1, 3.0, index="Add", replace=True)
    assert np.all(selfd // 5 == selfd // 1 + 3), "Failed to add with a constant"
    selfd.add(1, np.ones(10), index=5, replace=True)
    assert np.all(selfd // 5 == selfd // 1 + 1), "Failed to add with a array"


def test_subtract():
    selfd = selfd_master.clone
    selfd.subtract(1, 3, header="Subtract")
    assert np.all(selfd // "Subtract" == (selfd // "Signal 1" - selfd // "Signal 2")), "Failed to add column correctly"
    selfd.subtract((1, 2), (3, 4), header="Subtract", index="Subtract", replace=True)
    d_man = np.sqrt((selfd // "d1") ** 2 + (selfd // "d2") ** 2)
    assert np.allclose(selfd // -1, d_man), "Failed to calculate error in add"
    selfd.subtract(1, 3.0, index="Subtract", replace=True)
    assert np.all(selfd // 5 == selfd // 1 - 3), "Failed to subtract with a constant"
    selfd.subtract(1, np.ones(10), index=5, replace=True)
    assert np.all(selfd // 5 == selfd // 1 - 1), "Failed to subtract with a array"


def test_multiply():
    selfd = selfd_master.clone
    selfd.multiply(1, 3, header="Multiply")
    assert np.all(
        (selfd // "Multiply") == ((selfd // "Signal 1") * (selfd // "Signal 2"))
    ), "Failed to add column correctly"
    selfd.multiply((1, 2), (3, 4), header="Multiply", index="Multiply", replace=True)
    d_man = np.sqrt(2) * 0.01 * np.abs(selfd // -2)
    assert np.allclose(selfd // -1, d_man), "Failed to calculate error in add"
    selfd.multiply(1, 3.0, index="Multiply", replace=True)
    assert np.all(selfd // 5 == (selfd // 1) * 3), "Failed to multiply with a constant"
    selfd.multiply(1, 2 * np.ones(10), index=5, replace=True)
    assert np.all(selfd // 5 == (selfd // 1) * 2), "Failed to multiply with a array"


def test_divide():
    selfd = selfd_master.clone
    selfd.divide(1, 3, header="Divide")
    assert np.all(
        (selfd // "Divide") == ((selfd // "Signal 1") / (selfd // "Signal 2"))
    ), "Failed to add column correctly"
    selfd.divide((1, 2), (3, 4), header="Divide", index="Divide", replace=True)
    d_man = np.sqrt(2) * 0.01 * np.abs(selfd // -2)
    assert np.allclose(selfd // -1, d_man), "Failed to calculate error in diffsum"
    selfd.divide(1, 3.0, index="Divide", replace=True)
    assert np.all(selfd // 5 == (selfd // 1) / 3), "Failed to add with a constant"
    selfd.divide(1, 2 * np.ones(10), index=5, replace=True)
    assert np.all(selfd // 5 == (selfd // 1) / 2), "Failed to add with a array"


def test_diffsum():
    selfd = selfd_master.clone
    selfd.diffsum(1, 3, header="Diffsum")
    a = selfd // 1
    b = selfd // 3
    man = (a - b) / (a + b)
    assert np.all((selfd // "Diffsum") == man), "Failed to diffsum column correctly"
    selfd.diffsum((1, 2), (3, 4), header="Diffsum", index="Diffsum", replace=True)


def test_limits():
    selfd = selfd_master.clone
    selfd.setas = "x..ye"
    assert selfd.min(1) == (-1, 0), "Minimum method failed"
    assert selfd.min() == (5.0, 0), "Minimum method failed"
    assert selfd.min(1, bounds=lambda r: r[0] > 2) == (3.0, 2.0), "Max with bounds failed"
    assert selfd.max() == (14, 9), "Max method failed"
    assert selfd.max(1) == (17, 9), "Max method failed"
    assert selfd.max(1, bounds=lambda r: r[0] < 5) == (5.0, 3.0), "Max with bounds failed"
    assert selfd.span() == (5.0, 14.0), "span method failed"
    assert selfd.span(1) == (-1.0, 17.0), "span method failed"
    assert selfd.span(1, bounds=lambda r: 2 < r.i < 8) == (5.0, 13.0), "span with bounds failed"


def test_stats():
    selfd = selfd_master.clone
    assert selfd.mean(1) == 8.0, "Simple channel mean failed"
    weights = 1 / (dy**2 + 1e-8)
    weights /= weights.sum()
    assert selfd.mean(1, sigma=2) == pytest.approx((weights @ y, np.linalg.norm(weights * dy)))
    assert np.allclose(selfd.std(1), 6.0553007081949835), "Simple Standard Deviation failed"
    assert np.allclose(selfd.std(1, 2), 2.7067331877422456), "Simple Standard Deviation failed"


def test_weighted_mean_with_equal_uncertainties():
    """Reproduce the reported mean error with the default uncertainty column."""
    data = Data(np.column_stack((np.arange(3), [2, 4, 6], [1, 1, 1])), setas="xye")
    assert data.mean() == pytest.approx((4.0, 1 / np.sqrt(3)))
    assert data.mean(sigma=False) == 4.0


@pytest.mark.parametrize("uncertainty_source", ["column", "array", "sequence"])
def test_weighted_mean_with_unequal_uncertainties(uncertainty_source):
    """Use the same normalised inverse-variance weights for value and uncertainty."""
    errors = [1.0, 2.0, 4.0]
    data = Data(
        np.column_stack((np.arange(3), [2, 4, 6], errors)),
        column_headers=["X", "Y", "Uncertainty"],
        setas="xy.",
    )
    sigma = {"column": "Uncertainty", "array": np.array(errors, dtype=np.float32), "sequence": errors}
    assert data.mean("Y", sigma=sigma[uncertainty_source]) == pytest.approx((54 / 21, 4 / np.sqrt(21)))


@pytest.mark.parametrize("use_column", [True, False])
def test_weighted_mean_respects_masks_and_bounds(use_column):
    """Exclude a row from both sums when either measurement is masked."""
    errors = [1.0, 3.0, 1.0, 2.0, 1.0]
    data = Data(np.column_stack((np.arange(5), [2, 80, 90, 4, 100], errors)), setas="xye")
    mask = np.zeros(data.shape, dtype=bool)
    mask[1, 1] = mask[2, 2] = True
    data.mask = mask
    sigma = None if use_column else np.ma.array(errors, mask=mask[:, 2])
    assert data.mean(sigma=sigma, bounds=lambda row: row.i < 4) == pytest.approx((2.4, np.sqrt(0.8)))
    assert all(np.ma.is_masked(result) for result in data.mean(sigma=sigma, bounds=lambda row: False))
    np.testing.assert_array_equal(data.mask, mask)


@pytest.mark.parametrize("method", ["min", "max", "mean", "std"])
def test_bounds_exception_restores_state(method):
    """A failing bounds callback must not leave a partial mask on the data."""
    data = Data(np.column_stack((np.arange(6), [8, 3, 9, 2, 7, 4])), setas="xy")
    data.mask = np.zeros(data.shape, dtype=bool)
    data.mask[2, 1] = True
    original_mask = data.to_numpy().mask.copy()
    original_values = data.to_numpy().data.copy()
    original_roles = str(data.setas)
    original_stack = len(data._masks)

    def broken_bounds(row):
        if row.i == 3:
            raise ValueError("bounds failed")
        return row.i % 2 == 0

    with pytest.raises(ValueError, match="bounds failed"):
        getattr(data, method)(1, bounds=broken_bounds)
    np.testing.assert_array_equal(data.to_numpy().mask, original_mask)
    np.testing.assert_array_equal(data.to_numpy().data, original_values)
    assert str(data.setas) == original_roles
    assert len(data._masks) == original_stack


def test_nested_mask_snapshots_are_independent():
    """Nested temporary masks restore each saved mask without aliasing."""
    data = selfd_master.clone
    data.mask = np.zeros(data.shape, dtype=bool)
    data.mask[1, 1] = True
    original = data.to_numpy().mask.copy()
    data._push_mask()
    data.mask[3, 2] = True
    temporary = data.to_numpy().mask.copy()
    data._push_mask()
    data.mask[5, 3] = True
    data._pop_mask()
    np.testing.assert_array_equal(data.to_numpy().mask, temporary)
    data._pop_mask()
    np.testing.assert_array_equal(data.to_numpy().mask, original)


def test_std_bounds_restores_mask():
    """A successful bounded standard deviation restores the original mask."""
    data = selfd_master.clone
    data.mask = np.zeros(data.shape, dtype=bool)
    data.mask[2, 1] = True
    original = data.to_numpy().mask.copy()
    data.std(1, bounds=lambda row: row.i in (1, 3, 5))
    np.testing.assert_array_equal(data.to_numpy().mask, original)


@pytest.mark.parametrize("column", [None, 1, "Signal"])
@pytest.mark.parametrize("method,expected", [("min", (2, 3)), ("max", (4, 5)), ("mean", 3)])
def test_bounds_original_indices_and_mask_restoration(column, method, expected):
    """Non-contiguous bounds retain original indices and restore the input mask."""
    data = Data(
        np.column_stack((np.arange(6), [8, 3, 9, 2, 7, 4])),
        column_headers=["Position", "Signal"], setas="xy",
    )
    data.mask = np.zeros(data.shape, dtype=bool)
    data.mask[2, 1] = True
    original_mask = data.to_numpy().mask.copy()
    result = getattr(data, method)(column, bounds=lambda row: row.i in (1, 3, 5))
    assert result == expected
    np.testing.assert_array_equal(data.to_numpy().mask, original_mask)
    assert str(data.setas) == "xy"


if __name__ == "__main__":  # Run some tests manually to allow debugging
    pytest.main(["--pdb", __file__])
