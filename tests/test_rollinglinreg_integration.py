import numpy as np
import pytest

from decorrelategrids.rollinglinreg import regression
from decorrelategrids.synthgen import synthgen


def test_rollinglinreg_accepts_synthgen_grids():
    A, B, _ = synthgen(
        shape=(31, 31),
        bounds=(0.0, 3000.0, 0.0, 3000.0),
        descending_y=False,
        c0=1.5,
        c1=0.01,
        noise_std=0.05,
        seed=42,
    )
    out = regression(A=A, B=B, window_halfwidth_x=400.0)
    assert set(out.keys()) == {"c0", "c1", "rv", "pv", "se", "ie", "np", "nr"}
    for key, ds in out.items():
        assert ds[key].shape == A.shape
        assert np.allclose(ds.x.values, A.x.values)
        assert np.allclose(ds.y.values, A.y.values)
    assert np.any(~np.isnan(out["c1"]["c1"].values))


@pytest.mark.xfail(
    reason="Issue #9: wrap_linregress swaps dependent (A) and independent (B) variables",
    strict=True,
)
def test_rollinglinreg_recovers_true_coefficients_issue_9():
    A, B, _ = synthgen(
        shape=(31, 31),
        bounds=(0.0, 3000.0, 0.0, 3000.0),
        descending_y=False,
        c0=2.5,
        c1=0.01,
        noise_std=0.0,
        seed=42,
    )
    out = regression(A=A, B=B, window_halfwidth_x=400.0)
    assert np.isclose(np.nanmedian(out["c1"]["c1"].values), 0.01, rtol=1e-4)
    assert np.isclose(np.nanmedian(out["c0"]["c0"].values), 2.5, rtol=1e-4)


@pytest.mark.xfail(
    reason="Issue #12: negative coordinate spacing produces negative window_halfwidth_y_i",
    strict=True,
)
def test_rollinglinreg_descending_y_issue_12():
    A, B, _ = synthgen(
        shape=(31, 31),
        bounds=(0.0, 3000.0, 0.0, 3000.0),
        descending_y=True,
        c0=1.5,
        c1=0.01,
        noise_std=0.05,
        seed=42,
    )
    out = regression(A=A, B=B, window_halfwidth_x=400.0)
    assert np.any(~np.isnan(out["c1"]["c1"].values))
