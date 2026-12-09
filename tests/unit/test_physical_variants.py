"""The physical density variants used by the post hoc robustness check."""

import pytest

from bpk.study.run import PHYSICAL_VARIANTS, build


def test_pre_specified_density_is_listed_first() -> None:
    assert next(iter(PHYSICAL_VARIANTS)) == "fhs"


def test_unknown_variant_is_rejected() -> None:
    with pytest.raises(ValueError):
        build(None, "sp6m", 10, 1, physical="nope")  # type: ignore[arg-type]


def test_capped_variant_is_listed_after_the_pre_specified_one() -> None:
    assert "fhs_capped" in PHYSICAL_VARIANTS
    assert next(iter(PHYSICAL_VARIANTS)) != "fhs_capped"


def test_variance_cap_bounds_simulated_losses() -> None:
    import numpy as np

    from bpk.physical import fhs

    p = fhs.GjrParams(omega=1e-6, a=0.02, g=0.15, b=0.85, mean=0.0)
    z = np.array([-10.0, -1.0, 0.0, 1.0])  # one extreme shock in the pool, as in October 1987
    free = fhs.simulate_horizon(z, 4e-4, p, 0.0, 126, 2000, np.random.default_rng(1))
    capped = fhs.simulate_horizon(z, 4e-4, p, 0.0, 126, 2000, np.random.default_rng(1), 4e-4)
    assert float(np.min(capped)) > float(np.min(free))
    assert np.all(np.isfinite(capped))


def test_no_cap_leaves_the_simulation_unchanged() -> None:
    import numpy as np

    from bpk.physical import fhs

    p = fhs.GjrParams(omega=1e-6, a=0.03, g=0.08, b=0.9, mean=0.0)
    z = np.random.default_rng(0).standard_normal(500)
    a = fhs.simulate_horizon(z, 1e-4, p, 0.0, 21, 100, np.random.default_rng(2))
    b = fhs.simulate_horizon(z, 1e-4, p, 0.0, 21, 100, np.random.default_rng(2), None)
    assert np.array_equal(a, b)


def test_effective_sample_size_detects_one_dominant_path() -> None:
    import numpy as np

    from bpk.estimation import sdf

    x = np.tile(np.linspace(-0.3, 0.3, 1000), (2, 1))
    x[1, 0] = -12.0  # one impossible path
    panel = sdf.Panel(x, np.zeros((2, 5)), np.zeros((2, 5)), np.zeros(2), np.zeros(2))
    ess = sdf.effective_sample_size("crra", np.array([[1.5], [1.5]]), panel)
    assert ess[0] > 500
    assert ess[1] < 2
