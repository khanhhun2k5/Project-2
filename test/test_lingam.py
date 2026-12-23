import numpy as np

from src.lingam import direct_lingam_order, var_lingam_order, var_residuals


def acyclic(rng, n, order):
    """order[0] → order[1] → …, mọi cạnh có hệ số 0,8; nhiễu đều (không Gauss)."""
    x = np.zeros((n, len(order)))
    for step, node in enumerate(order):
        x[:, node] = rng.uniform(-1, 1, n) + 0.8 * x[:, order[:step]].sum(axis=1)
    return x


def test_recovers_order():
    rng = np.random.default_rng(0)
    for _ in range(5):
        order = rng.permutation(5)
        assert np.array_equal(direct_lingam_order(acyclic(rng, 5000, order)), order)


def test_batch_agrees_with_single_calls_and_scale_is_irrelevant():
    rng = np.random.default_rng(1)
    x = np.stack([acyclic(rng, 800, rng.permutation(4)) for _ in range(6)])
    batch = direct_lingam_order(x)
    assert np.array_equal(batch, [direct_lingam_order(one) for one in x])
    assert np.array_equal(batch, direct_lingam_order(x * np.array([1, 50, 0.1, 3]) + 7))


def test_var_step_removes_lagged_effects():
    rng = np.random.default_rng(2)
    shocks = acyclic(rng, 8000, np.array([2, 0, 1]))
    lag = np.array([[0.3, 0.2, 0.0], [0.0, 0.4, 0.1], [0.2, 0.0, 0.3]])
    x = np.zeros_like(shocks)
    for t in range(1, len(x)):
        x[t] = x[t - 1] @ lag + shocks[t]
    residual = var_residuals(x)
    assert np.allclose(residual, shocks[1:] - shocks[1:].mean(axis=0), atol=0.1)
    assert np.array_equal(var_lingam_order(x), [2, 0, 1])
    rows = np.stack([np.arange(1, len(x))] * 2)
    assert np.array_equal(var_lingam_order(x, rows), [[2, 0, 1]] * 2)
