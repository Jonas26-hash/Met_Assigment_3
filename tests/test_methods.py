import math

import pandas as pd
import pytest

from methods import approximate_error, fixed_point, newton_raphson, secant
from problems import (server_function, storage_derivative, storage_function,
                      temperature_g, temperature_residual)


def run_default(key, **kwargs):
    if key == "fixed":
        return fixed_point(temperature_g, temperature_residual, 20.0, **kwargs)
    if key == "newton":
        return newton_raphson(storage_function, storage_derivative, 3.0, **kwargs)
    return secant(server_function, 0.5, 1.0, **kwargs)


@pytest.mark.parametrize("key,func,expected", [
    ("fixed", temperature_residual, 18.499),
    ("newton", storage_function, 2.9488),
    ("secant", server_function, 0.80454),
])
def test_convergence_residual_error_and_iteration_contract(key, func, expected):
    result, frame = run_default(key)
    assert result.converged
    assert result.root > 0
    assert result.root == pytest.approx(expected, abs=0.002)
    assert result.residual == func(result.root)
    assert abs(result.residual) < 0.0001
    assert result.iterations == len(frame) <= 50
    assert pd.isna(frame.iloc[0]["error"])
    assert result.error == frame.iloc[-1]["error"]
    if result.reason == "tolerance":
        assert result.error <= 0.01
    else:
        assert abs(result.residual) <= 1e-12


def test_fixed_point_every_row_uses_the_model_and_previous_result():
    result, frame = run_default("fixed")
    previous = 20.0
    for row in frame.to_dict("records"):
        assert row["previous"] == previous
        assert row["current"] == temperature_g(previous)
        assert row["f_previous"] == temperature_residual(previous)
        assert row["residual"] == temperature_residual(row["current"])
        if row["iteration"] > 1:
            assert row["error"] == abs((row["current"] - previous) / row["current"]) * 100
        previous = row["current"]
    assert result.root == previous


def test_newton_every_row_and_consecutive_errors():
    result, frame = run_default("newton")
    previous = 3.0
    for row in frame.to_dict("records"):
        assert row["previous"] == previous
        assert row["f_previous"] == storage_function(previous)
        assert row["derivative"] == storage_derivative(previous)
        assert row["current"] == previous - row["f_previous"] / row["derivative"]
        assert row["residual"] == storage_function(row["current"])
        if row["iteration"] > 1:
            assert row["error"] == abs((row["current"] - previous) / row["current"]) * 100
        previous = row["current"]
    assert result.root == previous


def test_secant_every_row_denominator_and_pair_update():
    result, frame = run_default("secant")
    previous, current = 0.5, 1.0
    for row in frame.to_dict("records"):
        assert (row["previous"], row["current"]) == (previous, current)
        assert row["f_previous"] == server_function(previous)
        assert row["f_current"] == server_function(current)
        assert row["denominator"] == row["f_current"] - row["f_previous"]
        assert row["next"] == current - row["f_current"] * (current - previous) / row["denominator"]
        assert row["residual"] == server_function(row["next"])
        if row["iteration"] > 1:
            assert row["error"] == abs((row["next"] - current) / row["next"]) * 100
        previous, current = current, row["next"]
    assert result.root == current


@pytest.mark.parametrize("key", ["fixed", "newton", "secant"])
def test_maximum_iterations(key):
    result, frame = run_default(key, max_iterations=1)
    assert not result.converged
    assert result.reason == "max_iterations"
    assert result.iterations == len(frame) == 1
    assert result.error is None


@pytest.mark.parametrize("slope", [0, 1e-13, -1e-13, 1e-12])
def test_newton_small_derivative(slope):
    result, frame = newton_raphson(lambda x: 1.0, lambda x: slope, 3.0)
    assert not result.converged
    assert result.reason == "small_derivative"
    assert result.root == 3 and result.residual == 1
    assert frame.empty


@pytest.mark.parametrize("x0,x1", [(1, 1), (0, 1e-13)])
def test_secant_small_denominator(x0, x1):
    result, _ = secant(lambda x: x + 1, x0, x1)
    assert not result.converged
    assert result.reason == "small_denominator"


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("key", ["fixed", "newton", "secant"])
def test_non_finite_initial_value(key, bad):
    if key == "fixed":
        result, frame = fixed_point(temperature_g, temperature_residual, bad)
    elif key == "newton":
        result, frame = newton_raphson(storage_function, storage_derivative, bad)
    else:
        result, frame = secant(server_function, 0.5, bad)
    assert result.reason == "non_finite"
    assert not result.converged
    assert frame.empty


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_function_values(bad):
    for result, _ in [fixed_point(lambda x: bad, lambda x: 1, 2),
                      newton_raphson(lambda x: bad, lambda x: 1, 2),
                      secant(lambda x: bad, 1, 2)]:
        assert result.reason == "non_finite" and not result.converged


def test_overflow_in_models_is_reported():
    for result, _ in [fixed_point(temperature_g, temperature_residual, -10000),
                      newton_raphson(storage_function, storage_derivative, 1e200),
                      secant(server_function, -10000, 1)]:
        assert result.reason == "overflow" and not result.converged


def test_stagnation_precedes_zero_error_tolerance():
    for result, frame in [fixed_point(lambda x: x, lambda x: 1, 1),
                          newton_raphson(lambda x: 1, lambda x: 1e300, 1),
                          secant(lambda x: 1 if x == 1 else 1e20, 2, 1)]:
        assert result.reason == "stagnation"
        assert not result.converged
        assert result.iterations == len(frame) == 1


def test_two_cycle_is_detected():
    result, frame = newton_raphson(lambda x: x**3 - 2*x + 2, lambda x: 3*x*x - 2, 0)
    assert result.reason == "cycle" and not result.converged
    assert frame.iloc[-1]["current"] == 0
    assert pd.isna(frame.iloc[-1]["error"])


def test_zero_candidate_uses_residual_and_can_continue():
    result, frame = fixed_point(lambda x: x - 1, lambda x: x + 1, 1)
    assert frame.iloc[0]["current"] == 0
    assert pd.isna(frame.iloc[0]["error"])
    assert result.root == -1 and result.converged and result.reason == "residual"
    assert approximate_error(0, 2) is None


def test_exact_root_at_zero_stops_by_residual():
    for result, frame in [fixed_point(lambda x: 0, lambda x: x, 1),
                          newton_raphson(lambda x: x, lambda x: 1, 1),
                          secant(lambda x: x, 1, 2)]:
        assert result.root == 0 and result.residual == 0
        assert result.reason == "residual" and result.converged
        assert result.error is None and len(frame) == 1


def test_initial_root_needs_no_updates():
    for result, frame in [fixed_point(lambda x: x, lambda x: x, 0),
                          newton_raphson(lambda x: x*x, lambda x: 2*x, 0),
                          secant(lambda x: x, 0, 1), secant(lambda x: x, 1, 0)]:
        assert result.root == 0 and result.converged
        assert result.iterations == 0 and frame.empty


def test_divergence_safety_limit():
    result, frame = fixed_point(lambda x: 1e101, lambda x: 1, 2)
    assert result.reason == "divergence" and not result.converged
    assert frame.empty


def test_failed_step_preserves_last_completed_row():
    result, frame = newton_raphson(lambda x: x + 1, lambda x: 0 if x == -2 else 0.5, 0)
    assert result.reason == "small_derivative"
    assert result.iterations == 1
    assert result.root == frame.iloc[-1]["current"] == -2
    assert result.residual == -1


@pytest.mark.parametrize("kwargs", [{"tolerance": 0}, {"tolerance": -1}, {"tolerance": math.nan},
                                    {"tolerance": math.inf}, {"max_iterations": 0},
                                    {"max_iterations": 1.5}, {"max_iterations": True}])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        run_default("fixed", **kwargs)


def test_secant_does_not_require_opposite_signs():
    result, _ = secant(server_function, 0.1, 0.5)
    assert server_function(0.1) > 0 and server_function(0.5) > 0
    assert result.converged and result.root > 0
