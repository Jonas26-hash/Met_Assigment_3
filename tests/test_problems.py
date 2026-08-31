from dataclasses import replace
import io
import math

import pandas as pd
import pytest

from streamlit_app import solve
from charts import convergence_chart, function_chart
from presentation import (csv_bytes, display_table, interpretation, iteration_table,
                          local_convergence, manual_steps, number, result_summary)
from problems import (PROBLEMS, exploration, server_function, storage_derivative,
                      storage_function, temperature_g, temperature_g_derivative, temperature_residual)


@pytest.mark.parametrize("value", [0.0, 1.0, 3.0, 20.0])
def test_models_and_derivatives(value):
    assert temperature_g(value) == 18 + 8 * math.exp(-0.15 * value)
    assert temperature_residual(value) == value - temperature_g(value)
    assert temperature_g_derivative(value) == -1.2 * math.exp(-0.15 * value)
    assert storage_function(value) == value**3 - 7*value - 5
    assert storage_derivative(value) == 3*value**2 - 7
    assert server_function(value) == math.exp(-value) - value**2 + 0.2
    h = 1e-5
    assert storage_derivative(value) == pytest.approx((storage_function(value+h)-storage_function(value-h))/(2*h), rel=1e-7)
    assert temperature_g_derivative(value) == pytest.approx((temperature_g(value+h)-temperature_g(value-h))/(2*h), rel=1e-7)


def test_initial_explorations_and_local_fixed_condition():
    assert exploration(PROBLEMS["newton"])["f(t)"].tolist() == [-5, -11, -11, 1, 31]
    table = exploration(PROBLEMS["secant"])
    assert table["x"].tolist() == [0, 0.5, 1, 1.5, 2]
    assert table["Signo"].tolist() == ["+", "+", "−", "−", "−"]
    p = PROBLEMS["fixed"]
    result, _ = solve(p, p.defaults, 0.01, 50)
    assert local_convergence(result.root) == abs(temperature_g_derivative(result.root)) < 1


@pytest.mark.parametrize("key", list(PROBLEMS))
def test_presentation_does_not_round_calculations_or_csv(key):
    p = PROBLEMS[key]
    result, frame = solve(p, p.defaults, 0.01, 50)
    original = frame.copy(deep=True)
    for decimals in (4, 6, 8, 10):
        display_table(iteration_table(frame, key), decimals)
        result_summary(p, result, decimals)
    pd.testing.assert_frame_equal(frame, original)
    restored = pd.read_csv(io.BytesIO(csv_bytes(frame, key)), float_precision="round_trip")
    pd.testing.assert_frame_equal(restored, iteration_table(frame, key), check_dtype=False, check_exact=True)
    steps = manual_steps(frame, key, 10)
    assert len(steps) == min(3, len(frame))
    assert steps[0][0] == 1
    for (_, formulas), row in zip(steps, frame.head(3).to_dict("records")):
        current = row["next"] if key == "secant" else row["current"]
        assert any(number(current, 10) in formula for formula in formulas)
    assert "\\text{—}" in steps[0][1][-1]


@pytest.mark.parametrize("key", list(PROBLEMS))
def test_convergence_chart_uses_actual_error_data_and_tolerance(key):
    p = PROBLEMS[key]
    result, frame = solve(p, p.defaults, 0.01, 50)
    fig = convergence_chart(frame, result.tolerance)
    valid = frame.dropna(subset=["error"])
    assert list(fig.data[0].x) == valid["iteration"].tolist()
    assert list(fig.data[0].y) == valid["error"].tolist()
    assert fig.layout.xaxis.title.text == "Iteración"
    assert fig.layout.yaxis.title.text == "Error aproximado (%)"
    assert fig.layout.shapes[0].y0 == fig.layout.shapes[0].y1 == 0.01
    assert convergence_chart(frame, 0.25).layout.shapes[0].y0 == 0.25
    function = function_chart(p, result)
    assert list(function.data[-1].x) == [result.root]
    assert list(function.data[-1].y) == [result.residual]


def test_zero_error_in_linear_plot_and_empty_errors():
    frame = pd.DataFrame({"iteration": [1, 2, 3], "error": [None, 2, 0]})
    assert list(convergence_chart(frame).data[0].y) == [2, 0]
    assert list(convergence_chart(frame, logarithmic=True).data[0].y) == [2]
    assert convergence_chart(frame, logarithmic=True).layout.annotations[0].y == -2
    empty = frame.iloc[:1]
    fig = convergence_chart(empty)
    assert len(fig.data[0].x) == 0
    assert fig.layout.shapes[0].y0 == 0.01


def test_interpretation_respects_physical_domain_and_failure():
    p = PROBLEMS["newton"]
    negative, _ = solve(p, (-2.0,), 0.01, 50)
    assert negative.converged and negative.root < 0
    assert "no la solución positiva" in interpretation(p, negative)
    failed = replace(negative, converged=False, reason="max_iterations")
    assert "No se ha confirmado" in interpretation(p, failed)
    assert "tiempo de respuesta" not in interpretation(p, failed)


def test_small_nonzero_values_are_not_presented_as_exact_zero():
    assert number(1e-12, 4) == "1.0000e-12"
    assert number(None) == "—"
