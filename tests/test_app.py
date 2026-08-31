import json
import importlib
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "streamlit_app.py"


def test_vercel_entrypoint_exports_streamlit_asgi_app():
    launcher = importlib.import_module("app")
    assert isinstance(launcher.app, st.App)
    assert callable(launcher.app)
    assert Path(launcher.app.script_path).resolve() == APP.resolve()
    vercel_config = json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))
    assert vercel_config["fluid"] is True


@pytest.fixture
def app():
    return AppTest.from_file(str(APP), default_timeout=30).run()


@pytest.mark.parametrize("key", ["fixed", "newton", "secant"])
def test_all_methods_render_with_formulas_tables_charts_and_export(app, key):
    app.selectbox("problem").set_value(key).run()
    assert not app.exception
    assert len(app.tabs) == 5
    assert [tab.label for tab in app.tabs] == ["📘 Problema", "🧮 Procedimiento", "📊 Iteraciones", "📉 Convergencia", "💡 Interpretación"]
    assert len(app.latex) >= 10
    assert len(app.get("plotly_chart")) == 3
    assert len(app.get("download_button")) == 1
    assert len(app.code) == 1
    assert "Conclusión:" in app.code[0].value
    assert any("Convergencia alcanzada" in item.value for item in app.success)
    result = app.session_state["runs"][key][1]
    assert result.converged
    if key == "fixed":
        assert any("|g′(T*)| < 1" in item.value for item in app.success)
        assert app.metric[0].label == "|g′(T*)|"


def test_decimals_only_change_presentation(app):
    original = app.session_state["runs"]["fixed"][1]
    csv_before = app.session_state["runs"]["fixed"][2].to_csv(index=False)
    app.select_slider("decimals").set_value(10).run()
    assert not app.exception
    assert app.session_state["runs"]["fixed"][1] == original
    assert app.session_state["runs"]["fixed"][2].to_csv(index=False) == csv_before
    assert f"{original.root:.10f}" in app.code[0].value


def test_changed_parameters_require_execute_and_charts_keep_saved_tolerance(app):
    app.number_input("tolerance").set_value(0.5).run()
    assert any("sin ejecutar" in item.value for item in app.warning)
    assert app.session_state["runs"]["fixed"][1].tolerance == 0.01
    app.button("execute").click().run()
    assert not app.exception
    assert app.session_state["runs"]["fixed"][1].tolerance == 0.5
    chart = app.get("plotly_chart")[1]
    spec = json.loads(chart.proto.spec)
    assert spec["layout"]["shapes"][0]["y0"] == 0.5


def test_secant_identical_values_shows_failure_without_crashing(app):
    app.selectbox("problem").set_value("secant").run()
    app.number_input("initial_secant_0").set_value(1.0)
    app.number_input("initial_secant_1").set_value(1.0)
    app.button("execute").click().run()
    assert not app.exception
    assert any("denominador" in item.value for item in app.warning)
    assert "No se ha confirmado" in app.code[0].value


def test_negative_newton_root_is_not_claimed_as_response_time(app):
    app.selectbox("problem").set_value("newton").run()
    app.number_input("initial_newton_0").set_value(-2.0)
    app.button("execute").click().run()
    assert not app.exception
    assert any("no la solución positiva" in item.value for item in app.warning)


def test_maximum_iterations_status(app):
    app.number_input("maximum").set_value(1)
    app.button("execute").click().run()
    assert not app.exception
    assert any("máximo de iteraciones" in item.value for item in app.warning)
    assert app.session_state["runs"]["fixed"][1].iterations == 1


def test_overflow_input_is_handled_in_ui(app):
    app.number_input("initial_fixed_0").set_value(-10000.0)
    app.button("execute").click().run()
    assert not app.exception
    assert any("desbordamiento" in item.value for item in app.warning)
