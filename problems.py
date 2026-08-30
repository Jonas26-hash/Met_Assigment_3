"""Modelos y metadatos académicos, independientes de Streamlit."""

from dataclasses import dataclass
import math
from typing import Callable

import pandas as pd


def temperature_g(T):
    return 18 + 8 * math.exp(-0.15 * T)


def temperature_residual(T):
    return T - temperature_g(T)


def temperature_g_derivative(T):
    return -1.2 * math.exp(-0.15 * T)


def storage_function(t):
    return t**3 - 7*t - 5


def storage_derivative(t):
    return 3*t**2 - 7


def server_function(x):
    return math.exp(-x) - x**2 + 0.2


@dataclass(frozen=True)
class Problem:
    key: str
    number: str
    method: str
    title: str
    context: str
    variable: str
    unit: str
    function: Callable
    defaults: tuple[float, ...]
    domain: tuple[float, float]
    model_latex: str
    iteration_latex: str

    @property
    def label(self):
        return f"{self.method} — {self.title}"


PROBLEMS = {
    "fixed": Problem("fixed", "01", "Punto Fijo", "Control de temperatura",
        "Un centro de datos debe mantener la temperatura de equilibrio de una sala de servidores. "
        "El modelo relaciona la temperatura con una contribución exponencial decreciente.",
        "T", "°C", temperature_residual, (20.0,), (14.0, 24.0),
        r"T = 18 + 8e^{-0.15T}",
        r"T_{i+1} = g(T_i) = 18 + 8e^{-0.15T_i}"),
    "newton": Problem("newton", "02", "Newton-Raphson", "Sistema de almacenamiento",
        "Una empresa desea dimensionar un sistema de almacenamiento. La solución positiva del modelo "
        "representa el tiempo promedio de respuesta, en milisegundos, asociado a una condición de operación.",
        "t", "ms", storage_function, (3.0,), (0.0, 4.0),
        r"f(t) = t^3 - 7t - 5 = 0",
        r"t_{i+1} = t_i - \frac{f(t_i)}{f'(t_i)} = t_i - \frac{t_i^3-7t_i-5}{3t_i^2-7}"),
    "secant": Problem("secant", "03", "Secante", "Rendimiento del servidor",
        "Un servidor experimenta cambios de rendimiento según el nivel de carga. Se busca el nivel "
        "de carga normalizado que hace cero el modelo proporcionado.",
        "x", "", server_function, (0.5, 1.0), (0.0, 2.0),
        r"f(x) = e^{-x} - x^2 + 0.2 = 0",
        r"x_{i+1} = x_i - \frac{f(x_i)(x_i-x_{i-1})}{f(x_i)-f(x_{i-1})}"),
}


def exploration(problem: Problem) -> pd.DataFrame:
    values = [0, 1, 2, 3, 4] if problem.key == "newton" else [0, 0.5, 1, 1.5, 2]
    results = [problem.function(value) for value in values]
    return pd.DataFrame({problem.variable: values, f"f({problem.variable})": results,
                         "Signo": ["+" if value > 0 else "−" if value < 0 else "0" for value in results]})
