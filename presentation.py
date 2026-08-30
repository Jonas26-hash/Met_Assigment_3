"""Formato, tablas y pasos pedagógicos derivados de los resultados reales."""

from html import escape
import math

import pandas as pd

from methods import MethodResult
from problems import Problem, temperature_g_derivative


def number(value, decimals=6):
    if value is None or pd.isna(value):
        return "—"
    if not math.isfinite(value):
        return "∞" if value > 0 else "−∞"
    if value != 0 and (abs(value) < 10 ** (-decimals) or abs(value) >= 1e8):
        return f"{value:.{decimals}e}"
    return f"{value:.{decimals}f}"


def latex_number(value, decimals=6):
    text = number(value, decimals)
    if "e" in text:
        mantissa, exponent = text.split("e")
        return rf"{mantissa}\times 10^{{{int(exponent)}}}"
    return text


def initial_text(problem: Problem, result: MethodResult, decimals=6):
    return " · ".join(f"{problem.variable}{i} = {number(value, decimals)}"
                       for i, value in enumerate(result.initial_values))


def summary_cards(problem, result, decimals):
    cards = [
        ("MÉTODO", problem.method, "Algoritmo implementado desde cero"),
        ("VALOR(ES) INICIAL(ES)", initial_text(problem, result, decimals), "Punto de partida de esta ejecución"),
        ("TOLERANCIA", f"{number(result.tolerance, decimals)} %", f"Máximo: {result.max_iterations} iteraciones"),
        ("ITERACIONES", str(result.iterations), "Actualizaciones completadas"),
        ("RAÍZ APROXIMADA" if result.converged else "ÚLTIMA APROXIMACIÓN",
         f"{number(result.root, decimals)} {problem.unit}".strip(), "Solución numérica" if result.converged else "Solución no confirmada"),
        ("ERROR FINAL", number(result.error, decimals) + (" %" if result.error is not None else ""), "Error relativo aproximado · Ea"),
        ("RESIDUO |f(x*)|", number(abs(result.residual) if result.residual is not None else None, decimals), "Verificación en el modelo original"),
    ]
    return '<div class="summary-grid">' + "".join(
        f'<div class="summary-card"><span>{escape(label)}</span><strong>{escape(value)}</strong>'
        f'<small>{escape(hint)}</small></div>' for label, value, hint in cards
    ) + "</div>"


TABLE_LABELS = {
    "fixed": {"iteration": "Iteración", "previous": "T_i", "current": "g(T_i) = T_(i+1)",
              "f_previous": "f(T_i)", "residual": "f(T_(i+1))", "error": "Error aproximado (%)"},
    "newton": {"iteration": "Iteración", "previous": "t_i", "f_previous": "f(t_i)",
               "derivative": "f′(t_i)", "current": "t_(i+1)", "residual": "f(t_(i+1))", "error": "Error aproximado (%)"},
    "secant": {"iteration": "Iteración", "previous": "x_(i−1)", "current": "x_i",
               "f_previous": "f(x_(i−1))", "f_current": "f(x_i)", "denominator": "f(x_i) − f(x_(i−1))",
               "next": "x_(i+1)", "residual": "f(x_(i+1))", "error": "Error aproximado (%)"},
}


def iteration_table(frame, key):
    return frame.rename(columns=TABLE_LABELS[key]).copy()


def display_table(frame, decimals):
    """Copia de presentación; los datos originales y CSV no se modifican."""
    shown = frame.copy()
    for column in shown.columns:
        if column != "Iteración" and pd.api.types.is_numeric_dtype(shown[column]):
            shown[column] = shown[column].map(lambda value: number(value, decimals))
    return shown.fillna("—")


def csv_bytes(frame, key):
    # 17 cifras significativas permiten reconstruir un float64 (round trip).
    return iteration_table(frame, key).to_csv(index=False, float_format="%.17g").encode("utf-8-sig")


def local_convergence(root):
    if root is None:
        return None
    try:
        value = abs(temperature_g_derivative(root))
        return value if math.isfinite(value) else None
    except (ValueError, OverflowError):
        return None


def interpretation(problem, result, decimals=6):
    if not result.converged:
        return ("No se ha confirmado una solución con los criterios configurados. "
                "La última aproximación es solo un resultado parcial. " + result.message)
    value = number(result.root, decimals)
    if problem.key == "fixed":
        return (f"Temperatura de equilibrio: T* ≈ {value} °C. Representa el equilibrio del modelo de la sala "
                "de servidores. El modelo no proporciona límites térmicos para afirmar que sea segura o ideal.")
    if problem.key == "newton":
        if result.root <= 0:
            return (f"Se obtuvo una raíz matemática t* ≈ {value}, pero no la solución positiva solicitada. "
                    "No se interpreta como tiempo de respuesta válido. Prueba t₀ = 3.")
        return (f"Tiempo de respuesta aproximado: t* ≈ {value} ms. Es la solución positiva del modelo "
                "asociada a la condición de operación descrita; no permite deducir otras métricas de rendimiento.")
    if result.root < 0:
        return (f"Se obtuvo una raíz matemática x* ≈ {value}, fuera del dominio de carga no negativa. "
                "No corresponde a la carga buscada. Prueba x₀ = 0.5 y x₁ = 1.")
    return (f"Nivel de carga normalizado: x* ≈ {value} (sin unidades). En este valor se anula el modelo "
            "de rendimiento. No se deduce una capacidad máxima, un porcentaje de uso ni un rendimiento óptimo.")


def result_summary(problem, result, decimals):
    return "\n".join([
        f"Método: {problem.method}",
        f"Valor(es) inicial(es): {initial_text(problem, result, decimals)}",
        f"Tolerancia: {number(result.tolerance, decimals)} %",
        f"Raíz aproximada / último valor: {number(result.root, decimals)} {problem.unit}".rstrip(),
        f"Iteraciones: {result.iterations} / {result.max_iterations}",
        f"Ea final: {number(result.error, decimals)}" + (" %" if result.error is not None else ""),
        f"f(x*): {number(result.residual, decimals)}",
        f"Residuo |f(x*)|: {number(abs(result.residual) if result.residual is not None else None, decimals)}",
        f"Estado: {'Convergencia alcanzada' if result.converged else 'Sin convergencia confirmada'}",
        f"Criterio de parada: {result.message}",
        f"Conclusión: {interpretation(problem, result, decimals)}",
    ])


def manual_steps(frame, key, decimals=6):
    """Primeras tres filas reales; nunca recalcula una trayectoria alternativa."""
    steps = []
    n = lambda value: latex_number(value, decimals)
    for row in frame.head(3).to_dict("records"):
        iteration = row["iteration"]
        p, current = n(row["previous"]), n(row["current"])
        if key == "fixed":
            i = iteration - 1
            formulas = [rf"T_{{{i}}} = {p}",
                        rf"T_{{{i+1}}} = 18 + 8e^{{-0.15({p})}} = {current}",
                        rf"f(T_{{{i+1}}}) = {n(row['residual'])}"]
            actual, previous = current, p
        elif key == "newton":
            i = iteration - 1
            formulas = [rf"t_{{{i}}} = {p},\quad f(t_{{{i}}}) = {n(row['f_previous'])},\quad f'(t_{{{i}}}) = {n(row['derivative'])}",
                        rf"t_{{{i+1}}} = ({p}) - \frac{{{n(row['f_previous'])}}}{{{n(row['derivative'])}}} = {current}",
                        rf"f(t_{{{i+1}}}) = {n(row['residual'])}"]
            actual, previous = current, p
        else:
            i = iteration
            actual, previous = n(row["next"]), current
            formulas = [rf"x_{{{i-1}}}={p},\quad x_{{{i}}}={current}",
                        rf"f(x_{{{i-1}}})={n(row['f_previous'])},\quad f(x_{{{i}}})={n(row['f_current'])}",
                        rf"d = f(x_{{{i}}})-f(x_{{{i-1}}}) = {n(row['denominator'])}",
                        rf"x_{{{i+1}}}=({current})-\frac{{({n(row['f_current'])})[({current})-({p})]}}{{{n(row['denominator'])}}}={actual}",
                        rf"f(x_{{{i+1}}})={n(row['residual'])}"]
        if pd.isna(row["error"]):
            formulas.append(r"E_a = \text{—}")
        else:
            formulas.append(rf"E_a = \left|\frac{{({actual})-({previous})}}{{{actual}}}\right|\times100 = {n(row['error'])}\%")
        steps.append((iteration, formulas))
    return steps


def comparison_table():
    return pd.DataFrame({
        "Característica": ["Requiere derivada", "Valores iniciales", "Fórmula", "Velocidad de convergencia", "Riesgos", "Condición destacada"],
        "Punto Fijo": ["No para iterar; g′ ayuda a analizar", "Una aproximación", "xᵢ₊₁ = g(xᵢ)",
                       "Usualmente lineal si 0 < |g′(x*)| < 1", "Depende de g; puede divergir u oscilar", "|g′(x*)| < 1: condición local"],
        "Newton-Raphson": ["Sí: f′(x)", "Una aproximación", "xᵢ₊₁ = xᵢ − f(xᵢ)/f′(xᵢ)",
                           "Cuadrática cerca de raíz simple, con regularidad", "Derivada pequeña; mala elección inicial", "f′(x*) ≠ 0 y comienzo suficientemente próximo"],
        "Secante": ["No requiere derivada analítica", "Dos aproximaciones", "xᵢ₊₁ = xᵢ − f(xᵢ)(xᵢ−xᵢ₋₁)/(f(xᵢ)−f(xᵢ₋₁))",
                    "Superlineal (≈ 1.618) bajo condiciones locales", "Denominador pequeño; no encierra la raíz", "f(xᵢ) − f(xᵢ₋₁) ≠ 0"],
    })
