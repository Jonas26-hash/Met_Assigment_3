"""Métodos abiertos escritos desde cero, sin dependencias de la interfaz.

Cada solver devuelve (MethodResult, DataFrame). No se redondea ningún cálculo.
Una fila es una actualización completada; la primera tiene error=None por
convención académica. residual conserva el signo de f(root).
"""

from dataclasses import dataclass
import math
from numbers import Integral
from typing import Callable

import pandas as pd

ScalarFunction = Callable[[float], float]
RESIDUAL_THRESHOLD = 1e-12
DERIVATIVE_THRESHOLD = 1e-12
DENOMINATOR_THRESHOLD = 1e-12
DIVERGENCE_LIMIT = 1e100  # Protección numérica, no prueba de divergencia matemática.

REASONS = {
    "residual": "Se alcanzó el umbral del residuo |f(x*)| ≤ 10⁻¹².",
    "tolerance": "El error aproximado porcentual alcanzó la tolerancia configurada.",
    "max_iterations": "Se alcanzó el máximo de iteraciones.",
    "stagnation": "El método se estancó: se repite una aproximación sin residuo pequeño.",
    "cycle": "Se detectó un ciclo de período dos sin residuo pequeño.",
    "small_derivative": "Newton-Raphson no puede continuar porque la derivada es cero o demasiado cercana a cero.",
    "small_denominator": "El método de la Secante no puede continuar porque el denominador es cero o demasiado pequeño.",
    "non_finite": "Se detectó NaN o infinito; se detuvo el cálculo.",
    "overflow": "Se produjo un desbordamiento numérico (overflow). Prueba otros valores iniciales.",
    "domain_error": "No se pudo evaluar la función dentro de su dominio numérico.",
    "divergence": "La aproximación excedió el límite de seguridad numérica (10¹⁰⁰); posible divergencia.",
}


@dataclass(frozen=True)
class MethodResult:
    root: float | None
    residual: float | None
    error: float | None
    iterations: int
    converged: bool
    reason: str
    initial_values: tuple[float, ...]
    tolerance: float
    max_iterations: int

    @property
    def message(self) -> str:
        return REASONS[self.reason]


class NumericalFailure(Exception):
    """Fallo esperado que se informa sin perder las iteraciones ya realizadas."""


def _finite(value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise NumericalFailure("non_finite")
    return value


def _evaluate(func: ScalarFunction, value: float) -> float:
    try:
        return _finite(func(value))
    except OverflowError as exc:
        raise NumericalFailure("overflow") from exc
    except (ValueError, TypeError, ZeroDivisionError) as exc:
        raise NumericalFailure("domain_error") from exc


def _candidate(value: float) -> float:
    value = _finite(value)
    if abs(value) > DIVERGENCE_LIMIT:
        raise NumericalFailure("divergence")
    return value


def approximate_error(current: float, previous: float) -> float | None:
    """Ea en porcentaje; None cuando el denominador es cero."""
    if current == 0:
        return None
    return abs((current - previous) / current) * 100


def _validate(tolerance: float, max_iterations: int) -> None:
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("La tolerancia debe ser finita y mayor que cero.")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, Integral) or max_iterations < 1:
        raise ValueError("El máximo de iteraciones debe ser un entero positivo.")


def _stop(current, previous, residual, error, tolerance, history):
    # El estancamiento precede a Ea: un paso redondeado a cero no prueba una raíz.
    if abs(residual) <= RESIDUAL_THRESHOLD:
        return "residual"
    if current == previous:
        return "stagnation"
    if len(history) >= 2 and current == history[-2]:
        return "cycle"
    if error is not None and error <= tolerance:
        return "tolerance"
    return None


def _finish(rows, columns, root, residual, error, reason, initials, tolerance, maximum):
    result = MethodResult(root, residual, error, len(rows),
                          reason in ("residual", "tolerance"), reason,
                          tuple(initials), tolerance, int(maximum))
    return result, pd.DataFrame(rows, columns=columns)


FIXED_COLUMNS = ["iteration", "previous", "current", "f_previous", "residual", "error"]
NEWTON_COLUMNS = ["iteration", "previous", "f_previous", "derivative", "current", "residual", "error"]
SECANT_COLUMNS = ["iteration", "previous", "current", "f_previous", "f_current", "denominator", "next", "residual", "error"]


def fixed_point(g, residual_func, x0, tolerance=0.01, max_iterations=50):
    _validate(tolerance, max_iterations)
    rows, history = [], []
    root = residual = error = None
    reason = "max_iterations"
    try:
        previous = _finite(x0)
        residual = _evaluate(residual_func, previous)
        root = previous
        history.append(previous)
        if abs(residual) <= RESIDUAL_THRESHOLD:
            reason = "residual"
        else:
            for iteration in range(1, max_iterations + 1):
                current = _candidate(_evaluate(g, previous))
                new_residual = _evaluate(residual_func, current)
                error = None if iteration == 1 else approximate_error(current, previous)
                rows.append(dict(iteration=iteration, previous=previous, current=current,
                                 f_previous=residual, residual=new_residual, error=error))
                root, residual = current, new_residual
                stop = _stop(current, previous, residual, error, tolerance, history)
                if stop:
                    reason = stop
                    break
                history.append(current)
                previous = current
    except NumericalFailure as exc:
        reason = str(exc)
    return _finish(rows, FIXED_COLUMNS, root, residual, error, reason, (x0,), tolerance, max_iterations)


def newton_raphson(func, derivative, x0, tolerance=0.01, max_iterations=50):
    _validate(tolerance, max_iterations)
    rows, history = [], []
    root = residual = error = None
    reason = "max_iterations"
    try:
        previous = _finite(x0)
        residual = _evaluate(func, previous)
        root = previous
        history.append(previous)
        if abs(residual) <= RESIDUAL_THRESHOLD:
            reason = "residual"
        else:
            for iteration in range(1, max_iterations + 1):
                slope = _evaluate(derivative, previous)
                if abs(slope) <= DERIVATIVE_THRESHOLD:
                    raise NumericalFailure("small_derivative")
                current = _candidate(previous - residual / slope)
                new_residual = _evaluate(func, current)
                error = None if iteration == 1 else approximate_error(current, previous)
                rows.append(dict(iteration=iteration, previous=previous, f_previous=residual,
                                 derivative=slope, current=current, residual=new_residual, error=error))
                root, residual = current, new_residual
                stop = _stop(current, previous, residual, error, tolerance, history)
                if stop:
                    reason = stop
                    break
                history.append(current)
                previous = current
    except NumericalFailure as exc:
        reason = str(exc)
    return _finish(rows, NEWTON_COLUMNS, root, residual, error, reason, (x0,), tolerance, max_iterations)


def secant(func, x0, x1, tolerance=0.01, max_iterations=50):
    _validate(tolerance, max_iterations)
    rows, history = [], []
    root = residual = error = None
    reason = "max_iterations"
    try:
        previous, current = _finite(x0), _finite(x1)
        f_previous, f_current = _evaluate(func, previous), _evaluate(func, current)
        root, residual = current, f_current
        history.extend([previous, current])
        if abs(f_current) <= RESIDUAL_THRESHOLD:
            reason = "residual"
        elif abs(f_previous) <= RESIDUAL_THRESHOLD:
            root, residual, reason = previous, f_previous, "residual"
        else:
            for iteration in range(1, max_iterations + 1):
                denominator = _finite(f_current - f_previous)
                if abs(denominator) <= DENOMINATOR_THRESHOLD:
                    raise NumericalFailure("small_denominator")
                following = _candidate(current - f_current * (current - previous) / denominator)
                new_residual = _evaluate(func, following)
                error = None if iteration == 1 else approximate_error(following, current)
                rows.append(dict(iteration=iteration, previous=previous, current=current,
                                 f_previous=f_previous, f_current=f_current, denominator=denominator,
                                 next=following, residual=new_residual, error=error))
                root, residual = following, new_residual
                stop = _stop(following, current, residual, error, tolerance, history)
                if stop:
                    reason = stop
                    break
                history.append(following)
                previous, current = current, following
                f_previous, f_current = f_current, new_residual
    except NumericalFailure as exc:
        reason = str(exc)
    return _finish(rows, SECANT_COLUMNS, root, residual, error, reason, (x0, x1), tolerance, max_iterations)
