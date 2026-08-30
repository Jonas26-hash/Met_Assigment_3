"""Gráficas Plotly creadas a partir de los datos calculados, sin resolver raíces."""

import math

import numpy as np
import plotly.graph_objects as go

from problems import temperature_g

GREEN = "#137c66"
BLUE = "#4286b5"
AMBER = "#c78a36"


def _style(fig, x_title, y_title, height=360):
    fig.update_layout(template="plotly_white", height=height,
                      margin=dict(l=20, r=24, t=40, b=24),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Arial, sans-serif", size=12, color="#627581"),
                      xaxis_title=x_title, yaxis_title=y_title,
                      legend=dict(orientation="h", y=-0.22, x=0),
                      hovermode="x unified")
    fig.update_xaxes(gridcolor="#edf1f3", zerolinecolor="#cbd5dc")
    fig.update_yaxes(gridcolor="#edf1f3", zerolinecolor="#cbd5dc")
    return fig


def convergence_chart(frame, tolerance=0.01, logarithmic=False):
    valid = frame.loc[frame["error"].notna()].copy()
    valid = valid.loc[np.isfinite(valid["error"].astype(float))]
    if logarithmic:
        valid = valid.loc[valid["error"] > 0]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=valid["iteration"].tolist(), y=valid["error"].tolist(),
                            mode="lines+markers", name="Error aproximado (%)",
                            line=dict(color=GREEN, width=3), marker=dict(size=8),
                            hovertemplate="Iteración %{x}<br>Ea: %{y:.10g} %<extra></extra>"))
    # Siempre visible, incluso cuando no hay puntos válidos para graficar.
    fig.add_shape(type="line", xref="paper", x0=0, x1=1, yref="y", y0=tolerance, y1=tolerance,
                  line=dict(color=AMBER, width=2, dash="dash"))
    fig.add_annotation(xref="paper", x=1, yref="y",
                       y=math.log10(tolerance) if logarithmic else tolerance, yshift=14,
                       text=f"Tolerancia: {tolerance:g} %", showarrow=False, font=dict(color=AMBER))
    _style(fig, "Iteración", "Error aproximado (%)", 395)
    fig.update_xaxes(dtick=1)
    fig.update_yaxes(type="log" if logarithmic else "linear")
    if not logarithmic:
        fig.update_yaxes(rangemode="tozero")
    if valid.empty:
        fig.add_annotation(xref="paper", yref="paper", x=0.5, y=0.5,
                           text="Aún no hay errores definidos para graficar.", showarrow=False)
    return fig


def _sample(func, xs):
    values = []
    for x in xs:
        try:
            y = func(float(x))
            values.append(y if math.isfinite(y) else None)
        except (OverflowError, ValueError):
            values.append(None)
    return values


def function_chart(problem, result, intersection=False):
    lower, upper = problem.domain
    # Amplía para raíces negativas válidas, no para excursiones numéricas enormes.
    if result.root is not None and abs(result.root) < 100:
        lower = min(lower, result.root - 0.5)
        upper = max(upper, result.root + 0.5)
    xs = np.linspace(lower, upper, 360).tolist()
    fig = go.Figure()
    if intersection and problem.key == "fixed":
        fig.add_trace(go.Scatter(x=xs, y=xs, mode="lines", name="y = T", line=dict(color=BLUE, width=2)))
        fig.add_trace(go.Scatter(x=xs, y=_sample(temperature_g, xs), mode="lines", name="y = g(T)",
                                line=dict(color=GREEN, width=3)))
    else:
        fig.add_trace(go.Scatter(x=xs, y=_sample(problem.function, xs), mode="lines", name=f"f({problem.variable})",
                                line=dict(color=GREEN, width=3)))
        fig.add_hline(y=0, line_color="#9eb1bb", line_dash="dash")
    if result.root is not None and result.residual is not None and lower <= result.root <= upper:
        y = result.root if intersection else result.residual
        fig.add_trace(go.Scatter(x=[result.root], y=[y], mode="markers",
                                name="Raíz aproximada" if result.converged else "Última aproximación",
                                marker=dict(color=AMBER, size=11, line=dict(color="white", width=2)),
                                hovertemplate="x: %{x:.10g}<br>y: %{y:.10g}<extra></extra>"))
    label = f"{problem.variable} ({problem.unit})" if problem.unit else "x · carga normalizada"
    return _style(fig, label, "y" if intersection else f"f({problem.variable})")
