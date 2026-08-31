"""Interfaz de NUMÉRICA · Sesión 03.

Ejecutar directamente con ``streamlit run streamlit_app.py`` o usar el
lanzador ASGI ``python app.py``.
"""

from pathlib import Path

import streamlit as st

from charts import convergence_chart, function_chart
from methods import fixed_point, newton_raphson, secant
from presentation import (comparison_table, csv_bytes, display_table, interpretation,
                          iteration_table, latex_number, local_convergence, manual_steps,
                          number, result_summary, summary_cards)
from problems import (PROBLEMS, exploration, storage_derivative, storage_function,
                      temperature_g, temperature_residual)


def solve(problem, initials, tolerance, maximum):
    if problem.key == "fixed":
        return fixed_point(temperature_g, temperature_residual, initials[0], tolerance, maximum)
    if problem.key == "newton":
        return newton_raphson(storage_function, storage_derivative, initials[0], tolerance, maximum)
    return secant(problem.function, initials[0], initials[1], tolerance, maximum)


def sidebar():
    with st.sidebar:
        st.markdown('<div class="brand"><div class="brand-mark">n</div><div><b>NUMÉRICA</b>'
                    '<small>Laboratorio de métodos numéricos</small></div></div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-kicker">EXPLORA LA SESIÓN 03</div>', unsafe_allow_html=True)
        key = st.selectbox("Selecciona el problema", list(PROBLEMS),
                           format_func=lambda value: PROBLEMS[value].label, key="problem")
        problem = PROBLEMS[key]
        st.caption(f"PROBLEMA {problem.number} DE 03 · MÉTODO ABIERTO")
        st.divider()
        st.markdown("#### Parámetros de cálculo")
        initials = []
        for i, default in enumerate(problem.defaults):
            initials.append(st.number_input(f"{problem.variable}{i} · valor inicial", value=default,
                                            format="%.10g", key=f"initial_{key}_{i}"))
        if key == "fixed":
            st.caption("La guía indica T₀ = 20 °C. Puedes explorar otro inicio.")
        elif key == "newton":
            st.caption("Sugerido: t₀ = 3. La exploración se muestra en Problema.")
        else:
            st.caption("Sugeridos: x₀ = 0.5, x₁ = 1. No se exige cambio de signo.")
        tolerance = st.number_input("Tolerancia (%)", min_value=0.00000001, max_value=100.0,
                                    value=0.01, step=0.01, format="%.8g", key="tolerance")
        maximum = st.number_input("Máximo de iteraciones", min_value=1, max_value=1000,
                                  value=50, step=1, key="maximum")
        execute = st.button("▶ Ejecutar método", type="primary", width="stretch", key="execute")
        st.divider()
        decimals = st.select_slider("Decimales visibles", options=[4, 6, 8, 10], value=6, key="decimals")
        st.caption("Solo cambia la presentación. Los cálculos y el CSV conservan la precisión completa.")
        st.markdown('<div class="sidebar-note"><b>Aprende con cada iteración</b><br>'
                    'Explora el modelo, sigue el procedimiento y comprueba la convergencia.</div>', unsafe_allow_html=True)
    return problem, tuple(initials), tolerance, int(maximum), decimals, execute


def problem_tab(problem, result, decimals):
    left, right = st.columns([1.08, 1], gap="large")
    with left:
        with st.container(border=True):
            st.markdown(f"### {problem.title}")
            st.write(problem.context)
            st.markdown("**Modelo matemático**")
            st.latex(problem.model_latex)
            if problem.key == "fixed":
                st.latex(r"g(T)=18+8e^{-0.15T},\qquad f(T)=T-18-8e^{-0.15T}")
                st.write("Buscamos un punto fijo de g: la temperatura se mantiene al aplicar el modelo. "
                         "Verificamos la solución con f(T*) ≈ 0.")
                st.latex(r"g'(T)=-1.2e^{-0.15T}")
            elif problem.key == "newton":
                st.latex(r"f'(t)=3t^2-7")
                st.write("Buscamos la raíz positiva. Cada tangente genera una nueva aproximación al tiempo de respuesta.")
            else:
                st.write("Buscamos una raíz en el dominio de carga no negativa. Dos puntos de la función "
                         "definen la recta secante usada para obtener la siguiente aproximación.")
            st.markdown("**Regla de actualización**")
            st.latex(problem.iteration_latex)
    with right:
        with st.container(border=True):
            st.markdown("### Una mirada al modelo")
            st.caption("Intersección de y = T e y = g(T)" if problem.key == "fixed" else "La raíz se encuentra donde f cruza el eje horizontal.")
            st.plotly_chart(function_chart(problem, result, intersection=problem.key == "fixed"),
                            width="stretch", config={"displayModeBar": False}, key="model_chart")
            st.caption("Gráfica educativa. La gráfica requerida de error está en la pestaña Convergencia.")
    with st.container(border=True):
        st.markdown("### ¿Por qué estos valores iniciales?")
        if problem.key == "fixed":
            st.write("La guía proporciona T₀ = 20 °C. La condición de convergencia se analiza con "
                     "|g′(T*)| alrededor de la aproximación obtenida, sin afirmar convergencia global.")
            st.caption("El valor indicado por la guía es una condición inicial, no la solución del modelo.")
        else:
            text, table = st.columns([1.25, 1], gap="large")
            with text:
                if problem.key == "newton":
                    st.write("La guía no fija t₀. La exploración da f(2) = −11 y f(3) = 1: "
                             "por continuidad hay una raíz positiva entre 2 y 3. Por eso sugerimos t₀ = 3.")
                    st.write("Además, f′(3) = 20 ≠ 0. Se evita el punto crítico positivo "
                             "t = √(7/3), donde Newton no puede dividir por la derivada.")
                    st.caption("Puedes elegir cualquier inicio finito; algunos pueden conducir a raíces negativas o fallar.")
                else:
                    st.write("La exploración sitúa una raíz positiva entre 0.5 y 1. "
                             "Se sugieren estos dos valores por su proximidad y porque sus imágenes son distintas.")
                    st.write("La Secante es un método abierto: el cambio de signo ayuda aquí a localizar la raíz, "
                             "pero no es requisito del algoritmo ni se mantiene un intervalo que la encierre.")
                st.caption("La tabla muestra la exploración del modelo, no iteraciones del método.")
            with table:
                st.dataframe(display_table(exploration(problem), decimals), hide_index=True, width="stretch")


def procedure_tab(problem, result, frame, decimals):
    st.markdown("### Del modelo a la siguiente aproximación")
    st.latex(problem.iteration_latex)
    st.latex(r"E_a = \left|\frac{x_i-x_{i-1}}{x_i}\right|\times100\%")
    st.info("Convención de la sesión: la primera actualización muestra Ea = —. Desde la segunda, "
            "se comparan la nueva aproximación y su predecesora. Si la nueva vale cero, Ea queda "
            "indefinido y se revisa el residuo. Los números visibles se formatean; el algoritmo no redondea.")
    st.markdown("#### Primeras 3 iteraciones reales")
    if frame.empty:
        st.info("No se completó ninguna actualización. " + result.message)
    for iteration, formulas in manual_steps(frame, problem.key, decimals):
        with st.container(border=True):
            st.markdown(f"**Iteración {iteration:02d}**")
            for formula in formulas:
                st.latex(formula)
    if 0 < len(frame) < 3:
        st.caption("Se muestran todas las iteraciones disponibles: el algoritmo se detuvo antes de la tercera.")
    with st.expander("Criterios de parada y protecciones", expanded=True):
        st.markdown(f"""1. **Residuo:** se detiene si |f(x)| ≤ 10⁻¹², incluso en un valor inicial.
2. **Estancamiento o ciclo:** si la aproximación se repite sin residuo pequeño, no se acepta como convergencia.
3. **Tolerancia:** Ea ≤ {result.tolerance:g} % cuando Ea está definido.
4. **Máximo:** hasta {result.max_iterations} actualizaciones.

Antes de dividir, Newton exige |f′(t)| > 10⁻¹² y Secante exige |f(xᵢ) − f(xᵢ₋₁)| > 10⁻¹².
NaN, infinito, overflow y valores fuera del límite de seguridad |x| ≤ 10¹⁰⁰ detienen la ejecución.
El límite de seguridad es una protección numérica, no una demostración de divergencia.""")


def iterations_tab(problem, result, frame, decimals):
    st.markdown("### El recorrido completo")
    st.caption(f"{len(frame)} actualizaciones · Todas las filas provienen del algoritmo ejecutado.")
    if problem.key == "secant":
        st.info("En la fila k, i = k: se parte de x₍ᵢ₋₁₎ y xᵢ para calcular x₍ᵢ₊₁₎. "
                "Ea compara x₍ᵢ₊₁₎ con xᵢ; en la primera fila se muestra —.")
    else:
        st.info("En la fila k, i = k − 1: el valor con subíndice i es el anterior y el de i + 1 es el nuevo. "
                "El residuo final corresponde al nuevo valor. En la primera fila Ea = —.")
    st.dataframe(display_table(iteration_table(frame, problem.key), decimals), hide_index=True,
                 width="stretch", height=min(600, max(150, 38 * (len(frame) + 1))))
    st.download_button("⬇ Descargar tabla CSV", data=csv_bytes(frame, problem.key),
                       file_name=f"numerica_{problem.key}_iteraciones.csv", mime="text/csv", key="csv")
    st.caption("CSV con 17 cifras significativas, sin redondeo de presentación. Los errores indefinidos se exportan vacíos.")
    st.markdown("#### 📋 Copiar resumen del resultado")
    st.caption("Usa el botón de copiar en la esquina superior derecha del bloque.")
    st.code(result_summary(problem, result, decimals), language=None, wrap_lines=True)


def convergence_tab(problem, result, frame, decimals):
    st.markdown("### ¿Cómo disminuye el error?")
    st.caption("Error relativo aproximado (%) frente a iteración · La línea discontinua marca la tolerancia de esta ejecución.")
    main, side = st.columns([2.2, 1], gap="large")
    with main:
        with st.container(border=True):
            logarithmic = st.toggle("Escala logarítmica", value=False, key="log_scale")
            st.plotly_chart(convergence_chart(frame, result.tolerance, logarithmic), width="stretch",
                            config={"displaylogo": False}, key="convergence_chart")
            st.caption("Los errores indefinidos no se grafican. " +
                       ("Los errores cero tampoco aparecen en escala logarítmica; se conservan en la tabla." if logarithmic else
                        "La escala lineal conserva también los errores cero."))
    with side:
        st.markdown("#### Registro del error")
        errors = frame[["iteration", "error"]].rename(columns={"iteration": "Iteración", "error": "Error (%)"})
        st.dataframe(display_table(errors, decimals), hide_index=True, width="stretch",
                     height=min(475, max(150, 38 * (len(frame) + 1))))
        st.caption("Ea mide el cambio entre aproximaciones, no el error verdadero respecto a la raíz exacta.")
    with st.expander("Ver la función residual f(x) y la aproximación"):
        st.plotly_chart(function_chart(problem, result), width="stretch", key="residual_chart")


def interpretation_tab(problem, result, decimals):
    st.markdown("### Un resultado, en su contexto")
    conclusion = interpretation(problem, result, decimals)
    physical = result.root is not None and (problem.key == "fixed" or result.root > 0)
    if result.converged and physical:
        st.success(conclusion)
    else:
        st.warning(conclusion)
    with st.container(border=True):
        st.markdown("#### Verificación en la función original")
        if result.root is not None and result.residual is not None:
            st.latex(rf"{problem.variable}^* \approx {latex_number(result.root, decimals)}")
            st.latex(rf"f({problem.variable}^*) \approx {latex_number(result.residual, decimals)}"
                     rf",\qquad |f({problem.variable}^*)| \approx {latex_number(abs(result.residual), decimals)}")
        else:
            st.write("No hay una aproximación evaluable para verificar.")
        st.info("El residuo |f(x*)| no es lo mismo que el error aproximado porcentual. "
                "Un paso pequeño no garantiza por sí solo un residuo pequeño; revisa ambos indicadores.")
        st.write("**Criterio que detuvo esta ejecución:** " + result.message)
    with st.container(border=True):
        st.markdown("#### Condición local de convergencia")
        if problem.key == "fixed":
            st.latex(r"g'(T)=-1.2e^{-0.15T}")
            value = local_convergence(result.root)
            st.metric("|g′(T*)|", number(value, decimals))
            if value is None:
                st.warning("No se pudo evaluar la condición local.")
            elif value < 1:
                st.success("✅ La iteración satisface localmente la condición |g′(T*)| < 1.")
            else:
                st.warning("⚠️ No se satisface la condición local de convergencia.")
            st.caption("Se evalúa en la aproximación disponible. Si la ejecución falló, no confirma una raíz. "
                       "El análisis local no demuestra convergencia global para cualquier temperatura inicial.")
        elif problem.key == "newton":
            st.write("Cerca de una raíz simple, con f suficientemente regular y f′(t*) ≠ 0, Newton "
                     "presenta convergencia cuadrática. Una mala elección inicial puede conducir a otra raíz o fallar.")
            st.latex(r"f'(t)=3t^2-7")
        else:
            st.write("Cerca de una raíz simple y con suficiente regularidad, Secante tiene convergencia "
                     "superlineal de orden aproximado 1.618. Necesita imágenes distintas y dos valores iniciales adecuados; "
                     "no ofrece la garantía de encierro de un método cerrado.")


def main():
    st.set_page_config(page_title="Métodos Numéricos — Métodos Abiertos", page_icon="∿", layout="wide")
    st.markdown(f"<style>{Path(__file__).with_name('styles.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
    problem, initials, tolerance, maximum, decimals, execute = sidebar()
    signature = (initials, tolerance, maximum)
    runs = st.session_state.setdefault("runs", {})
    if execute or problem.key not in runs:
        result, frame = solve(problem, initials, tolerance, maximum)
        runs[problem.key] = (signature, result, frame)
    saved_signature, result, frame = runs[problem.key]
    st.markdown('<div class="eyebrow">MÉTODOS NUMÉRICOS <span>/</span> SESIÓN 03 <span>/</span> LABORATORIO INTERACTIVO</div>', unsafe_allow_html=True)
    st.title("Métodos Numéricos — Métodos Abiertos")
    st.markdown('<p class="subtitle">Punto Fijo · Newton-Raphson · Secante</p>', unsafe_allow_html=True)
    st.markdown(f'<div class="context-bar"><span class="context-dot"></span><b>Problema {problem.number}</b>'
                f'<span>{problem.title}</span><span>Del modelo a la solución, paso a paso</span></div>', unsafe_allow_html=True)
    if saved_signature != signature:
        st.warning("Hay parámetros modificados sin ejecutar. Las tarjetas, tablas y gráficas conservan la última "
                   "ejecución. Pulsa «▶ Ejecutar método» para aplicar los cambios.")
    st.markdown(summary_cards(problem, result, decimals), unsafe_allow_html=True)
    if result.converged:
        st.success("✅ Convergencia alcanzada · " + result.message)
    else:
        st.warning("⚠️ " + result.message)
    tabs = st.tabs(["📘 Problema", "🧮 Procedimiento", "📊 Iteraciones", "📉 Convergencia", "💡 Interpretación"])
    with tabs[0]:
        problem_tab(problem, result, decimals)
    with tabs[1]:
        procedure_tab(problem, result, frame, decimals)
    with tabs[2]:
        iterations_tab(problem, result, frame, decimals)
    with tabs[3]:
        convergence_tab(problem, result, frame, decimals)
    with tabs[4]:
        interpretation_tab(problem, result, decimals)
    st.divider()
    with st.expander("Punto Fijo vs Newton-Raphson vs Secante"):
        st.markdown("### Tres caminos para aproximar una raíz")
        st.dataframe(comparison_table(), hide_index=True, width="stretch", height=290)
        st.caption("Las velocidades indicadas requieren condiciones locales. Estos tres ejercicios usan funciones "
                   "diferentes: sus conteos de iteraciones no constituyen una comparación de rendimiento entre métodos.")
    st.markdown('<div class="footer"><span>NUMÉRICA · SESIÓN 03 · MÉTODOS ABIERTOS</span>'
                '<span>Python + Streamlit · Sin solucionadores automáticos</span></div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
