# NUMÉRICA · Sesión 03

Aplicación educativa de **Métodos Numéricos — Métodos Abiertos**, construida con
Python 3.11+, Streamlit, pandas, NumPy y Plotly. Proyecto independiente del
laboratorio de Bisección y Falsa Posición; conserva su identidad visual.

## Inicio rápido

Desde la carpeta del proyecto:

```sh
python -m venv .venv
```

En Windows (CMD):

```bat
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

En PowerShell, sin necesidad de activar el entorno:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

En macOS/Linux:

```sh
source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

`python app.py` inicia el lanzador ASGI que también utiliza Vercel. Si prefieres
el CLI tradicional de Streamlit, usa `streamlit run streamlit_app.py`.

Abre la dirección que indique Streamlit (normalmente `http://localhost:8501`).
Si el puerto está ocupado, añade `--server.port 8503`.
En Windows también puedes usar **iniciar.bat** una vez instalado el entorno.
Si `python` no se reconoce al crearlo, instala Python 3.11+ o usa su ruta completa;
el lanzador `py -3` también sirve si tienes Python registrado en Windows.

## Los tres problemas

| Método | Modelo | Inicio predeterminado | Significado de la raíz |
|---|---|---|---|
| Punto Fijo | T = 18 + 8 exp(−0.15 T) | T₀ = 20 | Temperatura de equilibrio, °C |
| Newton-Raphson | f(t) = t³ − 7t − 5 | t₀ = 3 | Tiempo de respuesta positivo, ms |
| Secante | f(x) = exp(−x) − x² + 0.2 | x₀ = 0.5; x₁ = 1 | Nivel de carga normalizado, sin unidades |

Newton usa f′(t) = 3t² − 7. La exploración en t = 0, 1, 2, 3, 4
justifica el inicio t₀ = 3: f(2) = −11, f(3) = 1 y f′(3) = 20.
Secante muestra x = 0, 0.5, 1, 1.5, 2. Los puntos 0.5 y 1 están próximos
a una raíz positiva y tienen imágenes distintas. **Secante no exige cambio de signo.**

Punto Fijo verifica el residuo f(T) = T − g(T) y muestra
g′(T) = −1.2 exp(−0.15 T). El valor |g′(T*)| < 1 es una condición local;
la app no afirma convergencia global ni que la temperatura sea segura o ideal.
Una raíz negativa de Newton o Secante se informa como solución matemática que
no responde al contexto físico solicitado.

## Uso del laboratorio

1. Selecciona el problema en la barra lateral.
2. Ajusta los valores iniciales, la tolerancia y el máximo de iteraciones.
3. Pulsa **▶ Ejecutar método**. Al visitar un problema por primera vez se ejecuta
   con los parámetros visibles; después, los cambios requieren pulsar el botón.
4. Recorre **Problema**, **Procedimiento**, **Iteraciones**, **Convergencia** e
   **Interpretación**. El procedimiento desarrolla las primeras tres actualizaciones
   reales (o todas las disponibles si se detuvo antes).
5. Descarga el CSV o copia el resumen usando el botón del bloque de código.

Las tarjetas y las gráficas permanecen vinculadas a la última ejecución.
Un aviso señala los parámetros modificados pendientes de ejecutar. El selector de
4, 6, 8 o 10 decimales cambia únicamente la presentación; nunca recalcula ni redondea
la trayectoria numérica. Los valores muy pequeños se muestran en notación científica
para no presentar un residuo distinto de cero como cero exacto.

## Algoritmos y convenciones

**No se usa SciPy, `scipy.optimize`, `root`, `fsolve`, `numpy.roots` ni ningún
solucionador automático.** Los tres métodos se implementan directamente en `methods.py`:

```python
fixed_point(g, residual_func, x0, tolerance=0.01, max_iterations=50)
newton_raphson(func, derivative, x0, tolerance=0.01, max_iterations=50)
secant(func, x0, x1, tolerance=0.01, max_iterations=50)
```

Cada función devuelve `(MethodResult, pandas.DataFrame)`. `MethodResult` incluye
`root`, `residual` (con signo), `error` (en %), `iterations`, `converged`, `reason`,
`initial_values`, `tolerance` y `max_iterations`; `message` traduce la causa de parada.
Cuando una evaluación falla, se conserva la última aproximación evaluada y las filas
completas. Si no hubo ninguna evaluación válida, la raíz y el residuo son `None`.

### Error y primera fila

Ea = |(x_actual − x_anterior) / x_actual| × 100.

Para resolver la discrepancia de la consigna (regla general frente a ejemplos de
Newton/Secante), **se adopta la regla general: la primera actualización tiene
Ea = `None` y se muestra «—» en los tres métodos**. Desde la segunda fila se compara
siempre el valor nuevo con su predecesor. El primer error no se usa para detener por
tolerancia ni se grafica. Si el nuevo valor es cero, Ea también queda indefinido;
se revisa el residuo y se continúa si corresponde.

En Punto Fijo y Newton, la fila k corresponde a i = k − 1: la primera parte
de T₀/t₀ y produce T₁/t₁. La tabla de Punto Fijo incluye Tᵢ, g(Tᵢ) = Tᵢ₊₁,
f(Tᵢ) y f(Tᵢ₊₁); no mezcla el residuo anterior con el nuevo.
En Secante, la fila k corresponde a i = k: la primera parte de x₀ y x₁
y produce x₂. Se muestran ambas imágenes, su diferencia, el nuevo valor y su residuo.
El contador incluye solo actualizaciones completadas, no los valores iniciales.
Si un inicio ya satisface el residuo, hay cero iteraciones y una tabla vacía con cabeceras.

### Parada y validaciones

- **Residuo:** |f(x)| ≤ 10⁻¹², incluida la revisión inicial.
- **Estancamiento:** el nuevo valor repite el anterior sin residuo pequeño;
  se informa antes de aceptar Ea = 0. También se detectan ciclos exactos de período dos.
- **Tolerancia:** Ea ≤ **0.01 %** por defecto, cuando está definido.
- **Máximo:** **50 iteraciones** por defecto. La UI permite entre 1 y 1000;
  la API acepta un entero positivo.
- Newton exige |f′(x)| > 10⁻¹² y Secante exige |f(xᵢ) − f(xᵢ₋₁)| > 10⁻¹².
- NaN, infinito, errores de dominio y overflow detienen el método con una causa explícita.
- Se aplica un límite de seguridad |x_nuevo| ≤ 10¹⁰⁰ para evitar excursiones extremas.
  Es una protección de cálculo, **no una prueba matemática de divergencia**.
- Una configuración inválida de tolerancia/máximo genera `ValueError` en la API.

El residuo **no es** el error aproximado porcentual ni el error verdadero.
Al detenerse por tolerancia, el residuo puede ser mayor que 10⁻¹²; la app lo muestra
sin atribuirle un criterio de parada que no se cumplió.

## Gráficas y exportación

La gráfica principal requerida es **Error aproximado (%) vs Iteración**, en Plotly,
con una línea horizontal en **0.01 %** por defecto. La línea cambia con la tolerancia
de la ejecución almacenada. Los errores `None` no se grafican. La escala lineal incluye
ceros; la logarítmica opcional los omite y lo advierte, conservándolos en la tabla.

También se muestra f(x) con la aproximación marcada. En Punto Fijo se presenta
la intersección de y = T e y = g(T). Las curvas son muestras del modelo; no se
utilizan para resolver automáticamente las raíces.

El CSV usa UTF-8 con BOM y **17 cifras significativas** para reconstruir los `float64`
sin pérdida; los errores indefinidos se exportan vacíos. La tabla visual es una copia
formateada, nunca la fuente de los cálculos ni de la exportación.

La comparación final es conceptual. No se compara el rendimiento de los métodos
mediante sus conteos aquí, porque los ejercicios tienen funciones diferentes.

## Despliegue en Vercel

El proyecto está preparado para el runtime Python de Vercel:

- `app.py` exporta una variable global `app` compatible con ASGI mediante
  `st.App(STREAMLIT_SCRIPT)`.
- `streamlit_app.py` contiene la interfaz y no se ejecuta al importar el
  punto de entrada.
- `.python-version` fija Python 3.12.
- `requirements.txt` fija Streamlit 1.62.0, versión que incorpora `st.App`.
- `.vercelignore` excluye el entorno virtual, cachés, secretos y pruebas del
  paquete de la función.
- `vercel.json` activa Fluid Compute, necesario para las conexiones WebSocket
  que mantienen interactivas las sesiones de Streamlit.

Para desplegar desde GitHub:

1. Importa `Jonas26-hash/Met_Assigment_3` en Vercel.
2. Mantén **Root Directory** en la raíz del repositorio.
3. No establezcas Build Command, Output Directory ni Framework Preset manuales;
   Vercel detectará `app.py` como función Python.
4. Pulsa **Redeploy** después de recibir el commit con este arreglo.

La [documentación del runtime Python de Vercel](https://vercel.com/docs/functions/runtimes/python)
indica que una entrada ASGI debe exportar una variable `app`. `st.App` es la
[entrada ASGI de Streamlit](https://docs.streamlit.io/develop/api-reference/server/st.app).
Esta API sigue marcada como experimental, por lo que la versión está fijada.

También puedes ejecutar el mismo contrato localmente:

```powershell
.\.venv\Scripts\python.exe app.py
```

## Estructura

```text
App_tarea_3/
├── app.py                  # Entrada ASGI para Vercel y lanzador local
├── streamlit_app.py        # Interfaz Streamlit y coordinación de ejecuciones
├── methods.py              # Algoritmos, resultados y protecciones numéricas
├── problems.py             # Modelos, derivadas y exploración inicial
├── presentation.py         # Tablas, pasos, interpretación, CSV y resumen
├── charts.py               # Gráficas Plotly
├── styles.css              # Identidad visual NUMÉRICA y adaptación móvil
├── .streamlit/config.toml  # Tema claro y configuración local
├── .python-version         # Runtime Python 3.12 para Vercel
├── .vercelignore           # Exclusiones del paquete serverless
├── vercel.json              # Fluid Compute para sesiones WebSocket
├── requirements.txt
├── requirements-dev.txt
├── iniciar.bat
└── tests/
    ├── test_methods.py
    ├── test_problems.py
    └── test_app.py
```

## Pruebas y resultados verificados

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pip check
```

Pruebas de fórmulas fila por fila, actualización de pares, errores consecutivos,
derivadas, residuo, condiciones locales, NaN/infinito, overflow, estancamiento,
ciclos, división por cero, límite de iteraciones, CSV sin pérdida y gráficas.
La interfaz se prueba mediante [AppTest de Streamlit](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest):
selección de problemas, ejecución, precisión visual, parámetros pendientes,
casos de fallo, fórmulas, tablas y controles de exportación.

Ejecución con tolerancia 0.01 % y máximo 50 (sin redondeo interno):

| Método | Raíz aproximada | Iteraciones | Ea final (%) | Residuo absoluto | Parada |
|---|---:|---:|---:|---:|---|
| Punto Fijo | 18.498922090945108 °C | 4 | 0.003295549536 | 4.56224289e−5 | Tolerancia |
| Newton-Raphson | 2.9488283581222783 ms | 3 | 0.000021558674 | 3.57047725e−12 | Tolerancia |
| Secante | 0.8045443789459666 | 4 | 0.001771263352 | 1.79508116e−8 | Tolerancia |

Para Punto Fijo, |g′(T*)| ≈ 0.074831470277 < 1.
Los resultados de esta tabla son referencias documentales; la aplicación calcula
los suyos al ejecutar, no los carga de constantes.

Entorno comprobado: Python 3.12.13, Streamlit 1.62.0, pandas 3.0.5,
NumPy 2.5.2, Plotly 6.9.0 y pytest 9.1.1.
