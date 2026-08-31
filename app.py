"""Entrada ASGI para Vercel y lanzador local de NUMÉRICA.

Vercel detecta la variable global ``app`` y la sirve como aplicación ASGI.
La interfaz permanece en ``streamlit_app.py`` para que importar este módulo no
ejecute comandos de Streamlit durante la detección del punto de entrada.

Uso local recomendado: python app.py
Alternativa: streamlit run streamlit_app.py
"""

from pathlib import Path

import streamlit as st


STREAMLIT_SCRIPT = Path(__file__).resolve().with_name("streamlit_app.py")

# Contrato de despliegue: Vercel busca una variable global llamada ``app`` que
# implemente ASGI o WSGI. st.App proporciona la interfaz ASGI de Streamlit.
app = st.App(STREAMLIT_SCRIPT)


if __name__ == "__main__":
    app.run()
