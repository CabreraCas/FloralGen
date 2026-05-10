# FloralGen - Generador de Flores con IA

import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
import io

# %%
# Configuracion de la pagina

st.set_page_config(
    page_title="FloralGen",
    page_icon="🌸",
    layout="centered"
)

# %%
# Estilos

st.markdown("""
    <style>
        .titulo { text-align: center; font-size: 2.5em; font-weight: bold; color: #4B0082; }
        .subtitulo { text-align: center; font-size: 1.1em; color: #666; margin-bottom: 30px; }
        .descripcion { background-color: #f9f0ff; border-left: 4px solid #9B59B6;
                       padding: 12px 16px; border-radius: 6px; margin-bottom: 20px; }
    </style>
""", unsafe_allow_html=True)

# %%
# Encabezado

st.markdown('<div class="titulo">🌸 FloralGen</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitulo">Generador de flores mediante Redes Generativas Adversariales</div>', unsafe_allow_html=True)

# %%
# Selector de modelo

MODELOS = {
    "Epoch 50  — Mejor paleta (cálida)":   "modelos/floralgen_modelo_epoch_0050.h5",
    "Epoch 150 — Mejor forma (bordes)":    "modelos/floralgen_modelo_epoch_0150.h5",
    "Epoch 400 — Modelo final convergido": "modelos/floralgen_modelo_epoch_0400.h5",
}

seleccion = st.selectbox("Seleccioná el modelo:", list(MODELOS.keys()))
ruta_modelo = MODELOS[seleccion]

# Descripcion del modelo seleccionado
descripciones = {
    "Epoch 50  — Mejor paleta (cálida)":
        "🎨 Entrenado con 50 epochs. Genera flores con paleta cálida — naranjas, amarillos y rojos vibrantes. "
        "Las formas son más simples pero los colores son los más ricos del proceso.",
    "Epoch 150 — Mejor forma (bordes)":
        "✏️ Entrenado con 150 epochs. Produce las flores con bordes más definidos y estructura más compleja. "
        "La paleta migró hacia azules y verdes.",
    "Epoch 400 — Modelo final convergido":
        "🔵 Entrenado con 400 epochs. Modelo completamente estabilizado. Genera flores consistentes "
        "en paleta azul/violeta. A partir de epoch 450 se detectó sobreentrenamiento.",
}

st.markdown(f'<div class="descripcion">{descripciones[seleccion]}</div>', unsafe_allow_html=True)

# %%
# Carga del modelo con cache

@st.cache_resource
def cargar_modelo(ruta):
    return load_model(ruta, compile=False)

with st.spinner("Cargando modelo..."):
    generador = cargar_modelo(ruta_modelo)

# %%
# Generacion de imagen

LATENT_DIM = 128

def generar_flor(generador, latent_dim=LATENT_DIM):
    ruido = np.random.normal(0, 1, (1, latent_dim))
    imagen = generador(ruido, training=False).numpy()
    imagen = (imagen[0] * 127.5 + 127.5).astype(np.uint8)
    return Image.fromarray(imagen)

# %%
# Interfaz de generacion

st.divider()

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    generar = st.button("🌸 Generar flor", use_container_width=True)

if generar:
    with st.spinner("Generando..."):
        imagen = generar_flor(generador)

    st.image(imagen, caption=f"Flor generada — {seleccion.split('—')[0].strip()}", use_column_width=False, width=400)

    # Boton de descarga
    buf = io.BytesIO()
    imagen.save(buf, format="PNG")
    buf.seek(0)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.download_button(
            label="⬇️ Descargar imagen",
            data=buf,
            file_name=f"floralgen_{seleccion.split()[1]}.png",
            mime="image/png",
            use_container_width=True
        )

# %%
# Footer

st.divider()
st.markdown("""
    <div style='text-align: center; color: #999; font-size: 0.85em;'>
        FloralGen — Proyecto GAN — Unidad 4: IA Generativa
    </div>
""", unsafe_allow_html=True)
