"""
FASE 4 — Visualización e Insights (dashboard interactivo)
==========================================================
Corre con:  streamlit run dashboard/app.py

Tres pestañas:
  1) Dataset (ETL): distribución de imágenes por categoría.
  2) Desempeño del modelo: métricas de la Fase 3 (precision/recall/F1).
  3) Probar una imagen: sube una foto y el modelo lista las prendas.
"""
import os
import sys
import json

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from PIL import Image

# Permite importar el paquete `src` aunque se corra desde /dashboard
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config
from src.dataset import cargar_dataframe
from src.predict import cargar_modelo, listar_prendas

st.set_page_config(
    page_title='Dashboard - Detección de Prendas', 
    layout='wide',
    initial_sidebar_state='expanded'
)
st.markdown("<h1 style='text-align: center; margin-bottom: 0;'>Dashboard de Detección de Prendas</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #64748b; font-size: 1.1rem; margin-top: 5px; margin-bottom: 30px;'>Sistema interactivo de análisis y reconocimiento de imágenes mediante Deep Learning</p>", unsafe_allow_html=True)


# --- Diseño y Estilos Premium (CSS) ---
custom_css = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif !important;
    }

    /* Ocultar elementos por defecto de Streamlit para efecto App */
    header {visibility: hidden;}
    footer {visibility: hidden;}

    /* Fondo global premium */
    .stApp {
        background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%) !important;
    }

    /* Sidebar con diseño limpio */
    section[data-testid="stSidebar"] {
        background-color: rgba(255, 255, 255, 0.8) !important;
        backdrop-filter: blur(12px);
        border-right: 1px solid rgba(0,0,0,0.05);
    }

    /* Tabs (Pestañas) como botones flotantes */
    div[data-testid="stTabs"] button {
        border-radius: 8px !important;
        padding: 10px 24px !important;
        font-weight: 600 !important;
        background-color: transparent !important;
        border: none !important;
        color: #64748b !important;
        transition: all 0.3s ease !important;
    }
    div[data-testid="stTabs"] button:hover {
        background-color: rgba(255, 255, 255, 0.5) !important;
        color: #0f172a !important;
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        background-color: #2563eb !important;
        color: white !important;
        box-shadow: 0 4px 15px rgba(37,99,235,0.3) !important;
    }

    /* Contenido de los tabs (Tarjeta Principal) */
    div[data-testid="stTabContent"] {
        background: white;
        padding: 2.5rem;
        border-radius: 16px;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.04);
        margin-top: 15px;
        border: 1px solid rgba(255,255,255,0.5);
    }

    /* Tarjetas de Métricas estilo Moderno */
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #3b82f6;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.02);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 24px rgba(0,0,0,0.08);
    }

    /* Tipografía de encabezados */
    h1 {
        color: #0f172a !important;
        font-weight: 800 !important;
        letter-spacing: -1px !important;
    }
    h3, h2 {
        color: #1e293b !important;
        font-weight: 600 !important;
        letter-spacing: -0.5px !important;
    }

    /* Subidor de archivos */
    section[data-testid="stFileUploadDropzone"] {
        background-color: #f8fafc;
        border: 2px dashed #cbd5e1;
        border-radius: 12px;
        transition: all 0.3s ease;
    }
    section[data-testid="stFileUploadDropzone"]:hover {
        border-color: #3b82f6;
        background-color: #eff6ff;
    }
    
    /* Barras de progreso */
    div[data-testid="stProgress"] > div > div {
        background-color: #3b82f6 !important;
        border-radius: 10px;
    }
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

with st.sidebar:
    st.header("Configuración")
    umbral_global = st.slider('Umbral de Confianza (Predicción)', 0.0, 1.0, config.UMBRAL, 0.05)
    st.divider()
    st.markdown("### Acerca de")
    st.info("Este dashboard permite explorar el dataset, evaluar métricas del modelo y realizar pruebas en tiempo real.")


@st.cache_data
def _cargar_datos():
    return cargar_dataframe()


@st.cache_resource
def _cargar_modelo_cache():
    ruta = os.path.join(config.MODELS_DIR, 'mejor_modelo.keras')
    if os.path.exists(ruta):
        return cargar_modelo(ruta)
    return None


tab1, tab2, tab3 = st.tabs(
    ['Dataset (ETL)', 'Desempeño del Modelo', 'Prueba Interactiva']
)

# ---------------------------------------------------------------- TAB 1 ----
with tab1:
    st.subheader('Distribución del Dataset Combinado (DeepFashion2 + Zappos50K)')
    try:
        df = _cargar_datos()
        conteo = np.stack(df['labels'].values).sum(axis=0)
        df_conteo = pd.DataFrame({'Categoria': config.CATEGORIAS, 'Cantidad': conteo})

        col1, col2 = st.columns([2, 1])
        with col1:
            fig = px.bar(
                df_conteo, x='Categoria', y='Cantidad', color='Categoria',
                title='Número de Imágenes por Categoría',
                template='plotly_white',
                color_discrete_sequence=px.colors.qualitative.Pastel
            )
            fig.update_layout(
                showlegend=False, 
                margin=dict(t=50, l=25, r=25, b=25),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(family="Inter", size=14, color="#475569")
            )
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            st.metric('Total de imágenes', len(df))
            st.metric('Categorías', config.NUM_CLASES)
            st.dataframe(df_conteo, use_container_width=True)
    except FileNotFoundError:
        st.warning(
            'Aún no se ha corrido la fase ETL. Ejecuta `python main.py --etapa etl` primero.'
        )

# ---------------------------------------------------------------- TAB 2 ----
with tab2:
    st.subheader('Métricas de Evaluación por Categoría (Set de Validación)')
    ruta_csv = os.path.join(config.REPORTS_DIR, 'metricas_por_categoria.csv')
    ruta_resumen = os.path.join(config.REPORTS_DIR, 'resumen_metricas.json')

    if os.path.exists(ruta_csv):
        df_metricas = pd.read_csv(ruta_csv)

        if os.path.exists(ruta_resumen):
            with open(ruta_resumen, encoding='utf-8') as f:
                resumen = json.load(f)
            cols = st.columns(4)
            cols[0].metric('Precisión Promedio', round(resumen['precision_promedio'], 3))
            cols[1].metric('Recall Promedio', round(resumen['recall_promedio'], 3))
            cols[2].metric('F1 Promedio', round(resumen['f1_promedio'], 3))
            cols[3].metric('Accuracy por Etiqueta', round(resumen['accuracy_promedio_por_etiqueta'], 3))

        fig2 = px.bar(
            df_metricas.melt(id_vars='Categoria', value_vars=['Precision', 'Recall', 'F1']),
            x='Categoria', y='value', color='variable', barmode='group',
            title='Precisión, Recall y F1 por Categoría',
            template='plotly_white',
            color_discrete_sequence=px.colors.qualitative.Safe
        )
        fig2.update_layout(
            legend_title_text='Métrica', 
            margin=dict(t=50, l=25, r=25, b=25),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(family="Inter", size=14, color="#475569")
        )
        st.plotly_chart(fig2, use_container_width=True)
        st.dataframe(df_metricas, use_container_width=True)
    else:
        st.warning(
            'Aún no hay métricas. Ejecuta `python main.py --etapa evaluate` primero.'
        )

# ---------------------------------------------------------------- TAB 3 ----
with tab3:
    st.subheader('Evaluación Interactiva de Imágenes')
    modelo = _cargar_modelo_cache()

    if modelo is None:
        st.warning(
            f'No encontré un modelo entrenado en `{config.MODELS_DIR}/mejor_modelo.keras`. '
            'Ejecuta `python main.py --etapa train` primero.'
        )
    else:
        archivo = st.file_uploader('Sube una imagen para analizar', type=['jpg', 'jpeg', 'png'])
        st.caption("Ajusta el 'Umbral de Confianza' en la barra lateral para afinar los resultados.")

        if archivo:
            ruta_temp = os.path.join(config.DATA_PROCESSED_DIR, '_temp_upload.jpg')
            Image.open(archivo).convert('RGB').save(ruta_temp)

            col1, col2 = st.columns([1, 1], gap='large')
            with col1:
                st.image(archivo, caption='Imagen a analizar', use_column_width=True)
            with col2:
                st.markdown("### Resultados")
                resultado = listar_prendas(modelo, ruta_temp, umbral=umbral_global)
                if resultado:
                    for nombre, conf in resultado:
                        st.write(f'**{nombre}** — {conf:.1%}')
                        st.progress(float(conf))
                else:
                    st.info('No se detectó ninguna prenda por encima del umbral configurado.')