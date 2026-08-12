"""
Reporte de evaluación del modelo (parte de la Fase 3).
Calcula precisión, recall y F1 por categoría sobre el set de validación,
guarda un CSV, un JSON con el resumen global y un gráfico comparativo.
"""
import os
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support
import tensorflow as tf

from src import config
from src.dataset import construir_dataset, cargar_dataframe, dividir_train_val
# Import necesario aunque no se use directamente: registra PerdidaBCEPonderada
# en Keras antes de intentar cargar un modelo guardado con esa pérdida.
from src import losses  # noqa: F401


def evaluar(modelo, df_val: pd.DataFrame):
    val_ds = construir_dataset(df_val, entrenamiento=False)

    etiquetas_reales, probabilidades = [], []
    for imagenes, etiquetas in val_ds:
        etiquetas_reales.append(etiquetas.numpy())
        probabilidades.append(modelo.predict(imagenes, verbose=0))

    etiquetas_reales = np.concatenate(etiquetas_reales)
    probabilidades = np.concatenate(probabilidades)
    predicciones = (probabilidades >= config.UMBRAL).astype(int)

    precision, recall, f1, soporte = precision_recall_fscore_support(
        etiquetas_reales, predicciones, average=None, zero_division=0
    )

    df_metricas = pd.DataFrame({
        'Categoria': config.CATEGORIAS,
        'Precision': precision.round(3),
        'Recall': recall.round(3),
        'F1': f1.round(3),
        'Ejemplos_validacion': soporte,
    }).sort_values('F1')

    ruta_csv = os.path.join(config.REPORTS_DIR, 'metricas_por_categoria.csv')
    df_metricas.to_csv(ruta_csv, index=False)
    print(f'[Evaluación] Métricas por categoría guardadas en: {ruta_csv}')
    print(df_metricas)

    # --- Gráfico comparativo ---
    x = np.arange(len(config.CATEGORIAS))
    ancho = 0.25
    plt.figure(figsize=(12, 6))
    plt.bar(x - ancho, precision, ancho, label='Precisión')
    plt.bar(x, recall, ancho, label='Recall')
    plt.bar(x + ancho, f1, ancho, label='F1')
    plt.xticks(x, config.CATEGORIAS, rotation=45, ha='right')
    plt.ylim(0, 1)
    plt.ylabel('Puntaje (0 a 1)')
    plt.legend()
    plt.title('Desempeño del modelo por categoría (set de validación)')
    plt.tight_layout()
    ruta_png = os.path.join(config.REPORTS_DIR, 'desempeno_por_categoria.png')
    plt.savefig(ruta_png)
    plt.close()
    print(f'[Evaluación] Gráfico guardado en: {ruta_png}')

    # --- Resumen global (para el reporte de precisión general del proyecto) ---
    accuracy_por_etiqueta = (predicciones == etiquetas_reales).mean()
    resumen = {
        'accuracy_promedio_por_etiqueta': float(round(accuracy_por_etiqueta, 4)),
        'precision_promedio': float(round(precision.mean(), 4)),
        'recall_promedio': float(round(recall.mean(), 4)),
        'f1_promedio': float(round(f1.mean(), 4)),
        'umbral_usado': config.UMBRAL,
        'imagenes_en_validacion': int(len(df_val)),
    }
    ruta_resumen = os.path.join(config.REPORTS_DIR, 'resumen_metricas.json')
    with open(ruta_resumen, 'w', encoding='utf-8') as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    print(f'[Evaluación] Resumen global guardado en: {ruta_resumen}')
    print('Resumen:', resumen)

    return df_metricas, resumen


if __name__ == '__main__':
    ruta_modelo = os.path.join(config.MODELS_DIR, 'mejor_modelo.keras')
    if not os.path.exists(ruta_modelo):
        raise FileNotFoundError(
            f'No encontré un modelo entrenado en {ruta_modelo}. '
            'Corre primero: python main.py --etapa train'
        )
    modelo = tf.keras.models.load_model(ruta_modelo)
    df = cargar_dataframe()
    _, df_val = dividir_train_val(df)
    evaluar(modelo, df_val)