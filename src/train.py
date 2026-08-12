"""
FASE 3 — Modelado Supervisado
=============================
Algoritmo: red neuronal convolucional (transfer learning) con MobileNetV2
preentrenado en ImageNet como extractor de características, y una capa
de salida propia de 9 neuronas con activación sigmoid (clasificación
multi-etiqueta: una imagen puede tener varias prendas a la vez).

Se eligió MobileNetV2 en lugar de EfficientNetB0 porque es notablemente
más rápida en CPU, con una pérdida de exactitud pequeña — importante
porque este proyecto está pensado para entrenarse sin GPU.
"""
import os

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2

from src import config
from src.dataset import cargar_dataframe, dividir_train_val, construir_dataset
from src.losses import PerdidaBCEPonderada, calcular_pesos_positivos


def construir_modelo(pesos_positivos):
    base_model = MobileNetV2(
        include_top=False,
        weights='imagenet',
        input_shape=(*config.IMG_SIZE, 3)
    )
    base_model.trainable = False  # congelamos la base preentrenada

    x = layers.GlobalAveragePooling2D()(base_model.output)
    x = layers.Dropout(0.3)(x)
    salida = layers.Dense(config.NUM_CLASES, activation='sigmoid')(x)

    modelo = Model(inputs=base_model.input, outputs=salida)
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss=PerdidaBCEPonderada(pesos_positivos),
        metrics=[
            tf.keras.metrics.AUC(name='auc', multi_label=True),
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall'),
        ]
    )
    return modelo, base_model


def _imprimir_pesos(pesos_positivos):
    print('--- Pesos por categoría (para compensar el desbalance) ---')
    for categoria, peso in zip(config.CATEGORIAS, pesos_positivos):
        print(f'  {categoria:12s}: {peso:.2f}')


def entrenar(continuar: bool = False):
    """
    continuar=False (por defecto): entrena un modelo NUEVO desde cero
        (MobileNetV2 preentrenado + capa de salida con pesos aleatorios).
    continuar=True: carga models/mejor_modelo.keras si existe y sigue
        entrenando sobre él por config.EPOCHS_CONTINUAR epochs más, en vez
        de reiniciar. Si no existe un modelo guardado, entrena desde cero
        igual (con aviso).

    En ambos casos se calcula un peso por categoría a partir del set de
    entrenamiento ACTUAL (dataset.csv), para compensar que algunas
    categorías (ej. 'Top') aparecen mucho más seguido que otras dentro de
    los vectores multi-etiqueta.
    """
    df = cargar_dataframe()
    df_train, df_val = dividir_train_val(df)
    print(f'Train: {len(df_train)} | Val: {len(df_val)}')

    pesos_positivos = calcular_pesos_positivos(df_train, config.CATEGORIAS)
    _imprimir_pesos(pesos_positivos)

    train_ds = construir_dataset(df_train, entrenamiento=True)
    val_ds = construir_dataset(df_val, entrenamiento=False)

    ruta_modelo = os.path.join(config.MODELS_DIR, 'mejor_modelo.keras')

    if continuar and os.path.exists(ruta_modelo):
        print(f'--- Modo continuar: cargando modelo existente desde {ruta_modelo} ---')
        modelo = tf.keras.models.load_model(ruta_modelo)
        # Recompilamos con los pesos recalculados sobre el dataset actual
        # (por si cambió desde el último entrenamiento).
        modelo.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss=PerdidaBCEPonderada(pesos_positivos),
            metrics=[
                tf.keras.metrics.AUC(name='auc', multi_label=True),
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall'),
            ]
        )
        modelo.summary()

        print(f'--- Entrenando {config.EPOCHS_CONTINUAR} epochs adicionales sobre el modelo cargado ---')
        modelo.fit(
            train_ds,
            validation_data=val_ds,
            epochs=config.EPOCHS_CONTINUAR,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
                tf.keras.callbacks.ModelCheckpoint(ruta_modelo, save_best_only=True),
            ]
        )
        modelo.save(ruta_modelo)
        print(f'Modelo actualizado guardado en: {ruta_modelo}')
        return modelo, df_val

    if continuar and not os.path.exists(ruta_modelo):
        print(f'--- Modo continuar solicitado, pero no hay modelo guardado en {ruta_modelo}. '
              f'Entrenando desde cero. ---')

    modelo, base_model = construir_modelo(pesos_positivos)
    modelo.summary()

    print('--- Entrenamiento inicial (base congelada) ---')
    modelo.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.EPOCHS_HEAD,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
            tf.keras.callbacks.ModelCheckpoint(ruta_modelo, save_best_only=True),
        ]
    )

    print('--- Fine-tuning (últimas 20 capas de la base) ---')
    base_model.trainable = True
    for capa in base_model.layers[:-20]:
        capa.trainable = False

    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),  # LR mucho más bajo
        loss=PerdidaBCEPonderada(pesos_positivos),
        metrics=[
            tf.keras.metrics.AUC(name='auc', multi_label=True),
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall'),
        ]
    )
    modelo.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.EPOCHS_FINETUNE,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)]
    )

    modelo.save(ruta_modelo)
    print(f'Modelo final guardado en: {ruta_modelo}')
    return modelo, df_val


if __name__ == '__main__':
    entrenar()