"""
Pérdida personalizada para compensar el desbalance de clases en un
problema de clasificación multi-etiqueta (varias categorías pueden estar
presentes a la vez en una misma imagen, por eso no se puede usar el
parámetro class_weight normal de Keras, que asume una sola clase por
ejemplo).
"""
import numpy as np
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package='deteccion_prendas')
class PerdidaBCEPonderada(tf.keras.losses.Loss):
    """Binary crossentropy con un peso distinto por categoría: los errores
    en categorías poco frecuentes pesan más que los errores en categorías
    muy frecuentes, para que el modelo no las ignore."""

    def __init__(self, pesos_positivos, name='bce_ponderada', **kwargs):
        super().__init__(name=name, **kwargs)
        self.pesos_positivos = [float(p) for p in pesos_positivos]

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        pesos = tf.constant(self.pesos_positivos, dtype=tf.float32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)

        termino_positivo = pesos * y_true * tf.math.log(y_pred)
        termino_negativo = (1.0 - y_true) * tf.math.log(1.0 - y_pred)
        bce = -(termino_positivo + termino_negativo)
        return tf.reduce_mean(bce)

    def get_config(self):
        config = super().get_config()
        config.update({'pesos_positivos': self.pesos_positivos})
        return config


def calcular_pesos_positivos(df_train, categorias, peso_maximo=10.0):
    """Calcula, por categoría, cuánto debe 'pesar' un ejemplo positivo:
    (negativos / positivos) de esa categoría dentro del set de entrenamiento,
    limitado a peso_maximo para no desestabilizar el entrenamiento si una
    categoría es extremadamente rara."""
    etiquetas = np.stack(df_train['labels'].values)
    total = len(df_train)
    positivos = etiquetas.sum(axis=0)
    negativos = total - positivos

    pesos = []
    for i, categoria in enumerate(categorias):
        if positivos[i] == 0:
            pesos.append(1.0)  # sin ejemplos positivos, no hay nada que ponderar
        else:
            peso = negativos[i] / positivos[i]
            pesos.append(float(min(peso, peso_maximo)))
    return pesos