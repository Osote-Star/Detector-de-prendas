"""
Uso del modelo entrenado: dado un path de imagen, devuelve la lista de
prendas detectadas (por encima del umbral de confianza).
"""
import os
import sys

import tensorflow as tf

from src import config
# Import necesario aunque no se use directamente: ejecuta el decorador que
# registra PerdidaBCEPonderada en Keras, indispensable para poder cargar
# un modelo que se guardó usándola.
from src import losses  # noqa: F401


def cargar_modelo(ruta: str = None):
    ruta = ruta or os.path.join(config.MODELS_DIR, 'mejor_modelo.keras')
    if not os.path.exists(ruta):
        raise FileNotFoundError(
            f'No encontré un modelo entrenado en {ruta}. '
            'Corre primero: python main.py --etapa train'
        )
    return tf.keras.models.load_model(ruta)


def listar_prendas(modelo, ruta_imagen: str, umbral: float = config.UMBRAL):
    img = tf.io.read_file(ruta_imagen)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, config.IMG_SIZE)
    img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
    img = tf.expand_dims(img, axis=0)

    probs = modelo.predict(img, verbose=0)[0]
    resultado = [
        (config.CATEGORIAS[i], float(probs[i]))
        for i in range(config.NUM_CLASES) if probs[i] >= umbral
    ]
    resultado.sort(key=lambda x: x[1], reverse=True)
    return resultado


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Uso: python -m src.predict ruta/a/imagen.jpg [umbral]')
        sys.exit(1)

    ruta = sys.argv[1]
    umbral = float(sys.argv[2]) if len(sys.argv) > 2 else config.UMBRAL

    modelo = cargar_modelo()
    prendas = listar_prendas(modelo, ruta, umbral=umbral)

    if prendas:
        for nombre, conf in prendas:
            print(f'{nombre}: {conf:.2%}')
    else:
        print('No se detectó ninguna prenda por encima del umbral.')