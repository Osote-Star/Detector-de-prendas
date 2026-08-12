"""
Punto de entrada del pipeline completo.

Uso:
    python main.py --etapa etl        # solo ETL
    python main.py --etapa train      # solo entrenamiento, DESDE CERO (requiere ETL previo)
    python main.py --etapa train --continuar   # sigue entrenando el modelo ya guardado
    python main.py --etapa evaluate   # solo evaluación (requiere modelo entrenado)
    python main.py --etapa todo       # ETL + entrenamiento + evaluación (por defecto)
"""
import argparse

import tensorflow as tf

from src import config, etl, train, evaluate
from src.dataset import cargar_dataframe, dividir_train_val


def main():
    parser = argparse.ArgumentParser(description='Pipeline: Detección de prendas en imágenes')
    parser.add_argument(
        '--etapa',
        choices=['etl', 'train', 'evaluate', 'todo'],
        default='todo',
        help='Qué fase del pipeline correr.'
    )
    parser.add_argument(
        '--continuar',
        action='store_true',
        help='Solo aplica con --etapa train: en vez de entrenar un modelo nuevo desde '
             'cero, carga models/mejor_modelo.keras y sigue entrenando sobre él.'
    )
    args = parser.parse_args()

    if args.etapa in ('etl', 'todo'):
        etl.ejecutar_etl()

    if args.etapa in ('train', 'todo'):
        modelo, df_val = train.entrenar(continuar=args.continuar)
        if args.etapa == 'todo':
            evaluate.evaluar(modelo, df_val)

    if args.etapa == 'evaluate':
        ruta_modelo = f'{config.MODELS_DIR}/mejor_modelo.keras'
        modelo = tf.keras.models.load_model(ruta_modelo)
        df = cargar_dataframe()
        _, df_val = dividir_train_val(df)
        evaluate.evaluar(modelo, df_val)

    print('\nListo ✅')


if __name__ == '__main__':
    main()