"""
Carga el CSV producido por el ETL (data/processed/dataset.csv) y construye
los objetos tf.data.Dataset que usan el entrenamiento y la evaluación.
"""
import json

import numpy as np
import pandas as pd
import tensorflow as tf

from src import config


def cargar_dataframe() -> pd.DataFrame:
    ruta = f'{config.DATA_PROCESSED_DIR}/dataset.csv'
    df = pd.read_csv(ruta)
    df['labels'] = df['labels'].apply(json.loads)
    return df


def dividir_train_val(df: pd.DataFrame, val_frac: float = config.VAL_FRACTION):
    n_val = int(len(df) * val_frac)
    df_val = df.iloc[:n_val].reset_index(drop=True)
    df_train = df.iloc[n_val:].reset_index(drop=True)
    return df_train, df_val


def _cargar_imagen(filepath, label):
    img = tf.io.read_file(filepath)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, config.IMG_SIZE)
    img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
    return img, label


def construir_dataset(df: pd.DataFrame, entrenamiento: bool = False) -> tf.data.Dataset:
    filepaths = df['filepath'].values
    labels = np.stack(df['labels'].values).astype('float32')

    ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))
    ds = ds.map(_cargar_imagen, num_parallel_calls=tf.data.AUTOTUNE)
    if entrenamiento:
        ds = ds.shuffle(1000)
        ds = ds.map(lambda x, y: (tf.image.random_flip_left_right(x), y),
                     num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(config.BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds
