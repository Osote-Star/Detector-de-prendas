"""
FASE 2 — Arquitectura y ETL
===========================
Extracción:
    - DeepFashion2: lee los .json de anotaciones (train/annos) y localiza
      la imagen correspondiente (train/image). Fuente de ROPA.
    - UT Zappos50K: recorre las carpetas Boots/Sandals/Shoes/Slippers.
      Fuente de CALZADO.
Transformación:
    - Mapea las categorías originales a las 9 categorías finales del proyecto.
    - Limpieza: descarta filas con nulos, rutas duplicadas, archivos
      inexistentes o filas de metadata corruptas.
    - Combina ambas fuentes, balancea por categoría (MAX_POR_CATEGORIA) y
      mezcla aleatoriamente.
Carga:
    - Guarda el resultado en data/processed/dataset.csv, que es el
      "almacén de datos" funcional que usan las siguientes fases.

Nota: parsear_fashion_product() se deja en este archivo por si se quiere
reactivar como fuente adicional más adelante, pero ejecutar_etl() ya no
la usa — el flujo actual es solo DeepFashion2 (ropa) + Zappos50K (calzado).
"""
import os
import json
import glob

import pandas as pd
from tqdm import tqdm

from src import config


def _mapear_por_subcategoria(sub_categoria: str, master_categoria: str):
    """Fallback cuando el articleType no está en MAPEO_FASHION_ARTICLETYPE."""
    sub = str(sub_categoria).strip()
    if sub == 'Dress':
        return 'Vestido'
    if sub == 'Bottomwear':
        return 'Pantalon'
    if sub == 'Topwear':
        return 'Top'
    if sub == 'Shoes':
        return 'Calzado'
    if sub in ('Sandal', 'Flip Flops'):
        return 'Sandalias'
    return None


def parsear_fashion_product(root_dir=config.FASHION_PRODUCT_DIR):
    """Extrae y transforma el dataset Fashion Product Images (Small) en un
    DataFrame con columnas: filepath, categoria, labels (vector de 9 posiciones).
    No recorta por cantidad aquí: el muestreo balanceado por categoría se
    hace después, en ejecutar_etl, para no perder categorías raras."""
    ruta_csv = os.path.join(root_dir, 'styles.csv')
    dir_imagenes = os.path.join(root_dir, 'images')

    if not os.path.exists(ruta_csv):
        print(f'[ETL] Aviso: no encontré "{ruta_csv}". '
              f'Se omite Fashion Product Images (revisa config.FASHION_PRODUCT_DIR).')
        return pd.DataFrame(columns=['filepath', 'categoria', 'labels'])

    # styles.csv trae algunas filas con comas de más -> se descartan (limpieza)
    df = pd.read_csv(ruta_csv, on_bad_lines='skip')

    filas = []
    for _, fila in tqdm(df.iterrows(), total=len(df), desc='Parseando Fashion Product Images'):
        article_type = str(fila.get('articleType', '')).strip()
        categoria = config.MAPEO_FASHION_ARTICLETYPE.get(article_type)
        if categoria is None:
            categoria = _mapear_por_subcategoria(
                fila.get('subCategory', ''), fila.get('masterCategory', '')
            )
        if categoria is None:
            continue  # articleType fuera de nuestras 9 categorías -> se descarta

        try:
            id_producto = int(fila['id'])
        except (ValueError, KeyError):
            continue  # id corrupto -> se descarta

        ruta_imagen = os.path.join(dir_imagenes, f'{id_producto}.jpg')
        if not os.path.exists(ruta_imagen):
            continue  # imagen faltante -> se descarta

        vector = [1 if cat == categoria else 0 for cat in config.CATEGORIAS]
        filas.append({'filepath': ruta_imagen, 'categoria': categoria, 'labels': vector})

    return pd.DataFrame(filas)


def parsear_zappos(root_dir=config.ZAPPOS_DIR):
    """Extrae las imágenes de UT Zappos50K usando el nombre de carpeta
    de primer nivel como etiqueta. Tampoco recorta aquí (ver nota arriba)."""
    # el zip de Kaggle/UT a veces trae la carpeta como 'ut-zap50k-images'
    # y a veces como 'ut-zap50k-images-square' -> probamos ambas
    candidatos = [
        os.path.join(root_dir, 'ut-zap50k-images-square'),
        os.path.join(root_dir, 'ut-zap50k-images'),
        root_dir,  # por si ya apunta directo a la carpeta de imágenes
    ]
    base_img_dir = next((c for c in candidatos if os.path.isdir(c)), root_dir)

    filas = []
    for carpeta_categoria, etiqueta in config.MAPEO_ZAPPOS.items():
        patron = os.path.join(base_img_dir, carpeta_categoria, '**', '*.jpg')
        rutas = glob.glob(patron, recursive=True)
        for ruta_imagen in tqdm(rutas, desc=f'Parseando Zappos: {carpeta_categoria}'):
            vector = [1 if cat == etiqueta else 0 for cat in config.CATEGORIAS]
            filas.append({'filepath': ruta_imagen, 'categoria': etiqueta, 'labels': vector})

    return pd.DataFrame(filas)


def parsear_deepfashion2(root_dir=config.DEEPFASHION2_DIR):
    """Extrae y transforma las anotaciones de DeepFashion2 (OPCIONAL) en un
    DataFrame con columnas: filepath, categoria, labels (vector de 9 posiciones).

    Cada imagen de DeepFashion2 puede traer varias prendas a la vez (ej. top
    + falda en la misma foto) -> el vector 'labels' sí refleja todas ellas
    (multi-etiqueta), pero para el muestreo balanceado por categoría se
    necesita UNA sola 'categoria' representativa por fila: se usa la prenda
    más rara de las presentes en esa imagen, para no diluir las categorías
    escasas dentro de las comunes.
    """
    annos_dir = os.path.join(root_dir, 'train', 'annos')
    image_dir = os.path.join(root_dir, 'train', 'image')
    if not os.path.isdir(annos_dir):
        # algunos releases no traen la subcarpeta 'train'
        annos_dir = os.path.join(root_dir, 'annos')
        image_dir = os.path.join(root_dir, 'image')

    if not os.path.isdir(annos_dir):
        print(f'[ETL] Aviso: no encontré la carpeta de anotaciones en "{annos_dir}". '
              f'Se omite DeepFashion2 (revisa config.DEEPFASHION2_DIR).')
        return pd.DataFrame(columns=['filepath', 'categoria', 'labels'])

    archivos_json = sorted(glob.glob(os.path.join(annos_dir, '*.json')))
    if not archivos_json:
        print('[ETL] Aviso: no hay archivos .json de anotación en DeepFashion2.')
        return pd.DataFrame(columns=['filepath', 'categoria', 'labels'])

    registros = []  # (ruta_imagen, {categorías presentes en esa imagen})
    for json_path in tqdm(archivos_json, desc='Parseando DeepFashion2'):
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                anno = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue  # json corrupto -> se descarta

        etiquetas = set()
        for key, valor in anno.items():
            if key.startswith('item') and isinstance(valor, dict):
                cat_id = valor.get('category_id')
                if cat_id in config.MAPEO_DF2:
                    etiquetas.add(config.MAPEO_DF2[cat_id])

        if not etiquetas:
            continue  # sin categorías reconocidas -> se descarta

        nombre_base = os.path.splitext(os.path.basename(json_path))[0]
        ruta_imagen = os.path.join(image_dir, f'{nombre_base}.jpg')
        if not os.path.exists(ruta_imagen):
            continue  # imagen faltante -> se descarta

        registros.append((ruta_imagen, etiquetas))

    if not registros:
        return pd.DataFrame(columns=['filepath', 'categoria', 'labels'])

    # frecuencia de cada categoría entre lo extraído, para elegir la más
    # rara como representativa de cada imagen multi-etiqueta
    conteo = {}
    for _, etiquetas in registros:
        for cat in etiquetas:
            conteo[cat] = conteo.get(cat, 0) + 1

    filas = []
    for ruta_imagen, etiquetas in registros:
        categoria_representativa = min(etiquetas, key=lambda c: conteo[c])
        vector = [1 if cat in etiquetas else 0 for cat in config.CATEGORIAS]
        filas.append({
            'filepath': ruta_imagen,
            'categoria': categoria_representativa,
            'labels': vector,
        })

    return pd.DataFrame(filas)


def limpiar_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Limpieza estándar de ETL: nulos, duplicados y archivos inexistentes."""
    antes = len(df)
    df = df.dropna(subset=['filepath', 'categoria', 'labels'])
    df = df.drop_duplicates(subset=['filepath'])
    df = df[df['filepath'].apply(os.path.exists)]
    despues = len(df)
    print(f'[ETL] Limpieza: {antes} -> {despues} filas '
          f'({antes - despues} eliminadas por nulos/duplicados/archivo faltante)')
    return df.reset_index(drop=True)


def muestreo_balanceado(df: pd.DataFrame, tope_por_categoria: int = config.MAX_POR_CATEGORIA) -> pd.DataFrame:
    """Limita cada categoría a un máximo de imágenes (si tiene menos, las
    conserva todas). Esto evita que categorías comunes (ej. Top) opaquen a
    las raras (ej. Vestido) al momento de entrenar."""
    partes = []
    for categoria, grupo in df.groupby('categoria'):
        if tope_por_categoria and len(grupo) > tope_por_categoria:
            grupo = grupo.sample(n=tope_por_categoria, random_state=42)
        partes.append(grupo)
    return pd.concat(partes, ignore_index=True)


def ejecutar_etl(guardar: bool = True) -> pd.DataFrame:
    print('=== FASE ETL: Extracción ===')
    df_ropa = parsear_deepfashion2()   # ropa
    df_calzado = parsear_zappos()      # calzado
    print(f'DeepFashion2: {len(df_ropa)} filas | Zappos50K: {len(df_calzado)} filas')

    if len(df_ropa) == 0 and len(df_calzado) == 0:
        raise RuntimeError(
            'No se extrajo ninguna imagen. Revisa que las rutas en src/config.py '
            '(DEEPFASHION2_DIR, ZAPPOS_DIR) apunten a donde tienes los datasets.'
        )

    print('=== FASE ETL: Transformación (limpieza + combinación) ===')
    df_total = pd.concat([df_ropa, df_calzado], ignore_index=True)
    df_total = limpiar_dataset(df_total)

    print('--- Conteo disponible por categoría (antes de balancear) ---')
    print(df_total['categoria'].value_counts().reindex(config.CATEGORIAS, fill_value=0))

    df_total = muestreo_balanceado(df_total)
    df_total = df_total.sample(frac=1, random_state=42).reset_index(drop=True)  # mezclar

    print('--- Conteo final por categoría (después de balancear) ---')
    print(df_total['categoria'].value_counts().reindex(config.CATEGORIAS, fill_value=0))

    categorias_vacias = [c for c in config.CATEGORIAS if (df_total['categoria'] == c).sum() == 0]
    if categorias_vacias:
        print(f'[ETL] ⚠️ Estas categorías quedaron en 0 imágenes: {categorias_vacias}. '
              f'Revisa que DeepFashion2/Zappos realmente tengan ejemplos de ellas, o '
              f'ajusta el mapeo en config.MAPEO_DF2 / config.MAPEO_ZAPPOS.')

    print('=== FASE ETL: Carga ===')
    df_guardar = df_total.copy()
    df_guardar['labels'] = df_guardar['labels'].apply(json.dumps)

    if guardar:
        ruta_salida = os.path.join(config.DATA_PROCESSED_DIR, 'dataset.csv')
        df_guardar.to_csv(ruta_salida, index=False)
        print(f'[ETL] Dataset combinado guardado en: {ruta_salida} '
              f'({len(df_guardar)} imágenes)')

    return df_total


if __name__ == '__main__':
    ejecutar_etl()