"""
Configuración central del proyecto.
Todas las rutas y parámetros ajustables viven aquí para no tener que
tocar el resto del código.
"""
import os

# --- Rutas base (relativas a la raíz del proyecto) ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_RAW_DIR = os.path.join(BASE_DIR, 'data', 'raw')
DATA_PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')

# Coloca aquí tus datasets ya descargados (ver README.md):
#   data/raw/fashion_product_small/styles.csv
#   data/raw/fashion_product_small/images/*.jpg
#   data/raw/deepfashion2/train/annos/*.json + train/image/*.jpg  (opcional)
#   data/raw/zappos50k/ut-zap50k-images-square/{Boots,Sandals,Shoes,Slippers}/...  (opcional)
FASHION_PRODUCT_DIR = os.path.join(DATA_RAW_DIR, 'fashion_product_small')
DEEPFASHION2_DIR = os.path.join(DATA_RAW_DIR, 'deepfashion2')
ZAPPOS_DIR = os.path.join(DATA_RAW_DIR, 'zappos50k')

for _d in [DATA_PROCESSED_DIR, MODELS_DIR, REPORTS_DIR]:
    os.makedirs(_d, exist_ok=True)

# --- Parámetros del proyecto (ajustados para entrenar en CPU) ---
IMG_SIZE = (160, 160)              # más chico que 224 -> más rápido en CPU
BATCH_SIZE = 16                    # batch pequeño para no saturar RAM en CPU
MAX_POR_CATEGORIA = 1000            # tope de imágenes POR CATEGORÍA (evita desbalance de clases)
UMBRAL = 0.5                       # confianza mínima para considerar una prenda presente
EPOCHS_HEAD = 8                    # entrenamiento de la capa nueva (base congelada)
EPOCHS_FINETUNE = 4                # fine-tuning de las últimas capas de la base
EPOCHS_CONTINUAR = 5               # epochs adicionales al usar --continuar

VAL_FRACTION = 0.15                # % del dataset para validación (estratificado por categoría)

CATEGORIAS = [
    'Top', 'Outwear', 'Vestido', 'Falda', 'Pantalon',
    'Short', 'Calzado', 'Sandalias', 'Botas'
]
NUM_CLASES = len(CATEGORIAS)

# Mapeo: articleType de Fashion Product Images (Small) -> nuestra categoría.
# Cualquier articleType que no aparezca aquí se resuelve por subCategory
# (ver _mapear_por_subcategoria en etl.py); si tampoco coincide, se descarta.
MAPEO_FASHION_ARTICLETYPE = {
    # --- Top ---
    'Tshirts': 'Top', 'Shirts': 'Top', 'Tops': 'Top', 'Sweaters': 'Top',
    'Sweatshirts': 'Top', 'Kurtas': 'Top', 'Kurtis': 'Top', 'Blouse': 'Top',
    'Camisoles': 'Top', 'Tunics': 'Top', 'Rompers': 'Top', 'Jumpsuit': 'Top',
    # --- Outwear ---
    'Jackets': 'Outwear', 'Blazers': 'Outwear', 'Nehru Jackets': 'Outwear',
    'Waistcoat': 'Outwear', 'Shrug': 'Outwear', 'Rain Jacket': 'Outwear',
    # --- Vestido ---
    'Dresses': 'Vestido',
    # --- Falda ---
    'Skirts': 'Falda',
    # --- Pantalon ---
    'Jeans': 'Pantalon', 'Trousers': 'Pantalon', 'Track Pants': 'Pantalon',
    'Leggings': 'Pantalon', 'Capris': 'Pantalon', 'Patiala': 'Pantalon',
    'Salwar': 'Pantalon', 'Jeggings': 'Pantalon',
    # --- Short ---
    'Shorts': 'Short', 'Boxers': 'Short', 'Swimwear': 'Short',
    # --- Calzado ---
    'Casual Shoes': 'Calzado', 'Sports Shoes': 'Calzado', 'Formal Shoes': 'Calzado',
    'Sneakers': 'Calzado', 'Flats': 'Calzado', 'Heels': 'Calzado', 'Loafers': 'Calzado',
    # --- Sandalias ---
    'Sandals': 'Sandalias', 'Flip Flops': 'Sandalias',
    # --- Botas ---
    'Boots': 'Botas',
}

# Mapeo: carpeta de Zappos50K -> nuestra categoría
MAPEO_ZAPPOS = {
    'Boots': 'Botas',
    'Sandals': 'Sandalias',
    'Shoes': 'Calzado',
    'Slippers': 'Calzado',
}

# Mapeo: category_id original de DeepFashion2 -> nuestra categoría (opcional)
MAPEO_DF2 = {
    1: 'Top',       # short sleeve top
    2: 'Top',       # long sleeve top
    3: 'Outwear',   # short sleeve outwear
    4: 'Outwear',   # long sleeve outwear
    5: 'Top',       # vest
    6: 'Top',       # sling
    7: 'Short',     # shorts
    8: 'Pantalon',  # trousers
    9: 'Falda',     # skirt
    10: 'Vestido',  # short sleeve dress
    11: 'Vestido',  # long sleeve dress
    12: 'Vestido',  # vest dress
    13: 'Vestido',  # sling dress
}