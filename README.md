# Detector de prendas en imágenes

Proyecto de extracción de conocimiento: **ETL → modelo supervisado de
clasificación multi-etiqueta → dashboard interactivo.**

Ajustado para entrenar en **CPU** (sin GPU): imágenes a 160×160,
`MobileNetV2` en vez de `EfficientNetB0`, y balanceo de imágenes por
categoría en vez de un tope global.

## Estructura del proyecto

```
deteccion_prendas/
├── data/
│   ├── raw/                  # datasets originales (no se sube a git)
│   │   ├── deepfashion2/     # ropa
│   │   └── zappos50k/        # calzado
│   └── processed/            # salida del ETL (dataset.csv)
├── src/
│   ├── config.py             # rutas, categorías y parámetros del proyecto
│   ├── etl.py                # Fase 2: extracción, limpieza, balanceo y carga
│   ├── dataset.py            # pipeline tf.data + partición train/val estratificada
│   ├── losses.py             # pérdida ponderada por categoría (desbalance multi-etiqueta)
│   ├── train.py              # Fase 3: entrenamiento del modelo
│   ├── evaluate.py           # Fase 3: reporte de métricas
│   └── predict.py            # inferencia sobre una imagen nueva
├── dashboard/
│   └── app.py                # Fase 4: dashboard Streamlit
├── models/                   # modelo entrenado (mejor_modelo.keras)
├── reports/                  # métricas y gráficos generados
├── main.py                   # orquestador del pipeline (CLI)
├── requirements.txt
└── .gitignore
```

---

## Flujo de ejecución completo

### 1. Preparar el entorno virtual

Abre la carpeta `deteccion_prendas` en VS Code y abre una terminal
integrada.

```bash
# Crear el entorno virtual apuntando a Python 3.11 explícitamente
# (usar "python -m venv venv" a secas puede tomar una versión más nueva
# incompatible con TensorFlow, ej. 3.13/3.14)
py -3.11 -m venv venv

# Activarlo (Windows)
venv\Scripts\activate

# Deberías ver (venv) al inicio de la línea de la terminal.
# Confirma la versión:
python --version   # debe decir 3.11.x

# Instalar dependencias
pip install --upgrade pip
pip install -r requirements.txt
```

En VS Code: `Ctrl+Shift+P` → `Python: Select Interpreter` → elige la
opción que apunte a `.\venv\Scripts\python.exe`.

> Si más adelante `venv/` se borra o se vuelve a crear, repite este paso
> con `py -3.11` — no uses `python -m venv venv` a secas en este proyecto.

### 2. Colocar tus datasets

El proyecto usa **dos fuentes**: DeepFashion2 para ropa y Zappos50K para
calzado. El ETL es tolerante a que falte una de las dos (la omite con un
aviso), pero para tener las 9 categorías completas necesitas ambas.

**DeepFashion2** (ropa):
```
data/raw/deepfashion2/train/annos/*.json
data/raw/deepfashion2/train/image/*.jpg
```

**UT Zappos50K** (calzado) — la carpeta de imágenes puede llamarse
`ut-zap50k-images` o `ut-zap50k-images-square` según de dónde la
descargues; el código detecta cualquiera de las dos automáticamente:
```
data/raw/zappos50k/ut-zap50k-images(-square)/Boots/...
data/raw/zappos50k/ut-zap50k-images(-square)/Sandals/...
data/raw/zappos50k/ut-zap50k-images(-square)/Shoes/...
data/raw/zappos50k/ut-zap50k-images(-square)/Slippers/...
```

### 3. Correr el ETL (Fase 2)

```bash
python main.py --etapa etl
```

Extrae de ambas fuentes, limpia (nulos, duplicados, archivos faltantes),
mapea a las 9 categorías del proyecto, **balancea por categoría** (tope
`MAX_POR_CATEGORIA` en `config.py`) y guarda todo en
`data/processed/dataset.csv`.

Revisa en consola el conteo final por categoría — si alguna aparece en 0
o muy baja, es que esa fuente casi no tiene ejemplos reales de esa
prenda (no es un bug del código).

### 4. Entrenar el modelo (Fase 3)

```bash
# Entrena un modelo NUEVO desde cero (sobrescribe el anterior si existe)
python main.py --etapa train

# Sigue entrenando el modelo ya guardado en vez de reiniciar desde cero
# (útil después de correr el ETL de nuevo con más/otros datos)
python main.py --etapa train --continuar
```

En CPU, con el tamaño de dataset por defecto, puede tardar entre 20 y 60
minutos. El entrenamiento usa una función de pérdida que **pondera cada
categoría según qué tan seguido aparece** (`src/losses.py`), para que
categorías frecuentes como "Top" no opaquen a las más raras.

### 5. Generar el reporte de evaluación (Fase 3)

Se ejecuta automáticamente al final de `--etapa train`. Para
regenerarlo sin reentrenar:

```bash
python main.py --etapa evaluate
```

Genera:
- `reports/metricas_por_categoria.csv` — precisión, recall y F1 por categoría.
- `reports/resumen_metricas.json` — promedios globales.
- `reports/desempeno_por_categoria.png` — gráfico comparativo.

### 6. (Opcional) Probar el modelo con una imagen suelta

```bash
python -m src.predict ruta/a/tu/imagen.jpg
```

### 7. Levantar el dashboard (Fase 4)

```bash
streamlit run dashboard/app.py
```

Se abre en `http://localhost:8501` con tres pestañas:

| Pestaña | Qué muestra | Fuente de datos |
|---|---|---|
| 📊 Dataset (ETL) | Distribución de imágenes por categoría | `data/processed/dataset.csv` |
| 📈 Desempeño del modelo | Precisión / recall / F1 por categoría | `reports/*` (Fase 3) |
| 🔍 Probar una imagen | Predicción en vivo sobre una foto subida | `models/mejor_modelo.keras` |

**Atajo:** `python main.py --etapa todo` corre ETL + entrenamiento +
evaluación en un solo comando (sin `--continuar`, siempre desde cero).


## Notas / ajustes que puedes hacer

- **Más imágenes de entrenamiento**: sube `MAX_POR_CATEGORIA` en
  `src/config.py` y vuelve a correr el ETL. El tope es por categoría, así
  que ninguna prenda común le "roba" cupo a las raras.
- **Umbral de decisión**: `UMBRAL = 0.5` en `config.py` es el punto de
  partida; el dashboard te deja moverlo en vivo en la pestaña de prueba.
- **Volver a EfficientNetB0**: si se cuenta con un GPU, cambia `MobileNetV2` por
  `EfficientNetB0` en `src/train.py` y `src/dataset.py` (y el
  `preprocess_input` correspondiente), y sube `IMG_SIZE` a `(224, 224)`.
