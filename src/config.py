"""Constantes compartidas del proyecto. Todo script las importa desde aquí."""

from pathlib import Path


SEED = 42

# El índice de cada nombre es el ID de clase en YOLO: cambiar el orden rompe los pesos.
CLASS_NAMES = ["bus", "bicycle", "person", "car"]

# Mapeo de MIO-TCD a nuestras clases, confirmado con los nombres reales de gt_train.csv (T1a).
# Pickups y vans de trabajo se agrupan en `car` porque ante el semáforo
# cumplen el mismo rol de vehículo ligero particular.
# Cualquier categoría ausente se ignora (camiones, motos, `motorized_vehicle`, etc.).
CATEGORY_TO_CLASS = {
    "bus": "bus",
    "bicycle": "bicycle",
    "pedestrian": "person",
    "car": "car",
    "pickup_truck": "car",
    "work_van": "car",
}

SPLIT_SIZES = {"train": 7000, "val": 1500, "test": 1500}
# Todas las imágenes con estas clases entran al subconjunto y el resto se completa al azar:
# son las más escasas y deciden la selección del modelo; al azar caerían tan pocas en
# val y test que su recall sería muy ruidoso.
PRIORITY_CLASSES = ["bicycle", "person"]
# Las imágenes de train con alguna de estas clases se repiten en train.txt.
OVERSAMPLE_CLASSES = ["bus", "bicycle"]
OVERSAMPLE_FACTOR = 2
OOD_SIZE = 100
IMAGE_SIZE = 640
DEPLOY_IMAGE_SIZE = 640  # se reduce solo si la latencia en CPU no cumple
CANDIDATES = ["yolov8n", "yolov8s"]

# Entrenamiento (T3). Pocas épocas con early stopping porque la GPU gratuita de Colab
# es limitada; weight_decay es la regularización por defecto de Ultralytics, fijada
# aquí para que quede declarada. Batch 16 es el valor por defecto de Ultralytics, y
# 2 workers para no saturar la poca CPU de una sesión gratuita de Colab.
EPOCHS = 50
PATIENCE = 10
WEIGHT_DECAY = 0.0005
BATCH = 16
WORKERS = 2

# Similitud mínima entre huellas visuales para considerar dos imágenes la misma escena.
# Calibrado en T1b con imágenes que no entran al subconjunto (nunca con test): en los
# mosaicos, casi todos los pares por encima de 0.70 parecían de la misma cámara, pero con
# 0.75 o menos el encadenamiento de union-find forma un grupo que ocupa gran parte de train.
SCENE_SIMILARITY_THRESHOLD = 0.80
# Imágenes de gt_train que NO entran al subconjunto y sirven para calibrar los umbrales:
# nunca serán val ni test, así que el test no interviene en ninguna decisión.
CALIBRATION_POOL_SIZE = 3000
# Brillo medio (gris de 0 a 255) bajo el cual una imagen se etiqueta `night`.
# Fijado por el autor con el mosaico de `prepare_dataset.py --calibrate` (imágenes no
# seleccionadas): bajo 100 todas se veían nocturnas. Se valida con 30 imágenes en T2.
NIGHT_BRIGHTNESS_THRESHOLD = 100

MIOTCD_URL = "https://tcd.miovision.com/static/dataset/MIO-TCD-Localization.tar"
# COCO por la ruta de S3 «path-style»: images.cocodataset.org no presenta un certificado
# HTTPS válido para su nombre, y así se descarga cifrado sin caer a HTTP.
COCO_BUCKET_URL = "https://s3.amazonaws.com/images.cocodataset.org"
COCO_ANNOTATIONS_URL = f"{COCO_BUCKET_URL}/annotations/annotations_trainval2017.zip"
COCO_IMAGES_URL = f"{COCO_BUCKET_URL}/val2017/"
# Conjunto OOD: imágenes de COCO val2017 con semáforo y alguna clase objetivo.
COCO_TO_CLASS = {"bus": "bus", "bicycle": "bicycle", "person": "person", "car": "car"}
OOD_REQUIRED_CATEGORY = "traffic light"
OOD_MIN_SIZE = 50

# Subconjunto publicado (Release data-v1 de GitHub) para reproducir sin MIO-TCD completo.
SUBSET_URL = "https://github.com/CCMarv/prioridad-semaforica-zmg/releases/download/data-v1/miotcd_subset.zip"
SUBSET_SHA256 = "bd64c4153e8eb98641c8da83aa42b93df74fae016941a4cf64f0bdb0c4a5e7ac"

# Rutas relativas a la raíz del repositorio.
MIOTCD_ROOT = Path("data/raw")
COCO_ROOT = Path("data/raw/coco")
PROCESSED_DATA_DIR = Path("data/processed")
SMOKE_DATA_DIR = Path("data/smoke")
MODELS_DIR = Path("models")
RUNS_DIR = Path("runs")
EVAL_RESULTS_DIR = Path("eval/results")
SPLIT_METADATA = EVAL_RESULTS_DIR / "split_metadata.csv"
FIGURES_DIR = Path("docs/figuras")
DATA_LICENSE_FILE = Path("docs/MIO-TCD_LICENSE.md")
