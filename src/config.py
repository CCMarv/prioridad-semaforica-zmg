"""Constantes compartidas del proyecto. Todo script las importa desde aquí."""

from pathlib import Path


SEED = 42

# El índice de cada nombre es el ID de clase en YOLO: cambiar el orden rompe los pesos.
CLASS_NAMES = ["bus", "bicycle", "person", "car"]

# Mapeo provisional de MIO-TCD a nuestras clases; se confirma con el CSV real en T1a.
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
OOD_SIZE = 100
IMAGE_SIZE = 640
DEPLOY_IMAGE_SIZE = 640  # se reduce solo si la latencia en CPU no cumple
CANDIDATES = ["yolov8n", "yolov8s"]

# Similitud mínima entre huellas visuales para considerar dos imágenes la misma escena.
# Provisional: se calibra en T1b inspeccionando pares de train, nunca de test.
SCENE_SIMILARITY_THRESHOLD = 0.90

MIOTCD_URL = "https://tcd.miovision.com/static/dataset/MIO-TCD-Localization.tar"
COCO_ANNOTATIONS_URL = "https://images.cocodataset.org/annotations/annotations_trainval2017.zip"

# Rutas relativas a la raíz del repositorio.
MIOTCD_ROOT = Path("data/raw")
PROCESSED_DATA_DIR = Path("data/processed")
SMOKE_DATA_DIR = Path("data/smoke")
MODELS_DIR = Path("models")
RUNS_DIR = Path("runs")
EVAL_RESULTS_DIR = Path("eval/results")
FIGURES_DIR = Path("docs/figuras")
DATA_LICENSE_FILE = Path("docs/MIO-TCD_LICENSE.md")
