"""Exporta los candidatos a ONNX, elige el ganador en val y lo evalúa en test y OOD.

Sin argumentos evalúa los pesos versionados en `models/`. El ganador se decide solo
con val (latencia y recall); test y OOD se evalúan después, una sola vez, con el ONNX
ya elegido. Se ejecuta desde la raíz del repositorio, en CPU.
"""

import argparse
import csv
import itertools
import json
import os
import platform
import shutil
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_cpu_info

from config import (
    CANDIDATES, CLASS_NAMES, DEPLOY_IMAGE_SIZE, EVAL_RESULTS_DIR, FIGURES_DIR, MODELS_DIR,
    PROCESSED_DATA_DIR, RUNS_DIR,
)

# Regla de selección (sección 1 del plan): la latencia ONNX en CPU debe dejar margen
# para los 100 ms por cuadro de la demo, y entre los que cumplen gana el que menos
# omite a los usuarios vulnerables.
MAX_LATENCY_MS = 80
PRIORITY_RECALL_CLASSES = ["person", "bicycle"]
# Escalera única de tamaños de entrada: se baja un peldaño solo si ningún candidato
# cumple la latencia, y siempre midiendo en val.
IMAGE_SIZE_LADDER = [640, 480, 416]
LATENCY_IMAGES = 200
WARMUP_IMAGES = 10
# La matriz de confusión se calcula con un umbral de uso real; con el 0.001 que
# Ultralytics usa para el mAP, la columna de fondo se llenaría de cajas irrelevantes.
CONFUSION_CONFIDENCE = 0.25
MAX_PT_ONNX_MAP_GAP = 0.02
EVALUATE_RUNS_DIR = RUNS_DIR / "evaluate"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR,
                        help="carpeta con <candidato>.pt; ahí se escriben los ONNX y best.onnx")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR,
                        help="carpeta con dataset.yaml (val y test)")
    parser.add_argument("--ood-yaml", type=Path,
                        help="YAML del conjunto OOD (por defecto, <data-dir>/ood.yaml)")
    parser.add_argument("--results-dir", type=Path, default=EVAL_RESULTS_DIR,
                        help="destino de comparison.csv y los JSON")
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR,
                        help="destino de la matriz de confusión")
    parser.add_argument("--candidates", nargs="+", choices=CANDIDATES, default=CANDIDATES,
                        help="candidatos a comparar (por defecto, todos)")
    parser.add_argument("--imgsz", type=int, choices=IMAGE_SIZE_LADDER,
                        default=DEPLOY_IMAGE_SIZE, help="tamaño de entrada de la escalera")
    return parser.parse_args()


def validate_paths(args):
    if not Path("src/config.py").is_file():
        sys.exit("Ejecuta el script desde la raíz del repositorio.")
    args.ood_yaml = args.ood_yaml or args.data_dir / "ood.yaml"
    data_yaml = args.data_dir / "dataset.yaml"
    required = [data_yaml, args.ood_yaml, args.data_dir / "images" / "val"]
    required += [args.models_dir / f"{name}.pt" for name in args.candidates]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        sys.exit("Faltan archivos: " + ", ".join(missing) + ". Prepara los datos con "
                 "src/prepare_dataset.py y copia los pesos entrenados a la carpeta de modelos.")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    return data_yaml.resolve()


def hardware_info():
    """Equipo donde se midió la latencia: sin él, los milisegundos no se pueden comparar."""
    return {"cpu": get_cpu_info(), "logical_cores": os.cpu_count(), "os": platform.platform(),
            "python": platform.python_version(), "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(), "onnxruntime": onnxruntime.__version__,
            "ultralytics": ultralytics.__version__}


def latency_images(data_dir):
    """Las primeras imágenes de val en orden fijo, ya leídas para no medir el disco."""
    paths = sorted((data_dir / "images" / "val").glob("*.jpg"))[:WARMUP_IMAGES + LATENCY_IMAGES]
    if not paths:
        sys.exit(f"No hay imágenes .jpg en {data_dir / 'images' / 'val'}.")
    # Con menos imágenes que las requeridas (prueba corta) se repiten en ciclo.
    images = [cv2.imread(str(path)) for path in paths]
    return list(itertools.islice(itertools.cycle(images), WARMUP_IMAGES + LATENCY_IMAGES))


def measure_latency(model, images, imgsz):
    """Mediana y p95 de ms por imagen del ciclo completo de predict (pre, red y NMS)."""
    times = []
    for image in images:
        start = time.perf_counter()
        model.predict(image, imgsz=imgsz, device="cpu", verbose=False)
        times.append((time.perf_counter() - start) * 1000)
    times = times[WARMUP_IMAGES:]  # el calentamiento carga la sesión y las cachés
    return round(statistics.median(times), 2), round(float(np.percentile(times, 95)), 2)


def validate(weights, data_yaml, split, imgsz, run_name, **overrides):
    """Métricas de Ultralytics en un split; batch 1 porque el ONNX exportado es de lote fijo."""
    settings = {"plots": False, **overrides}
    return YOLO(weights, task="detect").val(
        data=str(data_yaml), split=split, imgsz=imgsz, batch=1, device="cpu", verbose=False,
        project=str(EVALUATE_RUNS_DIR.resolve()), name=run_name, exist_ok=True, **settings)


def per_class_metrics(box):
    """Precisión, recall, F1, mAP50 y mAP50-95 por clase presente en el split."""
    result = {}
    for i, class_id in enumerate(box.ap_class_index):
        precision, recall, map50, map50_95 = box.class_result(i)
        result[CLASS_NAMES[int(class_id)]] = {
            "precision": float(precision), "recall": float(recall), "f1": float(box.f1[i]),
            "map50": float(map50), "map50_95": float(map50_95)}
    return result


def macro_metrics(per_class):
    """Promedio simple entre clases: cada clase pesa igual, sin importar cuántas cajas tenga."""
    keys = ["precision", "recall", "f1", "map50", "map50_95"]
    return {key: float(np.mean([m[key] for m in per_class.values()])) for key in keys}


def priority_recall(per_class):
    """Promedio del recall de las clases vulnerables presentes en val (criterio de selección)."""
    values = [per_class[c]["recall"] for c in PRIORITY_RECALL_CLASSES if c in per_class]
    return float(np.mean(values)) if values else float("nan")


def comparison_row(name, fmt, weights, params, latency, metrics, imgsz):
    per_class = per_class_metrics(metrics.box)
    recall = {c: per_class.get(c, {}).get("recall", float("nan")) for c in PRIORITY_RECALL_CLASSES}
    return {"candidate": name, "format": fmt, "imgsz": imgsz,
            "size_mb": round(weights.stat().st_size / 2**20, 2), "params": params,
            "map50_val": round(float(metrics.box.map50), 4),
            "map50_95_val": round(float(metrics.box.map), 4),
            "recall_person_val": round(recall["person"], 4),
            "recall_bicycle_val": round(recall["bicycle"], 4),
            "priority_recall_val": round(priority_recall(per_class), 4),
            "latency_median_ms": latency[0], "latency_p95_ms": latency[1], "selected": False}


def candidate_rows(name, args, data_yaml, images):
    """Exporta un candidato a ONNX y mide .pt y ONNX con las mismas imágenes de val."""
    pt_path = args.models_dir / f"{name}.pt"
    model = YOLO(pt_path)
    params = sum(p.numel() for p in model.model.parameters())
    onnx_path = Path(model.export(format="onnx", imgsz=args.imgsz, simplify=True, device="cpu"))
    rows = []
    for fmt, weights in (("pt", pt_path), ("onnx", onnx_path)):
        print(f"{name} ({fmt}): midiendo latencia en {len(images) - WARMUP_IMAGES} imágenes")
        latency = measure_latency(YOLO(weights, task="detect"), images, args.imgsz)
        metrics = validate(weights, data_yaml, "val", args.imgsz, f"{name}_{fmt}_val")
        rows.append(comparison_row(name, fmt, weights, params, latency, metrics, args.imgsz))
    return rows


def select_winner(rows):
    """Entre los ONNX que cumplen la latencia, el de mayor recall de person y bicycle en val."""
    eligible = [r for r in rows if r["format"] == "onnx"
                and r["latency_median_ms"] <= MAX_LATENCY_MS]
    if not eligible:
        return None
    # Un recall indefinido (clase ausente en val, solo en la prueba corta) nunca gana.
    winner = max(eligible, key=lambda r: np.nan_to_num(r["priority_recall_val"], nan=-1.0))
    winner["selected"] = True
    return winner["candidate"]


def check_export_gap(rows):
    """Aviso si exportar a ONNX cambió el mAP de val más de lo tolerado (verificación de T4)."""
    for name in dict.fromkeys(r["candidate"] for r in rows):
        pt, onnx = (next(r for r in rows if r["candidate"] == name and r["format"] == f)
                    for f in ("pt", "onnx"))
        gap = abs(pt["map50_95_val"] - onnx["map50_95_val"])
        status = "OK" if gap <= MAX_PT_ONNX_MAP_GAP else "AVISO: supera la tolerancia"
        print(f"{name}: diferencia de mAP50-95 entre .pt y ONNX = {gap:.4f} ({status})")


def write_csv(rows, path):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(data, path):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def confusion_figure(weights, data_yaml, imgsz, figures_dir):
    """Matriz de confusión de test al umbral de uso; devuelve sus conteos."""
    metrics = validate(weights, data_yaml, "test", imgsz, "test_confusion",
                       conf=CONFUSION_CONFIDENCE, plots=True)
    shutil.copyfile(Path(metrics.save_dir) / "confusion_matrix_normalized.png",
                    figures_dir / "confusion_matrix_test.png")
    return {"confidence": CONFUSION_CONFIDENCE, "labels": CLASS_NAMES + ["background"],
            "matrix": metrics.confusion_matrix.matrix.astype(int).tolist()}


def evaluate_split(weights, data_yaml, imgsz, run_name):
    """Métricas por clase y macro del ONNX elegido; se llama una sola vez por split."""
    metrics = validate(weights, data_yaml, "test", imgsz, run_name)
    per_class = per_class_metrics(metrics.box)
    instances = {CLASS_NAMES[i]: int(n) for i, n in enumerate(metrics.nt_per_class)}
    return {"weights": weights.name, "imgsz": imgsz, "data": data_yaml.parent.name,
            "instances": instances, "per_class": per_class, "macro": macro_metrics(per_class),
            "map50": float(metrics.box.map50), "map50_95": float(metrics.box.map)}


def compare_candidates(args, data_yaml):
    """Filas de comparison.csv y nombre del ganador (None si ninguno cumple la latencia)."""
    images = latency_images(args.data_dir)
    rows = [row for name in args.candidates for row in candidate_rows(name, args, data_yaml, images)]
    winner = select_winner(rows)
    write_csv(rows, args.results_dir / "comparison.csv")
    check_export_gap(rows)
    return winner


def main():
    args = parse_args()
    data_yaml = validate_paths(args)
    write_json({**hardware_info(), "imgsz": args.imgsz},
               args.results_dir / "hardware.json")
    winner = compare_candidates(args, data_yaml)
    if winner is None:
        lower = [s for s in IMAGE_SIZE_LADDER if s < args.imgsz]
        hint = (f"con autorización del autor, repite con --imgsz {lower[0]}" if lower
                else "ya es el último peldaño de la escalera: se declara el riesgo")
        sys.exit(f"Ningún candidato cumple {MAX_LATENCY_MS} ms en ONNX a {args.imgsz} px; {hint}. "
                 "Test y OOD no se evaluaron.")
    best = args.models_dir / "best.onnx"
    shutil.copyfile(args.models_dir / f"{winner}.onnx", best)
    print(f"Ganador: {winner} -> {best}. Evaluando test y OOD una sola vez.")
    test = {"selected": winner, **evaluate_split(best, data_yaml, args.imgsz, "test"),
            "confusion_matrix": confusion_figure(best, data_yaml, args.imgsz, args.figures_dir)}
    write_json(test, args.results_dir / "test_metrics.json")
    ood = {"selected": winner, **evaluate_split(best, args.ood_yaml.resolve(), args.imgsz, "ood")}
    write_json(ood, args.results_dir / "ood_metrics.json")
    print(f"test mAP50-95 = {test['map50_95']:.4f}; OOD mAP50-95 = {ood['map50_95']:.4f}; "
          f"resultados en {args.results_dir}")


if __name__ == "__main__":
    main()
