"""Entrena los candidatos YOLO sobre el conjunto preparado y guarda sus artefactos.

Reanuda una corrida cortada desde `weights/last.pt` y omite las que ya tienen
`done.json`, porque en Colab gratuito la sesión puede cerrarse a medio entrenar.
Con `--finalize-cut` no entrena: cierra una corrida que se decidió no reanudar.
Se ejecuta desde la raíz del repositorio.
"""

import argparse
import csv
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils.torch_utils import strip_optimizer

from config import (
    BATCH, CANDIDATES, EPOCHS, EVAL_RESULTS_DIR, IMAGE_SIZE, MODELS_DIR, PATIENCE,
    PROCESSED_DATA_DIR, RUNS_DIR, SEED, WEIGHT_DECAY, WORKERS,
)

EVALUATE_SCRIPT = Path("src/evaluate.py")
# Campos del entorno que --finalize-cut copia de otro _training.json de la misma sesión:
# la corrida cortada no llegó a registrarlos, y el equipo local no es donde entrenó.
ENVIRONMENT_KEYS = ["device", "python", "torch", "ultralytics", "commit"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=CANDIDATES,
                        help="candidato a entrenar (por defecto, todos)")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR,
                        help="carpeta con dataset.yaml")
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                        help="máximo de épocas (al reanudar manda el valor de la corrida original)")
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu",
                        help="GPU (0) o cpu; por defecto, la GPU si hay CUDA")
    parser.add_argument("--output-dir", type=Path, default=RUNS_DIR,
                        help="carpeta de las corridas de Ultralytics")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("."),
                        help="raíz donde se copian models/ y eval/results/")
    parser.add_argument("--evaluate", action="store_true",
                        help=f"al terminar, ejecuta {EVALUATE_SCRIPT}")
    parser.add_argument("--finalize-cut", metavar="MOTIVO",
                        help="no entrena: guarda los artefactos de --model desde su best.pt "
                             "y declara el corte con este motivo")
    parser.add_argument("--env-from", type=Path,
                        help="con --finalize-cut, _training.json de la misma sesión del que "
                             "se copia el entorno")
    return parser.parse_args()


def validate_paths(args):
    if not Path("src/config.py").is_file():
        sys.exit("Ejecuta el script desde la raíz del repositorio.")
    data_yaml = args.data_dir / "dataset.yaml"
    if not data_yaml.is_file():
        sys.exit(f"No existe {data_yaml}. Prepara el conjunto con src/prepare_dataset.py "
                 "o descomprime el bundle de train y val.")
    if args.epochs < 1:
        sys.exit("--epochs debe ser 1 o más.")
    if args.evaluate and not EVALUATE_SCRIPT.is_file():
        sys.exit(f"No existe {EVALUATE_SCRIPT}: la evaluación se implementa en T4.")
    return data_yaml.resolve()


def train_candidate(name, data_yaml, args):
    """Entrena un candidato, o reanuda su corrida si quedó a medias, y devuelve su carpeta."""
    run_dir = (args.output_dir / name).resolve()
    last = run_dir / "weights" / "last.pt"
    if last.is_file():
        model = YOLO(last)
        # Un last.pt terminado tiene epoch -1; con resume=True Ultralytics empezaría
        # un entrenamiento nuevo encima, así que solo se reanuda uno incompleto.
        if model.ckpt.get("epoch", -1) < 0:
            print(f"{name}: el entrenamiento ya había terminado en {run_dir}")
            return run_dir
        print(f"{name}: reanudando desde {last}")
        model.train(resume=True, data=str(data_yaml), device=args.device, workers=WORKERS)
        return run_dir
    YOLO(f"{name}.pt").train(
        data=str(data_yaml), epochs=args.epochs, imgsz=IMAGE_SIZE, batch=BATCH,
        workers=WORKERS, patience=PATIENCE, weight_decay=WEIGHT_DECAY, seed=SEED,
        deterministic=True, device=args.device, project=str(run_dir.parent), name=name,
        exist_ok=True)
    return run_dir


def training_minutes(results_csv):
    """Minutos totales de entrenamiento, épocas y número de reanudaciones.

    La columna `time` de Ultralytics cuenta segundos desde el inicio de cada sesión
    y vuelve a empezar al reanudar: se suma el último valor de cada tramo.
    """
    with results_csv.open(newline="", encoding="utf-8") as f:
        rows = [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(f)]
    if not rows or "time" not in rows[0]:
        sys.exit(f"{results_csv} no trae la columna `time` de Ultralytics.")
    seconds, previous, resumes = 0.0, 0.0, 0
    for row in rows:
        current = float(row["time"])
        if current < previous:  # el reloj se reinició: hubo una reanudación
            seconds += previous
            resumes += 1
        previous = current
    seconds += previous
    # Épocas distintas y no filas: si la sesión se cortó tras escribir una fila y antes
    # de guardar last.pt, esa época se repite al reanudar.
    epochs = len({int(float(row["epoch"])) for row in rows})
    return round(seconds / 60, 2), epochs, resumes


def git_commit():
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "PENDIENTE"


def environment_info(device):
    gpu = torch.cuda.get_device_name(0) if device != "cpu" and torch.cuda.is_available() else "cpu"
    return {"device": gpu, "python": platform.python_version(), "torch": torch.__version__,
            "ultralytics": ultralytics.__version__, "commit": git_commit()}


def save_artifacts(name, run_dir, artifacts_dir, environment, cut_reason=None):
    """Copia pesos y resultados con la estructura del repositorio y marca la corrida como hecha."""
    models_dir, results_dir = artifacts_dir / MODELS_DIR, artifacts_dir / EVAL_RESULTS_DIR
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    best, weights = run_dir / "weights" / "best.pt", models_dir / f"{name}.pt"
    if cut_reason:
        # Ultralytics quita el optimizador solo al terminar normalmente; en una corrida
        # cortada best.pt lo conserva y pesa varias veces más.
        strip_optimizer(best, str(weights))
    else:
        shutil.copyfile(best, weights)
    shutil.copyfile(run_dir / "results.csv", results_dir / f"{name}_results.csv")
    shutil.copyfile(run_dir / "args.yaml", results_dir / f"{name}_args.yaml")
    minutes, epochs, resumes = training_minutes(run_dir / "results.csv")
    info = {"candidate": name, **environment, "minutes": minutes,
            "epochs_completed": epochs, "resumes": resumes}
    if cut_reason:
        info.update(cut_at_epoch=epochs, cut_reason=cut_reason)
    text = json.dumps(info, indent=2, ensure_ascii=False) + "\n"
    (results_dir / f"{name}_training.json").write_text(text, encoding="utf-8")
    # done.json se escribe al final: solo existe si los artefactos ya se copiaron.
    (run_dir / "done.json").write_text(text, encoding="utf-8")
    print(f"{name}: {epochs} épocas, {minutes} min, {resumes} reanudaciones; "
          f"artefactos en {artifacts_dir.resolve()}")


def finalize_cut(args):
    """Cierra una corrida cortada que se decidió no reanudar: nunca abre last.pt."""
    if not Path("src/config.py").is_file():
        sys.exit("Ejecuta el script desde la raíz del repositorio.")
    if not args.model or not args.env_from or not args.env_from.is_file():
        sys.exit("--finalize-cut requiere --model y un --env-from existente.")
    run_dir = (args.output_dir / args.model).resolve()
    if (run_dir / "done.json").is_file():
        sys.exit(f"{args.model}: ya tiene {run_dir / 'done.json'}; no se repite el cierre.")
    required = [run_dir / "weights" / "best.pt", run_dir / "results.csv", run_dir / "args.yaml"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        sys.exit("Faltan archivos: " + ", ".join(missing))
    try:
        source = json.loads(args.env_from.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        sys.exit(f"{args.env_from} no es un JSON válido.")
    if not isinstance(source, dict) or any(key not in source for key in ENVIRONMENT_KEYS):
        sys.exit(f"{args.env_from} no trae los campos {', '.join(ENVIRONMENT_KEYS)}.")
    environment = {key: source[key] for key in ENVIRONMENT_KEYS}
    save_artifacts(args.model, run_dir, args.artifacts_dir, environment, args.finalize_cut)


def main():
    args = parse_args()
    if args.finalize_cut:
        finalize_cut(args)
        return
    data_yaml = validate_paths(args)
    for name in [args.model] if args.model else CANDIDATES:
        run_dir = (args.output_dir / name).resolve()
        if (run_dir / "done.json").is_file():
            print(f"{name}: omitido, ya tiene {run_dir / 'done.json'}")
            continue
        run_dir = train_candidate(name, data_yaml, args)
        save_artifacts(name, run_dir, args.artifacts_dir, environment_info(args.device))
    if args.evaluate:
        sys.exit(subprocess.run([sys.executable, str(EVALUATE_SCRIPT)]).returncode)


if __name__ == "__main__":
    main()
