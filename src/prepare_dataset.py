"""Convierte MIO-TCD Localization al formato YOLO con las 4 clases del proyecto.

Selecciona el subconjunto, agrupa cuadros de una misma escena para que no crucen
splits, reparte en train/val/test, arma el conjunto OOD de COCO y empaqueta.
Se ejecuta desde la raíz del repositorio.
"""

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from config import (
    CALIBRATION_POOL_SIZE, CATEGORY_TO_CLASS, CLASS_NAMES, COCO_IMAGES_URL, COCO_ROOT,
    COCO_TO_CLASS, DATA_LICENSE_FILE, MIOTCD_ROOT, NIGHT_BRIGHTNESS_THRESHOLD, OOD_MIN_SIZE,
    OOD_REQUIRED_CATEGORY, OOD_SIZE, OVERSAMPLE_CLASSES, OVERSAMPLE_FACTOR, PRIORITY_CLASSES,
    PROCESSED_DATA_DIR, SCENE_SIMILARITY_THRESHOLD, SEED, SMOKE_DATA_DIR, SPLIT_METADATA,
    SPLIT_SIZES, SUBSET_SHA256, SUBSET_URL,
)

# Ruta dentro del TAR extraído en data/raw/miotcd/ (medida en T1a).
MIOTCD_DIR = MIOTCD_ROOT / "miotcd" / "MIO-TCD-Localization"
FINGERPRINT_CACHE = PROCESSED_DATA_DIR / "cache" / "fingerprints.npz"
CALIBRATION_DIR = PROCESSED_DATA_DIR / "calibration"
COCO_ZIP = COCO_ROOT / "annotations_trainval2017.zip"
REVISIONS_CSV = Path("docs/revision_etiquetas.csv")
BUNDLE_PATH = Path("data/miotcd_trainval.zip")
PACKAGE_PATH = Path("data/miotcd_subset.zip")
# Las anotaciones de COCO son CC BY 4.0, que exige atribución en cada copia: el paquete
# incluye las etiquetas OOD derivadas de ellas y, por eso, también este aviso.
COCO_LICENSE_FILE = Path("docs/COCO_LICENSE.md")
# Lado de la miniatura de la huella: basta para reconocer el fondo de una cámara fija
# e ignora los vehículos pequeños que cambian entre cuadros.
FINGERPRINT_SIZE = 32
SPLITS = ["train", "val", "test"]
METADATA_FIELDS = ["split", "name", "scene_group", "resolution", "lighting"] + [
    f"n_{c}" for c in CLASS_NAMES]
# Rangos que se muestran en los mosaicos de calibración.
CANDIDATE_THRESHOLDS = [0.80, 0.85, 0.90, 0.95]
SIMILARITY_BINS = [(0.0, 0.70), (0.70, 0.80), (0.80, 0.85), (0.85, 0.90), (0.90, 0.95), (0.95, 1.01)]
BRIGHTNESS_BINS = [(0, 40), (40, 60), (60, 80), (80, 100), (100, 120), (120, 256)]
PAIRS_PER_BIN = 8


def read_annotations(csv_path):
    """Lee gt_train.csv: sin encabezado, `image_id,category,x1,y1,x2,y2`."""
    boxes_by_image = defaultdict(list)
    with csv_path.open(newline="") as f:
        for image_id, category, *coords in csv.reader(f):
            boxes_by_image[image_id].append((category, *map(float, coords)))
    return boxes_by_image


def map_and_clip(boxes, width, height, discards):
    """Devuelve `(class_id, x1, y1, x2, y2)` de las cajas objetivo, recortadas a la imagen.

    Las categorías fuera del mapeo se ignoran y las cajas que quedan sin área tras
    el recorte se descartan; ambos casos se cuentan en `discards` para reportarlos.
    """
    kept = []
    for category, x1, y1, x2, y2 in boxes:
        if category not in CATEGORY_TO_CLASS:
            discards["ignored_category"] += 1
            continue
        x1, x2 = max(0.0, x1), min(float(width), x2)
        y1, y2 = max(0.0, y1), min(float(height), y2)
        if x2 <= x1 or y2 <= y1:
            discards["zero_area"] += 1
            continue
        class_id = CLASS_NAMES.index(CATEGORY_TO_CLASS[category])
        kept.append((class_id, x1, y1, x2, y2))
    return kept


def to_yolo_line(box, width, height):
    """Formato YOLO: clase y centro, ancho y alto normalizados a [0, 1]."""
    class_id, x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
    w, h = (x2 - x1) / width, (y2 - y1) / height
    return f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def has_class(boxes, class_names):
    return any(CATEGORY_TO_CLASS.get(box[0]) in class_names for box in boxes)


def select_pool(boxes_by_image, total, seed):
    """Todas las imágenes con una clase prioritaria, y el resto al azar hasta `total`."""
    names = sorted(boxes_by_image)
    priority = [n for n in names if has_class(boxes_by_image[n], PRIORITY_CLASSES)]
    if len(priority) > total:
        sys.exit(f"Hay {len(priority)} imágenes prioritarias y el subconjunto es de {total}.")
    chosen = set(priority)
    rest = [n for n in names if n not in chosen]
    random.Random(seed).shuffle(rest)
    return sorted(priority + rest[:total - len(priority)]), len(priority)


def limit_pool(pool, limit, seed):
    """Muestra con semilla de `limit` imágenes del subconjunto, con tamaños proporcionales."""
    if not 0 < limit <= len(pool):
        sys.exit(f"--limit debe estar entre 1 y {len(pool)}.")
    shuffled = list(pool)
    random.Random(seed).shuffle(shuffled)
    total = sum(SPLIT_SIZES.values())
    sizes = {s: round(SPLIT_SIZES[s] * limit / total) for s in ("val", "test")}
    sizes = {"train": limit - sizes["val"] - sizes["test"], **sizes}
    return sorted(shuffled[:limit]), sizes


def image_features(path):
    """Huella, tamaño `(ancho, alto)` y brillo medio de una imagen, con una sola lectura.

    La huella es una miniatura gris, desenfocada y normalizada (media 0, norma 1):
    así el producto punto entre dos huellas es su correlación, que tolera cambios
    globales de brillo entre cuadros de la misma cámara. El brillo se mide sobre la
    imagen completa, antes de normalizar, porque sirve para separar día y noche.
    """
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"No se pudo leer la imagen {path}")
    height, width = gray.shape
    size = (FINGERPRINT_SIZE, FINGERPRINT_SIZE)
    thumb = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    vector = cv2.GaussianBlur(thumb, (3, 3), 0).astype(np.float32).ravel()
    vector -= vector.mean()
    norm = np.linalg.norm(vector)
    vector = vector / norm if norm > 0 else vector
    return vector, (width, height), float(gray.mean())


def save_feature_cache(cache, cache_path):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    names = sorted(cache)
    np.savez(cache_path, names=np.array(names),
             vectors=np.stack([cache[n][0] for n in names]),
             sizes=np.array([cache[n][1] for n in names]),
             brightness=np.array([cache[n][2] for n in names]))


def read_feature_cache(cache_path):
    if not cache_path.is_file():
        return {}
    data = np.load(cache_path)
    rows = zip(data["names"].tolist(), data["vectors"], data["sizes"].tolist(),
               data["brightness"].tolist())
    return {name: (vector, tuple(size), b) for name, vector, size, b in rows}


def load_features(names, image_dir, cache_path=FINGERPRINT_CACHE):
    """Huellas, tamaños y brillo en el orden de `names`, con caché porque leer miles de JPG tarda.

    La caché se guarda cada 2000 imágenes para poder reanudar si el proceso se corta.
    """
    cache = read_feature_cache(cache_path)
    missing = [n for n in names if n not in cache]
    for i, name in enumerate(missing, 1):
        cache[name] = image_features(image_dir / f"{name}.jpg")
        if i % 2000 == 0 or i == len(missing):
            print(f"  huellas: {i}/{len(missing)}", flush=True)
            save_feature_cache(cache, cache_path)
    vectors = np.stack([cache[n][0] for n in names])
    return vectors, [cache[n][1] for n in names], [cache[n][2] for n in names]


def similar_pairs(vectors, threshold, block_size=1024):
    """Pares (i, j) con i < j y similitud >= umbral, por bloques para acotar la memoria."""
    for start in range(0, len(vectors), block_size):
        sims = vectors[start:start + block_size] @ vectors.T
        rows, cols = np.nonzero(sims >= threshold)
        rows += start
        keep = rows < cols
        yield from zip(rows[keep].tolist(), cols[keep].tolist())


def find_root(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]  # compresión de camino: mantiene los árboles bajos
        i = parent[i]
    return i


def indices_by_resolution(resolutions):
    by_resolution = defaultdict(list)
    for i, resolution in enumerate(resolutions):
        by_resolution[resolution].append(i)
    return by_resolution.values()


def group_scenes(vectors, resolutions, threshold):
    """Grupo de escena por imagen (índice de su raíz en union-find).

    Solo se comparan imágenes de la misma resolución: dos cuadros de una misma
    cámara fija comparten resolución, y así se evita la matriz de similitud completa.
    """
    parent = list(range(len(vectors)))
    for indices in indices_by_resolution(resolutions):
        for i, j in similar_pairs(vectors[indices], threshold):
            root_i, root_j = find_root(parent, indices[i]), find_root(parent, indices[j])
            parent[max(root_i, root_j)] = min(root_i, root_j)
    return [find_root(parent, i) for i in range(len(vectors))]


def assign_splits(group_ids, split_sizes, seed):
    """Asigna grupos completos, de mayor a menor, al split al que más imágenes le faltan.

    Así ningún grupo de escena cruza splits y los tamaños quedan cerca del objetivo.
    Se usa el déficit absoluto, no el relativo, para que los grupos grandes caigan en
    train y val y test se formen con muchas escenas pequeñas y distintas.
    Los empates de tamaño se ordenan al azar con la semilla.
    """
    members = defaultdict(list)
    for i, group in enumerate(group_ids):
        members[group].append(i)
    order = sorted(members)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda g: -len(members[g]))  # sort estable: conserva el azar en empates
    filled = dict.fromkeys(split_sizes, 0)
    split_of = [None] * len(group_ids)
    for group in order:
        split = max(split_sizes, key=lambda s: split_sizes[s] - filled[s])
        for i in members[group]:
            split_of[i] = split
        filled[split] += len(members[group])
    return split_of


def check_no_leakage(group_ids, split_of):
    first_split = {}
    for group, split in zip(group_ids, split_of):
        assert first_split.setdefault(group, split) == split, f"El grupo {group} cruza splits"


def nearest_similarity(vectors, resolutions, block_size=1024):
    """Similitud con la imagen más parecida de la misma resolución, y el índice de esta."""
    best = np.full(len(vectors), -1.0, dtype=np.float32)
    best_index = np.arange(len(vectors))
    for indices in indices_by_resolution(resolutions):
        indices = np.array(indices)
        group = vectors[indices]
        for start in range(0, len(group), block_size):
            sims = group[start:start + block_size] @ group.T
            rows = np.arange(len(sims))
            sims[rows, start + rows] = -1.0  # una imagen no cuenta como su propia vecina
            block = indices[start:start + block_size]
            best[block] = sims.max(axis=1)
            best_index[block] = indices[sims.argmax(axis=1)]
    return best, best_index


def thumbnail(path, label, size):
    image = cv2.resize(cv2.imread(str(path)), size, interpolation=cv2.INTER_AREA)
    cv2.putText(image, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    return image


def save_pair_mosaics(names, image_dir, best, best_index, out_dir):
    """Un PNG por rango de similitud: cada fila es una imagen y su vecina más parecida."""
    rng = random.Random(SEED)
    for low, high in SIMILARITY_BINS:
        members = [i for i in range(len(names)) if low <= best[i] < high]
        sample = sorted(rng.sample(members, min(PAIRS_PER_BIN, len(members))))
        print(f"  similitud {low:.2f}-{high:.2f}: {len(members)} imágenes")
        if not sample:
            continue
        rows = [np.hstack([
            thumbnail(image_dir / f"{names[i]}.jpg", f"{names[i]}  {best[i]:.3f}", (360, 240)),
            thumbnail(image_dir / f"{names[best_index[i]]}.jpg", names[best_index[i]], (360, 240)),
        ]) for i in sample]
        cv2.imwrite(str(out_dir / f"pares_{low:.2f}-{high:.2f}.png"), np.vstack(rows))


def save_brightness_mosaic(names, image_dir, brightness, out_dir, per_bin=6):
    """Un PNG con una fila por rango de brillo, para fijar el umbral de noche a la vista."""
    rng, rows, size = random.Random(SEED), [], (240, 160)
    for low, high in BRIGHTNESS_BINS:
        members = [i for i in range(len(names)) if low <= brightness[i] < high]
        sample = sorted(rng.sample(members, min(per_bin, len(members))))
        print(f"  brillo {low}-{high}: {len(members)} imágenes")
        tiles = [thumbnail(image_dir / f"{names[i]}.jpg", f"{brightness[i]:.0f}", size)
                 for i in sample]
        tiles += [np.zeros((size[1], size[0], 3), np.uint8)] * (per_bin - len(tiles))
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(out_dir / "brillo.png"), np.vstack(rows))


def calibrate(boxes_by_image, selected, image_dir):
    """Imprime y guarda lo necesario para fijar los umbrales de escena y de noche.

    Usa imágenes de gt_train que no entran al subconjunto: comparten cámaras con las
    seleccionadas, pero nunca serán val ni test, así que el test no decide nada.
    """
    names = sorted(set(boxes_by_image) - set(selected))
    random.Random(SEED).shuffle(names)
    names = sorted(names[:CALIBRATION_POOL_SIZE])
    vectors, sizes, brightness = load_features(names, image_dir)
    best, best_index = nearest_similarity(vectors, sizes)
    percentiles = [5, 25, 50, 75, 95]
    print(f"Pool de calibración: {len(names)} imágenes no seleccionadas")
    print(f"Similitud al vecino más cercano, p{percentiles}: {np.percentile(best, percentiles).round(3)}")
    for threshold in CANDIDATE_THRESHOLDS:
        group_sizes = sorted(Counter(group_scenes(vectors, sizes, threshold)).values(), reverse=True)
        print(f"  umbral {threshold:.2f}: {len(group_sizes)} grupos, "
              f"{group_sizes.count(1)} imágenes solas, mayores {group_sizes[:5]}")
    print(f"Brillo medio, p{percentiles}: {np.percentile(brightness, percentiles).round(1)}")
    CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
    save_pair_mosaics(names, image_dir, best, best_index, CALIBRATION_DIR)
    save_brightness_mosaic(names, image_dir, brightness, CALIBRATION_DIR)
    print(f"Mosaicos en {CALIBRATION_DIR}")


def lighting(brightness):
    if NIGHT_BRIGHTNESS_THRESHOLD is None:
        sys.exit("Falta fijar NIGHT_BRIGHTNESS_THRESHOLD en config.py (ver --calibrate).")
    return "night" if brightness < NIGHT_BRIGHTNESS_THRESHOLD else "day"


def class_index(class_name):
    if class_name not in CLASS_NAMES:
        sys.exit(f"revision_etiquetas.csv: clase desconocida {class_name!r}")
    return CLASS_NAMES.index(class_name)


def apply_revision(labels_by_name, row):
    name, action = Path(row["image_name"]).stem, row["action"]
    if name not in labels_by_name:
        sys.exit(f"revision_etiquetas.csv: la imagen {name} no está en el subconjunto")
    boxes = labels_by_name[name]
    if action == "add":
        x1, y1, x2, y2 = (float(row[k]) for k in ("x1", "y1", "x2", "y2"))
        if x2 <= x1 or y2 <= y1:
            sys.exit(f"revision_etiquetas.csv: caja sin área en {name}")
        boxes.append((class_index(row["class_name"]), x1, y1, x2, y2))
        return
    index = int(row["box_index"])
    if not 0 <= index < len(boxes):
        sys.exit(f"revision_etiquetas.csv: {name} no tiene la caja {index}")
    if action == "delete":
        del boxes[index]
    elif action == "change_class":
        boxes[index] = (class_index(row["class_name"]), *boxes[index][1:])
    else:
        sys.exit(f"revision_etiquetas.csv: acción desconocida {action!r}")


def apply_revisions(labels_by_name, csv_path, only_present=False):
    """Aplica las correcciones de la revisión manual, antes del sobremuestreo.

    `box_index` es la posición de la caja en la conversión original. Por eso se
    cambian clases primero, luego se borra de mayor a menor índice (así un borrado
    no mueve los índices pendientes) y al final se agregan cajas nuevas.
    Con `only_present` se omiten las imágenes que no están en el subconjunto: la
    prueba corta no incluye todas las revisadas, y en la corrida completa una imagen
    ausente sigue siendo un error (un nombre mal escrito en el CSV).
    """
    if not csv_path.is_file():
        print(f"Sin revisiones de etiquetas: no existe {csv_path}")
        return Counter()
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["action"] != "none"]
    if only_present:
        kept = [r for r in rows if Path(r["image_name"]).stem in labels_by_name]
        print(f"Prueba corta: se omiten {len(rows) - len(kept)} revisiones de imágenes ausentes")
        rows = kept
    order = {"change_class": 0, "delete": 1, "add": 2}
    rows.sort(key=lambda r: (order.get(r["action"], 3), -int(r["box_index"] or 0)))
    for row in rows:
        apply_revision(labels_by_name, row)
    return Counter(r["action"] for r in rows)


def build_splits(pool, image_dir, split_sizes):
    """Huellas, grupos de escena y split de cada imagen del subconjunto, sin fuga."""
    vectors, sizes, brightness = load_features(pool, image_dir)
    roots = group_scenes(vectors, sizes, SCENE_SIMILARITY_THRESHOLD)
    groups = [pool[r] for r in roots]  # nombre de la imagen raíz: estable entre corridas
    group_sizes = sorted(Counter(groups).values(), reverse=True)
    print(f"Grupos de escena: {len(group_sizes)}; los 5 mayores: {group_sizes[:5]}")
    split_of = assign_splits(groups, split_sizes, SEED)
    check_no_leakage(groups, split_of)
    print("Sin fuga: ningún grupo de escena cruza splits.")
    return {name: {"split": split, "scene_group": group, "size": size, "brightness": b}
            for name, split, group, size, b in zip(pool, split_of, groups, sizes, brightness)}


def map_labels(info, boxes_by_image):
    discards = Counter()
    labels = {name: map_and_clip(boxes_by_image[name], *item["size"], discards)
              for name, item in info.items()}
    return labels, discards


def reset_dir(folder):
    if folder.exists():
        shutil.rmtree(folder)  # sin restos de una corrida anterior
    folder.mkdir(parents=True)


def write_label(path, boxes, width, height):
    lines = [to_yolo_line(box, width, height) for box in boxes]
    path.write_text("".join(f"{line}\n" for line in lines), newline="\n")


def write_split(output_dir, split, names, info, labels, image_dir):
    """Copia los JPG y escribe una etiqueta YOLO por imagen, vacía si no tiene objetos."""
    image_out, label_out = output_dir / "images" / split, output_dir / "labels" / split
    reset_dir(image_out)
    reset_dir(label_out)
    for name in names:
        shutil.copyfile(image_dir / f"{name}.jpg", image_out / f"{name}.jpg")
        write_label(label_out / f"{name}.txt", labels[name], *info[name]["size"])


def write_train_list(output_dir, train_names, labels):
    """train.txt con rutas `./` (Ultralytics las resuelve junto al .txt) y sobremuestreo."""
    oversample_ids = {CLASS_NAMES.index(c) for c in OVERSAMPLE_CLASSES}
    lines, repeated = [], 0
    for name in train_names:
        copies = OVERSAMPLE_FACTOR if any(b[0] in oversample_ids for b in labels[name]) else 1
        repeated += copies > 1
        lines += [f"./images/train/{name}.jpg"] * copies
    (output_dir / "train.txt").write_text("".join(f"{l}\n" for l in lines), newline="\n")
    return len(lines), repeated


def yaml_text(train, val, test=None):
    """YAML de Ultralytics sin `path`: así las rutas se resuelven junto al propio YAML."""
    data = {"train": train, "val": val}
    if test:
        data["test"] = test
    data["names"] = dict(enumerate(CLASS_NAMES))
    return yaml.safe_dump(data, sort_keys=False)


def metadata_row(split, name, scene_group, size, brightness, boxes):
    counts = Counter(CLASS_NAMES[box[0]] for box in boxes)
    return {"split": split, "name": name, "scene_group": scene_group,
            "resolution": f"{size[0]}x{size[1]}", "lighting": lighting(brightness),
            **{f"n_{c}": counts[c] for c in CLASS_NAMES}}


def write_dataset(output_dir, info, labels, image_dir):
    """Escribe los tres splits, train.txt y dataset.yaml; devuelve las filas de metadatos."""
    rows = []
    for split in SPLITS:
        names = sorted(n for n, item in info.items() if item["split"] == split)
        write_split(output_dir, split, names, info, labels, image_dir)
        rows += [metadata_row(split, n, info[n]["scene_group"], info[n]["size"],
                              info[n]["brightness"], labels[n]) for n in names]
    train_names = [r["name"] for r in rows if r["split"] == "train"]
    lines, repeated = write_train_list(output_dir, train_names, labels)
    print(f"train.txt: {lines} líneas; {repeated} imágenes repetidas x{OVERSAMPLE_FACTOR}")
    (output_dir / "dataset.yaml").write_text(
        yaml_text("train.txt", "images/val", "images/test"), newline="\n")
    return rows


def write_metadata(rows, path):
    order = {split: i for i, split in enumerate(SPLITS + ["ood"])}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (order[r["split"]], r["name"])))


def read_metadata(path):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for c in CLASS_NAMES:
            row[f"n_{c}"] = int(row[f"n_{c}"])
    return rows


def check_outputs(output_dir, rows):
    """Los archivos escritos coinciden con los metadatos: imágenes, etiquetas e instancias."""
    for split in sorted({r["split"] for r in rows}):
        expected = {r["name"]: r for r in rows if r["split"] == split}
        images = {p.stem for p in (output_dir / "images" / split).glob("*.jpg")}
        labels = {p.stem: p for p in (output_dir / "labels" / split).glob("*.txt")}
        assert images == set(expected) == set(labels), f"{split}: archivos distintos a los metadatos"
        for name, path in labels.items():
            found = Counter(CLASS_NAMES[int(line.split()[0])]
                            for line in path.read_text().splitlines())
            assert all(found[c] == expected[name][f"n_{c}"] for c in CLASS_NAMES), \
                f"Conteos distintos en {path}"
    print("Comprobación: archivos e instancias coinciden con los metadatos.")


def select_ood(zip_path, size, seed):
    """Imágenes de COCO val2017 con semáforo y alguna caja objetivo que no sea `iscrowd`.

    Las cajas `iscrowd` marcan multitudes sin instancias separadas: se excluyen
    porque no son comparables con las cajas individuales de MIO-TCD.
    """
    with zipfile.ZipFile(zip_path) as archive:
        coco = json.loads(archive.read("annotations/instances_val2017.json"))
    category = {c["id"]: c["name"] for c in coco["categories"]}
    licenses = {lic["id"]: lic["name"] for lic in coco["licenses"]}
    boxes, with_light = defaultdict(list), set()
    for ann in coco["annotations"]:
        name = category[ann["category_id"]]
        if name == OOD_REQUIRED_CATEGORY:
            with_light.add(ann["image_id"])
        elif name in COCO_TO_CLASS and not ann["iscrowd"]:
            x, y, w, h = ann["bbox"]
            boxes[ann["image_id"]].append((CLASS_NAMES.index(COCO_TO_CLASS[name]), x, y, x + w, y + h))
    eligible = sorted(i for i in with_light if boxes.get(i))
    print(f"COCO val2017 con semáforo y clase objetivo: {len(eligible)} imágenes")
    random.Random(seed).shuffle(eligible)
    images = {im["id"]: im for im in coco["images"]}
    chosen = sorted(eligible[:size])
    return [(images[i], boxes[i], licenses[images[i]["license"]]) for i in chosen]


def download(url, path, attempts=3):
    """Descarga con reintentos: S3 corta conexiones de vez en cuando (medido en T1b)."""
    partial = path.with_suffix(path.suffix + ".part")
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as f:
                shutil.copyfileobj(response, f)
            break
        except OSError as error:  # URLError y los cortes de conexión son OSError
            if attempt == attempts:
                sys.exit(f"No se pudo descargar {url} tras {attempts} intentos: {error}")
            print(f"  reintento {attempt}/{attempts - 1} de {url}: {error}", flush=True)
            time.sleep(2 * attempt)
    partial.replace(path)  # solo existe completo: una descarga cortada no queda a medias


def fetch_ood_image(url, path):
    """Descarga si falta y devuelve tamaño y brillo; falla si la imagen no se decodifica."""
    if not path.is_file():
        download(url, path)
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        sys.exit(f"Imagen OOD ilegible: {path}")
    return (gray.shape[1], gray.shape[0]), float(gray.mean())


def write_ood(output_dir, selection):
    """Imágenes, etiquetas, ood.yaml y ood_sources.csv del conjunto OOD."""
    assert len(selection) >= OOD_MIN_SIZE, f"OOD con {len(selection)} imágenes (< {OOD_MIN_SIZE})"
    image_out, label_out = output_dir / "images" / "ood", output_dir / "labels" / "ood"
    image_out.mkdir(parents=True, exist_ok=True)
    reset_dir(label_out)
    rows, sources = [], []
    for image, boxes, license_name in selection:
        name, url = Path(image["file_name"]).stem, COCO_IMAGES_URL + image["file_name"]
        size, brightness = fetch_ood_image(url, image_out / image["file_name"])
        write_label(label_out / f"{name}.txt", boxes, *size)
        rows.append(metadata_row("ood", name, "", size, brightness, boxes))
        sources.append({"name": name, "url": url, "license": license_name})
    with (output_dir / "ood_sources.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "url", "license"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(sources)
    (output_dir / "ood.yaml").write_text(
        yaml_text("images/ood", "images/ood", "images/ood"), newline="\n")
    print(f"OOD: {len(rows)} imágenes en {image_out}")
    return rows


def add_tree(archive, output_dir, folder):
    for path in sorted((output_dir / folder).rglob("*")):
        if path.is_file() and path.suffix != ".cache":  # .cache: índice local de Ultralytics
            archive.write(path, path.relative_to(output_dir).as_posix())


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_bundle(output_dir, bundle_path=BUNDLE_PATH):
    """ZIP de train y val para Colab. Test no se incluye: nunca sale de este equipo."""
    with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_STORED) as archive:  # JPG ya comprimido
        for folder in ("images/train", "labels/train", "images/val", "labels/val"):
            add_tree(archive, output_dir, folder)
        archive.write(output_dir / "train.txt", "train.txt")
        archive.writestr("dataset.yaml", yaml_text("train.txt", "images/val"))
        archive.write(DATA_LICENSE_FILE, DATA_LICENSE_FILE.name)
    print(f"Bundle: {bundle_path} ({bundle_path.stat().st_size} bytes)")


def make_package(output_dir, metadata_path, package_path=PACKAGE_PATH):
    """ZIP publicable del subconjunto (CC BY-NC-SA 4.0).

    Las imágenes de COCO no se incluyen porque cada una tiene su propia licencia de
    Flickr; `--download` las vuelve a bajar desde su URL en ood_sources.csv. Sus
    etiquetas sí van, con el aviso de atribución que pide su licencia (CC BY 4.0).
    """
    with zipfile.ZipFile(package_path, "w", zipfile.ZIP_STORED) as archive:
        for split in SPLITS:
            add_tree(archive, output_dir, f"images/{split}")
            add_tree(archive, output_dir, f"labels/{split}")
        add_tree(archive, output_dir, "labels/ood")
        for name in ("train.txt", "dataset.yaml", "ood.yaml", "ood_sources.csv"):
            archive.write(output_dir / name, name)
        archive.write(metadata_path, "split_metadata.csv")
        archive.write(DATA_LICENSE_FILE, DATA_LICENSE_FILE.name)
        archive.write(COCO_LICENSE_FILE, COCO_LICENSE_FILE.name)
    print(f"Paquete: {package_path} ({package_path.stat().st_size} bytes), "
          f"SHA-256 {sha256(package_path)}")


def safe_extract(zip_path, dest):
    """Extrae solo si ningún miembro del ZIP escapa de `dest` (p. ej. con `../`)."""
    dest = dest.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.namelist():
            if not (dest / member).resolve().is_relative_to(dest):
                sys.exit(f"ZIP rechazado: el miembro {member!r} sale de {dest}")
        archive.extractall(dest)


def download_subset(output_dir, url):
    """Baja el subconjunto publicado, lo verifica, lo extrae y recupera las imágenes OOD."""
    if not url:
        sys.exit("El subconjunto aún no está publicado: SUBSET_URL está vacío en config.py.")
    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / "miotcd_subset.zip"
    download(url, zip_path)
    digest = sha256(zip_path)
    if SUBSET_SHA256 and digest != SUBSET_SHA256:
        sys.exit(f"SHA-256 distinto al publicado: {digest}")
    print(f"Descargado {zip_path}, SHA-256 {digest}" + ("" if SUBSET_SHA256 else " (sin hash de referencia)"))
    safe_extract(zip_path, output_dir)
    (output_dir / "images" / "ood").mkdir(parents=True, exist_ok=True)
    with (output_dir / "ood_sources.csv").open(newline="", encoding="utf-8") as f:
        for source in csv.DictReader(f):
            fetch_ood_image(source["url"], output_dir / "images" / "ood" / f"{source['name']}.jpg")
    check_outputs(output_dir, read_metadata(output_dir / "split_metadata.csv"))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--miotcd-dir", type=Path, default=MIOTCD_DIR,
                        help="carpeta con gt_train.csv y train/")
    parser.add_argument("--output-dir", type=Path,
                        help=f"destino (por defecto {PROCESSED_DATA_DIR}, o {SMOKE_DATA_DIR} con --limit)")
    parser.add_argument("--limit", type=int, help="prueba corta con N imágenes, sin OOD")
    parser.add_argument("--calibrate", action="store_true",
                        help="solo calibra umbrales con imágenes no seleccionadas")
    parser.add_argument("--bundle", action="store_true", help=f"ZIP de train y val en {BUNDLE_PATH}")
    parser.add_argument("--package", action="store_true", help=f"ZIP publicable en {PACKAGE_PATH}")
    parser.add_argument("--download", nargs="?", const="", metavar="URL",
                        help="baja el subconjunto publicado (URL opcional; por defecto SUBSET_URL)")
    parser.add_argument("--coco-zip", type=Path, default=COCO_ZIP)
    parser.add_argument("--revisions", type=Path, default=REVISIONS_CSV)
    args = parser.parse_args()
    if not Path("src/config.py").is_file():
        sys.exit("Ejecuta el script desde la raíz del repositorio.")
    if args.output_dir is None:
        args.output_dir = SMOKE_DATA_DIR if args.limit else PROCESSED_DATA_DIR
    return args


def validate_inputs(args):
    csv_path = args.miotcd_dir / "gt_train.csv"
    if not csv_path.is_file():
        sys.exit(f"No existe {csv_path}. Descarga y extrae MIO-TCD (ver data/README.md).")
    needs_coco = not (args.limit or args.calibrate)
    if needs_coco and not args.coco_zip.is_file():
        sys.exit(f"No existe {args.coco_zip}. Descarga las anotaciones de COCO (ver data/README.md).")
    return csv_path


def print_summary(rows, discards, revisions):
    print(f"Cajas descartadas: {dict(discards)}; revisiones aplicadas: {dict(revisions)}")
    for split in SPLITS + ["ood"]:
        part = [r for r in rows if r["split"] == split]
        if not part:
            continue
        instances = {c: sum(r[f"n_{c}"] for r in part) for c in CLASS_NAMES}
        with_class = {c: sum(r[f"n_{c}"] > 0 for r in part) for c in CLASS_NAMES}
        night = sum(r["lighting"] == "night" for r in part)
        groups = len({r["scene_group"] for r in part})
        print(f"{split}: {len(part)} imágenes, {groups} grupos, {night} de noche; "
              f"instancias {instances}; imágenes con la clase {with_class}")


def main():
    args = parse_args()
    if args.download is not None:
        return download_subset(args.output_dir, args.download or SUBSET_URL)
    csv_path = validate_inputs(args)
    image_dir = args.miotcd_dir / "train"
    boxes_by_image = read_annotations(csv_path)
    pool, n_priority = select_pool(boxes_by_image, sum(SPLIT_SIZES.values()), SEED)
    print(f"Subconjunto: {len(pool)} imágenes, {n_priority} con {PRIORITY_CLASSES}")
    if args.calibrate:
        return calibrate(boxes_by_image, pool, image_dir)
    split_sizes = SPLIT_SIZES
    if args.limit:
        pool, split_sizes = limit_pool(pool, args.limit, SEED)
    info = build_splits(pool, image_dir, split_sizes)
    labels, discards = map_labels(info, boxes_by_image)
    revisions = apply_revisions(labels, args.revisions, only_present=bool(args.limit))
    rows = write_dataset(args.output_dir, info, labels, image_dir)
    if args.limit:
        print("Prueba corta: se omite el conjunto OOD.")
    else:
        rows += write_ood(args.output_dir, select_ood(args.coco_zip, OOD_SIZE, SEED))
    metadata_path = args.output_dir / "split_metadata.csv" if args.limit else SPLIT_METADATA
    write_metadata(rows, metadata_path)
    check_outputs(args.output_dir, rows)
    print_summary(rows, discards, revisions)
    if args.bundle:
        make_bundle(args.output_dir)
    if args.package:
        make_package(args.output_dir, metadata_path)


if __name__ == "__main__":
    main()
