"""Demo en tiempo real: detecta actores viales y sugiere una prioridad semafórica.

Solo apoya la decisión de un operador: no controla semáforos. Corre en CPU, sin
internet, sobre la cámara web (`--source 0`) o un video (`--source ruta.mp4`).
Se ejecuta desde la raíz del repositorio; se sale con `q` o cerrando la ventana.
"""

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2

# config.py vive en src/; se agrega a la ruta para compartir las constantes sin empaquetar.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import CLASS_NAMES, DEPLOY_IMAGE_SIZE, MODELS_DIR  # noqa: E402

WINDOW = "Prioridad semaforica ZMG"
TRACKBAR = "Umbral x100"
DISCLAIMER = "Apoyo a la decision - no controla semaforos"  # sin acentos: putText no los dibuja
# El modelo predice desde 0.10 para que el deslizador pueda bajar hasta ahí sin volver
# a inferir; lo que queda bajo el umbral del deslizador marca BAJA CONFIANZA.
MIN_CONFIDENCE = 0.10
SLIDER_MIN, SLIDER_MAX, SLIDER_START = 10, 90, 35  # en centésimas de confianza
# Pirámide de movilidad: el más vulnerable presente en el cuadro va primero.
PRIORITY_ORDER = ["person", "bicycle", "bus", "car"]
MAX_CONSECUTIVE_FAILURES = 30
FPS_WINDOW = 30
CLASS_COLORS = {"person": (0, 0, 255), "bicycle": (0, 165, 255),
                "bus": (255, 128, 0), "car": (200, 200, 200)}  # BGR


def detection_status(confidences, threshold):
    """OK si alguna detección alcanza el umbral; si no, distingue baja confianza de vacío."""
    if any(c >= threshold for c in confidences):
        return "OK"
    return "BAJA CONFIANZA" if confidences else "SIN DETECCIONES"


def suggest_priority(class_names):
    """Clase más vulnerable presente; sin detecciones confiables no se sugiere nada."""
    for name in PRIORITY_ORDER:
        if name in class_names:
            return name.upper()
    # INDETERMINADA no significa vía libre: el detector puede haber omitido a alguien.
    return "INDETERMINADA"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="0",
                        help="índice de la cámara web (0) o ruta de un video")
    parser.add_argument("--weights", type=Path, default=MODELS_DIR / "best.onnx",
                        help="pesos del detector (.onnx o .pt)")
    parser.add_argument("--imgsz", type=int, default=DEPLOY_IMAGE_SIZE,
                        help="tamaño de entrada; debe coincidir con el ONNX exportado")
    return parser.parse_args()


def load_model(weights):
    """Carga el detector y los índices de nuestras 4 clases dentro de sus nombres."""
    if not weights.is_file():
        sys.exit(f"No existen los pesos {weights}. Ejecuta src/evaluate.py o indica --weights.")
    from ultralytics import YOLO  # import tardío: un error de ruta se informa sin esperar
    try:
        model = YOLO(weights, task="detect")
        # Ultralytics carga un ONNX al pedir sus nombres: un archivo dañado falla aquí.
        names = model.names
    except Exception as error:  # pesos dañados o de otro formato
        sys.exit(f"No se pudieron cargar los pesos {weights}: {error}")
    # Se filtra por nombre y no por índice: así sirven nuestros pesos y los de COCO.
    class_ids = [i for i, name in names.items() if name in CLASS_NAMES]
    if len(class_ids) != len(CLASS_NAMES):
        sys.exit(f"Los pesos {weights} no incluyen las clases {CLASS_NAMES}.")
    return model, class_ids


def open_source(source):
    """Abre la cámara o el video; si no abre, termina con un mensaje legible."""
    if not source.isdigit() and not Path(source).is_file():
        sys.exit(f"No existe el video {source}.")
    capture = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not capture.isOpened():
        sys.exit(f"No se pudo abrir la fuente {source}: revisa la cámara o el archivo.")
    return capture


def detect(model, class_ids, frame, imgsz):
    """Lista de (clase, confianza, caja) del cuadro, con todas las de confianza ≥ 0.10."""
    result = model.predict(frame, imgsz=imgsz, conf=MIN_CONFIDENCE, classes=class_ids,
                           device="cpu", verbose=False)[0]
    boxes = result.boxes
    return [(result.names[int(c)], float(p), [int(v) for v in xyxy])
            for c, p, xyxy in zip(boxes.cls, boxes.conf, boxes.xyxy)]


def draw_boxes(frame, detections, threshold):
    """Dibuja solo las detecciones que pasan el umbral, con clase y confianza."""
    for name, confidence, (x1, y1, x2, y2) in detections:
        if confidence < threshold:
            continue
        color = CLASS_COLORS[name]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{name} {confidence:.2f}", (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def put_lines(frame, lines, origin_y):
    """Escribe líneas de texto con fondo oscuro para que se lean sobre cualquier escena."""
    for i, text in enumerate(lines):
        y = origin_y + 24 * i
        (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (6, y - height - 6), (14 + width, y + 6), (0, 0, 0), -1)
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def draw_panel(frame, status, priority, counts, fps, inference_ms):
    """Panel con prioridad, estado, conteo por clase, FPS, ms y el aviso fijo."""
    count_text = " ".join(f"{name}:{counts.get(name, 0)}" for name in PRIORITY_ORDER)
    put_lines(frame, [f"Prioridad: {priority}", f"Estado: {status}", count_text,
                      f"FPS: {fps:.1f}  Inferencia: {inference_ms:.0f} ms"], 26)
    put_lines(frame, [DISCLAIMER], frame.shape[0] - 14)


def annotate(frame, detections, threshold, fps, inference_ms):
    """Aplica el umbral del deslizador y dibuja cajas y panel sobre el cuadro."""
    confident = [d for d in detections if d[1] >= threshold]
    status = detection_status([d[1] for d in detections], threshold)
    names = [d[0] for d in confident]
    priority = suggest_priority(names) if status == "OK" else "INDETERMINADA"
    counts = {name: names.count(name) for name in set(names)}
    draw_boxes(frame, detections, threshold)
    draw_panel(frame, status, priority, counts, fps, inference_ms)


def read_frame(capture, source):
    """Lee un cuadro; ante falla o fin del video reabre la fuente y devuelve None."""
    ok, frame = capture.read()
    if ok and frame is not None:
        return frame, capture
    capture.release()
    # Reabrir hace que un video vuelva a empezar y da otra oportunidad a una cámara.
    return None, cv2.VideoCapture(int(source) if source.isdigit() else source)


def window_closed():
    return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1


def process(frame, model, class_ids, args, cycle_times):
    """Detecta y anota un cuadro; devuelve los ms de inferencia."""
    start = time.perf_counter()
    detections = detect(model, class_ids, frame, args.imgsz)
    inference_ms = (time.perf_counter() - start) * 1000
    threshold = max(cv2.getTrackbarPos(TRACKBAR, WINDOW), SLIDER_MIN) / 100
    fps = len(cycle_times) / sum(cycle_times) if cycle_times else 0.0
    annotate(frame, detections, threshold, fps, inference_ms)
    return inference_ms


def show_frame_error(frame, error):
    print(f"Error al procesar un cuadro: {error}", file=sys.stderr)
    put_lines(frame, ["ERROR DE CUADRO", DISCLAIMER], 26)


def run(model, class_ids, capture, args):
    """Ciclo principal: lee, procesa y muestra hasta `q`, cerrar la ventana o 30 fallos."""
    cycle_times, read_failures, frame_errors = deque(maxlen=FPS_WINDOW), 0, 0
    while True:
        start = time.perf_counter()
        frame, capture = read_frame(capture, args.source)
        if frame is None:
            read_failures += 1
            if read_failures >= MAX_CONSECUTIVE_FAILURES:
                return capture, f"{read_failures} lecturas fallidas seguidas de {args.source}."
            continue
        read_failures = 0
        try:
            process(frame, model, class_ids, args, cycle_times)
            frame_errors = 0
        except Exception as error:  # un cuadro malo no debe tirar la demo en vivo
            frame_errors += 1
            show_frame_error(frame, error)
            if frame_errors >= MAX_CONSECUTIVE_FAILURES:
                return capture, f"{frame_errors} cuadros seguidos con error."
        cv2.imshow(WINDOW, frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q") or window_closed():
            return capture, None
        cycle_times.append(time.perf_counter() - start)  # FPS del ciclo completo


def main():
    args = parse_args()
    model, class_ids = load_model(args.weights)
    capture = open_source(args.source)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.createTrackbar(TRACKBAR, WINDOW, SLIDER_START, SLIDER_MAX, lambda _: None)
    cv2.setTrackbarMin(TRACKBAR, WINDOW, SLIDER_MIN)
    message = None
    try:
        capture, message = run(model, class_ids, capture, args)
    except KeyboardInterrupt:
        pass
    finally:
        capture.release()
        cv2.destroyAllWindows()
    if message:
        sys.exit(f"Demo detenida: {message}")


if __name__ == "__main__":
    main()
