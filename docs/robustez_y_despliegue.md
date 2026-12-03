# Robustez y despliegue

Cómo se comporta el modelo elegido fuera de las condiciones ideales y qué hace falta para usarlo: latencia antes y después de exportar a ONNX, robustez ante imágenes degradadas, desempeño por subgrupo, prueba fuera de distribución y riesgos de despliegue. Toda cifra sale de `src/evaluate.py`, `eval/robustez.ipynb` o `eval/auditoria_subgrupos.ipynb`. Lo que aún no tiene una ejecución que lo respalde se marca como **PENDIENTE**.

## 1. Latencia antes y después de ONNX

Medida en CPU con `src/evaluate.py`: mediana y percentil 95 de 200 imágenes de val, tras 10 de calentamiento, contando el ciclo completo de predicción (preproceso, red y NMS). Hardware (`eval/results/hardware.json`): Intel Core i3-10105F a 3.70 GHz, 8 hilos lógicos (PyTorch usó 4), sin GPU, Windows 11, Python 3.13.12, torch 2.14.1 (CPU), ONNX Runtime 1.32.0 y Ultralytics 8.4.224. Entrada de 640 px.

| Candidato | Formato | Tamaño (MiB) | mAP50-95 val | Mediana (ms) | p95 (ms) |
|---|---|---:|---:|---:|---:|
| `yolov8n` | `.pt` | 6.19 | 0.5228 | 41.46 | 58.55 |
| `yolov8n` | ONNX | 12.18 | 0.5206 | 56.41 | 62.25 |
| `yolov8s` | `.pt` | 21.48 | 0.5380 | 99.20 | 150.54 |
| `yolov8s` | ONNX | 42.68 | 0.5372 | 157.37 | 171.93 |

Fuente: `eval/results/comparison.csv`. Regla de selección: entre los ONNX con mediana de 80 ms o menos, gana el de mayor recall promedio de `person` y `bicycle` en val. Ganador: `yolov8n` en ONNX, a 640 px: es el único que cumple (mediana de 56.41 ms) y además tiene el mayor recall promedio de `person` y `bicycle` en val (0.615 contra 0.594 de `yolov8s`). No hizo falta bajar el tamaño de entrada. Exportar a ONNX cambió el mAP50-95 de val en 0.0022 (`yolov8n`) y 0.0008 (`yolov8s`). En este equipo, la versión ONNX resultó **más lenta** que la `.pt` en ambos candidatos (56.41 contra 41.46 ms en `yolov8n`); se reporta como se midió. FPS de la demo con el ganador: **PENDIENTE**.

## 2. Robustez ante imágenes degradadas

Hasta 300 imágenes de test, con el modelo elegido y sin reajustar nada con estos resultados (`eval/robustez.ipynb`).

| Condición | mAP50 | mAP50-95 | Recall `person` | Recall `bicycle` |
|---|---:|---:|---:|---:|
| Línea base | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** |
| Oscuridad (brillo × 0.4) | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** |
| Desenfoque gaussiano (kernel 7) | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** |
| Ruido gaussiano (sigma 15) | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** |

Interpretación: **PENDIENTE**.

## 3. Prueba fuera de distribución (OOD)

Test de MIO-TCD contra 100 imágenes de COCO `val2017` con semáforo (descritas en la sección 12 del [datasheet](datasheet.md)).

| Conjunto | mAP50 | mAP50-95 | Recall macro |
|---|---:|---:|---:|
| Test (MIO-TCD, 1 500 imágenes, 6 841 objetos) | 0.666 | 0.453 | 0.602 |
| OOD (COCO, 100 imágenes, 813 objetos) | 0.097 | 0.050 | 0.156 |
| Diferencia (test − OOD) | 0.569 | 0.402 | 0.446 |

Advertencia: los pesos base se preentrenaron en COCO (en otra partición), así que esta prueba podía resultar optimista; aun así, la caída fue grande. Tampoco valida el desempeño en la ZMG. Ambos conjuntos se evaluaron una sola vez con `best.onnx`, después de elegir el modelo en val (fuente: `eval/results/test_metrics.json` y `eval/results/ood_metrics.json`).

## 4. Subgrupos

Métricas de test por iluminación y por resolución de cámara, y recall de `person` y `bicycle` por tamaño de objeto (`eval/auditoria_subgrupos.ipynb`). Los grupos con pocas muestras se marcan.

| Subgrupo | Imágenes | Instancias | mAP50 | Recall `person` | Recall `bicycle` |
|---|---:|---:|---:|---:|---:|
| Día | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** |
| Noche | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** |
| 720×480 | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** |
| 342×228 | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** |

Por tamaño de objeto: **PENDIENTE**. Interpretación: **PENDIENTE**.

## 5. Riesgos de despliegue

- **Cambio de dominio.** Las cámaras de la ZMG difieren de las de MIO-TCD en ángulo, resolución, vehículos y comportamiento de peatones y ciclistas. Antes de cualquier uso real habría que medir el desempeño con video local anotado.
- **Hardware más lento.** La latencia y los FPS medidos valen para el equipo de la sección 1. En un equipo más lento la demo podría bajar de 10 FPS; la escalera de tamaños de entrada (640, 480, 416) es la respuesta prevista, a costa de perder detalle en objetos pequeños.
- **Fallas de la fuente.** Una cámara que se desconecta o un video dañado se manejan con mensajes y reintentos (tabla de casos de T5 en `app/demo.py`), pero la demo no tiene una fuente de respaldo.
- **Condiciones no evaluadas.** Lluvia, deslumbramiento, lente sucia o cámara movida no se probaron; las degradaciones de la sección 2 solo las aproximan.
- **Exceso de confianza del operador.** Una sugerencia correcta la mayor parte del tiempo puede hacer que se deje de mirar la imagen. Las mitigaciones están en [`MODEL_CARD.md`](../MODEL_CARD.md).
