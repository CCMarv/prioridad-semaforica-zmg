# Prioridad semafórica ZMG

Detector de actores viales (`bus`, `bicycle`, `person`, `car`) para cámaras de tráfico fijas, con una demo en CPU que **sugiere** qué actor debería tener prioridad en un crucero semaforizado. Es apoyo a la decisión de un operador: **no controla semáforos**.

## 1. Problema y usuario

En un crucero, el verde se reparte entre actores con necesidades distintas, y la jerarquía de la movilidad pone primero a quien camina y a quien va en bicicleta. Un operador o analista de movilidad que observa una cámara necesita saber, cuadro a cuadro, qué actores hay y cuál es el más vulnerable. El sistema detecta peatones, ciclistas, autobuses y autos, los cuenta y sugiere una prioridad `person > bicycle > bus > car`. Contexto completo en [`docs/caso_sector.md`](docs/caso_sector.md).

## 2. Integrantes

| Nombre | Código |
|---|---|
| Miguel Antonio Ruiz Vidaurri | 207583559 |

## 3. Conjunto de datos

- **Fuente:** MIO-TCD Localization (cámaras de tráfico fijas en Canadá y Estados Unidos), licencia CC BY-NC-SA 4.0. Subconjunto de 10 000 imágenes de `gt_train`: 7 000 train, 1 500 val y 1 500 test.
- **Clases:** `pedestrian → person`; `car`, `pickup_truck` y `work_van → car`; `bus`; `bicycle`. Camiones, motos y vehículos genéricos se ignoran.
- **Partición sin fuga:** MIO-TCD no trae ID de cámara, así que los cuadros se agrupan por escena con una huella visual (miniatura gris de 32×32, similitud ≥ 0.80, union-find) y cada grupo completo va a un solo split. El umbral se calibró con imágenes fuera del subconjunto, nunca con test. Una auditoría manual de 50 pares test–train encontró 7 de la misma cámara: se estima una fuga residual del 7 % al 26 %, declarada, así que las métricas de test pueden ser optimistas.
- **Desbalance:** las imágenes de train con `bus` o `bicycle` se repiten 2 veces en la lista de entrenamiento.
- **Prueba fuera de distribución (OOD):** 100 imágenes de COCO `val2017` con semáforo.

Todo el detalle (distribución, subgrupos, revisión de 25 etiquetas con 4.0 % de error, sesgos y privacidad) está en el [datasheet](docs/datasheet.md); la descarga y las licencias, en [`data/README.md`](data/README.md). El código de la partición está en [`src/prepare_dataset.py`](src/prepare_dataset.py).

## 4. Arquitectura

```mermaid
flowchart LR
    A[MIO-TCD gt_train] --> B[prepare_dataset.py<br/>mapeo, partición por escena,<br/>sobremuestreo]
    C[COCO val2017] --> B
    B --> D[train.py en Colab T4<br/>yolov8n y yolov8s, 640 px]
    D --> E[evaluate.py en CPU<br/>ONNX, latencia y recall en val]
    E --> F[models/best.onnx]
    E --> G[test y OOD<br/>una sola vez]
    F --> H[app/demo.py<br/>cámara o video, umbral,<br/>estado y prioridad]
```

**Por qué YOLOv8 y por qué el pequeño.** Se entrenaron dos tamaños de la misma familia, `yolov8n` y `yolov8s`, para aislar el efecto del tamaño. La regla de selección se fijó antes de ver resultados: entre los modelos cuya versión ONNX tarde 80 ms o menos (mediana) por imagen en esta CPU, gana el de mayor recall promedio de `person` y `bicycle` en val. El experimento propio (`eval/results/comparison.csv`):

| Modelo | Formato | Tamaño (MiB) | mAP50-95 val | Recall `person`+`bicycle` val | Mediana (ms) | p95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| `yolov8n` | `.pt` | 6.19 | 0.5228 | 0.6122 | 41.46 | 58.55 |
| `yolov8n` | ONNX | 12.18 | 0.5206 | **0.6150** | **56.41** | 62.25 |
| `yolov8s` | `.pt` | 21.48 | 0.5380 | 0.5999 | 99.20 | 150.54 |
| `yolov8s` | ONNX | 42.68 | 0.5372 | 0.5943 | 157.37 | 171.93 |

`yolov8s` gana 0.017 de mAP50-95, pero tarda casi el triple y no detecta más peatones ni ciclistas. **Gana `yolov8n` a 640 px.** Exportar a ONNX cambió el mAP en 0.002 o menos. En este equipo, ONNX resultó más lento que `.pt`, y así se reporta. Curvas de entrenamiento y diagnóstico: [`notebooks/02_curvas_y_comparacion.ipynb`](notebooks/02_curvas_y_comparacion.ipynb).

## 5. Resultados principales

`models/best.onnx`, evaluado **una sola vez** en test y en OOD, después de elegir el modelo en val (`eval/results/test_metrics.json` y `eval/results/ood_metrics.json`):

| Clase (test) | Precisión | Recall | F1 | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| `bus` | 0.891 | 0.577 | 0.701 | 0.670 | 0.568 |
| `bicycle` | 0.633 | 0.593 | 0.613 | 0.610 | 0.384 |
| `person` | 0.670 | 0.481 | 0.560 | 0.526 | 0.251 |
| `car` | 0.889 | 0.757 | 0.817 | 0.858 | 0.607 |
| **Macro** | 0.771 | 0.602 | 0.673 | 0.666 | 0.453 |

| Conjunto | mAP50 | mAP50-95 | Recall macro |
|---|---:|---:|---:|
| Test (MIO-TCD) | 0.666 | 0.453 | 0.602 |
| OOD (COCO) | 0.097 | 0.050 | 0.156 |

- **Costo de los errores.** Omitir a un peatón o a un ciclista es más grave que una falsa alarma: podría dejarlo sin prioridad. El peatón es justo la clase peor detectada (recall 0.481), y el error dominante es la omisión: con confianza ≥ 0.25, el 37 % de las personas de test no se detecta, mientras que las clases casi no se confunden entre sí ([matriz de confusión](docs/figuras/confusion_matrix_test.png)). Por eso la demo nunca interpreta «sin detecciones» como vía libre ([informe ético](docs/informe_etico.md)).
- **Fuera de su dominio el modelo casi no funciona:** en fotos de COCO tomadas a la altura de una persona, el mAP50-95 cae de 0.453 a 0.050.
- Robustez ante degradaciones y subgrupos: [`docs/robustez_y_despliegue.md`](docs/robustez_y_despliegue.md), con [`eval/robustez.ipynb`](eval/robustez.ipynb) y [`eval/auditoria_subgrupos.ipynb`](eval/auditoria_subgrupos.ipynb). Interpretabilidad y errores: [`docs/interpretabilidad.md`](docs/interpretabilidad.md).

## 6. Instalación y reproducción

Python 3.13 en CPU. Desde la raíz del repositorio:

```bash
git clone https://github.com/CCMarv/prioridad-semaforica-zmg.git
cd prioridad-semaforica-zmg
pip install -r requirements.txt
python src/prepare_dataset.py --download   # subconjunto publicado (train, val, test y OOD)
python src/evaluate.py                      # ONNX, latencia, selección, test y OOD con los pesos de models/
```

El subconjunto se publica como Release `data-v1` del repositorio, y su enlace y su SHA-256 están en `src/config.py` (`SUBSET_URL`, `SUBSET_SHA256`). `--download` se probó desde el Release público el 3 de diciembre de 2026: baja, verifica el SHA-256 y extrae el conjunto en unos 3.5 minutos. Para reconstruir el conjunto desde MIO-TCD completo, ver [`data/README.md`](data/README.md). Los pesos entrenados están versionados en `models/`. Reentrenar se hace en Colab con GPU T4 mediante [`notebooks/00_entrenamiento_colab.ipynb`](notebooks/00_entrenamiento_colab.ipynb) (`src/train.py`): en CPU tardaría días y sobrescribiría `models/`. Las versiones están fijadas en `requirements.txt` y la semilla es 42.

## 7. Cómo correr la demo

```bash
python app/demo.py --source ruta/video.mp4
```

Con `--source 0` usa la cámara web en lugar de un video.

Usa `models/best.onnx` por defecto, corre en CPU y sin internet. La ventana muestra las cajas con clase y confianza, un deslizador de umbral (0.10 a 0.90, inicial 0.35), la prioridad sugerida, el conteo por clase, el estado (`OK`, `BAJA CONFIANZA`, `SIN DETECCIONES`), los FPS y los ms de inferencia. Se sale con `q`. Fallas de la fuente, de lectura o de un cuadro se manejan con mensajes y reintentos, sin cerrar la demo.

**Hardware de referencia:** Intel Core i3-10105F a 3.70 GHz, 16 GB de RAM, sin GPU compatible con CUDA, Windows 11 ([`eval/results/hardware.json`](eval/results/hardware.json)). Inferencia: mediana de 56.41 ms por imagen en ONNX a 640 px. FPS mostrados en pantalla por la demo con un video de una calle de la ZMG de 1920×1080: alrededor de **13 FPS**, con ligera fluctuación, observados por el autor mientras grababa la pantalla para el video de respaldo.

## 8. Video de respaldo

[Video de la demo en Google Drive](https://drive.google.com/file/d/1wdKGrk8qh1REyHV5jJ9NuFiONk6fxds2/view?usp=sharing): arranque, video en flujo, cajas, umbral, estados y FPS. Si la demo en vivo falla, se usa este video.

## 9. Limitaciones

- MIO-TCD proviene de Norteamérica, no de la ZMG; el desempeño local no se ha medido, y en COCO el modelo cae drásticamente.
- Las métricas de test pueden ser optimistas por la fuga residual declarada (sección 3).
- Detecta mal a los peatones pequeños o tapados (recall 0.481 en test).
- `yolov8s` se cortó en la época 45 de 50 por el límite de cómputo gratuito de Colab; como mucho le faltaron 2 épocas ([`docs/costos.md`](docs/costos.md)).
- No detecta camiones, motos, vehículos de emergencia ni personas con discapacidad como categoría propia, y analiza cada cuadro por separado, sin seguimiento.
- La salida no controla semáforos ni debe usarse para sanciones o vigilancia ([`MODEL_CARD.md`](MODEL_CARD.md)).

## 10. Uso de IA generativa y créditos

**IA generativa.** Este proyecto se desarrolló con apoyo de Claude Code (Anthropic) en la planeación, la escritura del código y la redacción de los documentos. El autor fijó las decisiones (datos, clases, regla de selección, recortes), ejecutó el entrenamiento en Colab, revisó a mano la muestra de etiquetas y los pares de la auditoría de fuga, y verificó los resultados. Toda cifra reportada sale de un script o notebook del repositorio.

**Créditos y licencias.**
- Código: AGPL-3.0 ([`LICENSE`](LICENSE)).
- Datos: MIO-TCD, CC BY-NC-SA 4.0 ([`docs/MIO-TCD_LICENSE.md`](docs/MIO-TCD_LICENSE.md)); anotaciones de COCO, CC BY 4.0 ([`docs/COCO_LICENSE.md`](docs/COCO_LICENSE.md)), con la licencia de Flickr de cada imagen.
- Pesos: derivados de pesos preentrenados de Ultralytics (AGPL-3.0) y entrenados con MIO-TCD, así que son de uso no comercial y con atribución.
- Librerías: Ultralytics YOLOv8, PyTorch, ONNX Runtime, OpenCV, NumPy, pandas y Matplotlib (versiones en `requirements.txt`).
- Más documentación: [model card](MODEL_CARD.md), [costos](docs/costos.md) e [informe ético](docs/informe_etico.md).
