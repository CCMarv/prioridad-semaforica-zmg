# Prioridad semafórica ZMG

> Detector de peatones, ciclistas, autobuses y autos para cámaras de tráfico fijas, con una demo en tiempo real en CPU que **sugiere** a quién dar prioridad en un crucero semaforizado. Es apoyo a la decisión de un operador: **no controla semáforos**.

El proyecto ajusta YOLOv8 con un subconjunto de 10 000 imágenes de cámaras de tráfico fijas (MIO-TCD), partido por escena para que el examen no se filtre al entrenamiento. Compara dos tamaños del modelo con una regla fijada antes de ver resultados y despliega el ganador, `yolov8n` a 640 px en ONNX, en una demo que corre en una CPU de escritorio. En test, el modelo logra un mAP50 de 0.666 y un mAP50-95 de 0.453. Fuera de su dominio (fotos de COCO), el mAP50-95 cae a 0.050. La inferencia tarda una mediana de 56.41 ms por imagen en un Intel Core i3-10105F, y la demo muestra alrededor de 13 FPS en pantalla.

**Python 3.13** · **CPU, sin GPU** · **Código:** AGPL-3.0 · **Datos:** CC BY-NC-SA 4.0 · **Versión entregada:** etiqueta `v1.0-final`

## Contenido

1. [Problema y usuario](#1-problema-y-usuario)
2. [Integrantes](#2-integrantes)
3. [Conjunto de datos](#3-conjunto-de-datos)
4. [Arquitectura](#4-arquitectura)
5. [Resultados principales](#5-resultados-principales)
6. [Instalación y reproducción](#6-instalación-y-reproducción)
7. [Cómo correr la demo](#7-cómo-correr-la-demo)
8. [Video de respaldo](#8-video-de-respaldo)
9. [Limitaciones](#9-limitaciones)
10. [Uso de IA generativa y créditos](#10-uso-de-ia-generativa-y-créditos)

Anexo: [Documentación](#documentación)

## 1. Problema y usuario

En un crucero, el tiempo de verde se reparte entre actores con necesidades distintas. La Ley General de Movilidad y Seguridad Vial, en su artículo 6, ordena dar prioridad, en este orden, a las personas peatonas, a las ciclistas, al transporte público y, al final, a los vehículos particulares. Para aplicar esa jerarquía, alguien tiene que saber en cada momento qué actores hay en el crucero, y hoy eso depende de que una persona mire las cámaras.

**Usuario:** un operador o analista de movilidad que observa un crucero, en vivo o en video grabado. El sistema detecta peatones (`person`), ciclistas (`bicycle`), autobuses (`bus`) y autos (`car`) en cada cuadro, los cuenta y sugiere la prioridad del actor más vulnerable presente: `person > bicycle > bus > car`. La decisión sigue siendo de la persona. El sistema no se conecta a ningún semáforo y, si no ve nada confiable, no sugiere nada.

Contexto completo y cita de la ley: [`docs/caso_sector.md`](docs/caso_sector.md).

## 2. Integrantes

| Nombre | Código |
|---|---|
| Miguel Antonio Ruiz Vidaurri | 207583559 |

## 3. Conjunto de datos

### Resumen

| Aspecto | Detalle |
|---|---|
| Fuente | MIO-TCD *Localization*: cámaras de tráfico fijas de Canadá y Estados Unidos, con licencia CC BY-NC-SA 4.0. Solo `gt_train`, porque las etiquetas del test oficial no son públicas |
| Subconjunto | 10 000 imágenes: train 7 000 (162 grupos de escena), val 1 500 (154) y test 1 500 (154) |
| Selección | Entran todas las imágenes con `person` o `bicycle` (4 925), las clases escasas que deciden la selección del modelo; el resto se completa al azar con semilla fija |
| Clases | `pedestrian → person`; `car`, `pickup_truck` y `work_van → car`; `bus`; `bicycle`. Camiones, motos y vehículos genéricos se ignoran |
| Objetos en test | 433 `bus`, 233 `bicycle`, 1 279 `person` y 4 896 `car` |
| Fuera de distribución (OOD) | 100 imágenes de COCO `val2017` con semáforo (813 objetos): fotos tomadas desde la calle, no desde una cámara elevada |
| Descarga | Release [`data-v1`](https://github.com/CCMarv/prioridad-semaforica-zmg/releases/tag/data-v1) de este repositorio (282 314 976 bytes, con su SHA-256 en `src/config.py`), mediante `src/prepare_dataset.py --download` |

Origen, etiquetado, distribución por clase, subgrupos (día/noche, resolución, tamaño de objeto), sesgos y privacidad: **[datasheet](docs/datasheet.md)**. Fuentes originales, licencias y reconstrucción desde cero: [`data/README.md`](data/README.md).

### Partición sin fuga

- **El problema.** Una cámara fija produce muchos cuadros casi idénticos, donde solo cambian los vehículos. Si se reparten al azar, el modelo se examina con escenas que ya vio al entrenar y las métricas salen infladas. MIO-TCD no indica de qué cámara viene cada imagen.
- **Cómo se resolvió.**
  - Cada imagen se reduce a una huella: una miniatura en gris de 32×32 donde casi solo queda el fondo.
  - Las imágenes de la misma resolución con similitud de 0.80 o más se unen en un grupo de escena, encadenadas con *union-find*.
  - Cada grupo completo va a un solo split, y una comprobación automática detiene el script si algún grupo queda partido ([`src/prepare_dataset.py`](src/prepare_dataset.py)).
- **Por qué así.** Un split aleatorio pondría la misma cámara en train y en test. Un umbral más bajo uniría más cuadros de la misma cámara, pero el encadenamiento formaría grupos demasiado grandes para repartirlos entre splits.

Ninguna decisión se tomó con test:

| Decisión | Datos con los que se tomó |
|---|---|
| Umbral de escena (0.80) y umbral de brillo para día/noche | Imágenes de `gt_train` que **no** entran al subconjunto (3 000 para el umbral de escena) |
| Parada temprana y mejor época | val |
| Modelo ganador y tamaño de entrada | val: latencia sobre 200 imágenes y recall de `person` y `bicycle` |
| Revisión de etiquetas y validación de día/noche | train y val |
| Métricas finales | test y OOD, **una sola vez**, después de elegir el modelo |

**Auditoría de la fuga residual.** El autor revisó a mano 50 imágenes de test junto a su vecina más parecida de train: 7 pares eran de la misma cámara, que la huella no unió por cambios de luz, tráfico o encuadre. Se estima que entre el 7 % y el 26 % de test tiene en train una imagen de su misma cámara (intervalo de Wilson al 95 %). La fuga se declara y no se corrigió a la vista de test, así que **las métricas de test pueden ser optimistas** ([datasheet, sección 8](docs/datasheet.md#8-partición-sin-fuga-y-su-auditoría)).

### Desbalance y calidad de etiquetas

- **Desbalance.** En train, `car` tiene 37.4 veces las cajas de `bus`. Las imágenes de train con `bus` o `bicycle` se repiten 2 veces en la lista de entrenamiento, y el factor baja a 22.3. Solo baja eso porque esas imágenes también traen autos. Val y test no se tocan.
- **Revisión manual.** Se revisaron 25 imágenes de train y val, elegidas con semilla, y 1 tenía un error (**4.0 %**): una persona sin caja. La corrección se aplica antes de entrenar ([`docs/revision_etiquetas.csv`](docs/revision_etiquetas.csv)).
- Gráficas de distribución y desbalance: [`notebooks/01_exploracion_y_etiquetas.ipynb`](notebooks/01_exploracion_y_etiquetas.ipynb).

## 4. Arquitectura

```mermaid
flowchart LR
    A["MIO-TCD gt_train"] --> B["prepare_dataset.py<br/>mapeo a 4 clases, partición<br/>por escena, sobremuestreo"]
    C["COCO val2017<br/>100 imágenes OOD"] --> B
    B -->|train y val| D["train.py en Colab T4<br/>yolov8n y yolov8s, 640 px,<br/>parada temprana"]
    D --> E["evaluate.py en CPU<br/>exporta a ONNX, mide latencia<br/>y recall en val, elige"]
    E --> F["models/best.onnx"]
    F --> G["test y OOD<br/>una sola vez"]
    F --> H["app/demo.py<br/>cámara o video, umbral,<br/>estado y prioridad"]
```

### Por qué YOLOv8 y por qué `yolov8n`

La tarea pide detectar en tiempo real, en CPU y sobre cámaras fijas. YOLOv8 es un detector de una sola pasada, con pesos preentrenados en COCO y exportación directa a ONNX. Para justificar el tamaño con un experimento propio, se ajustaron dos variantes de la misma familia con la misma configuración: `yolov8n` (3.1 M de parámetros) y `yolov8s` (11.1 M). Así se aísla el efecto del tamaño.

**La regla se fijó antes de ver resultados.** Compiten las versiones ONNX cuya mediana de latencia en esta CPU sea de 80 ms o menos. Ese límite deja margen para que la demo completa quede por encima de 10 FPS. Entre ellas, gana la de mayor recall promedio de `person` y `bicycle` en val, porque omitir a un vulnerable es el error más caro.

Resultados en val ([`eval/results/comparison.csv`](eval/results/comparison.csv); latencia por imagen sobre 200 imágenes de val, tras 10 de calentamiento, con preproceso, red y NMS):

| Modelo | Formato | Tamaño (MiB) | mAP50-95 val | Recall `person` | Recall `bicycle` | Promedio | Mediana (ms) | p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `yolov8n` | `.pt` | 6.19 | 0.5228 | 0.4591 | 0.7654 | 0.6122 | 41.46 | 58.55 |
| **`yolov8n`** | **ONNX** | 12.18 | 0.5206 | 0.4646 | 0.7654 | **0.6150** | **56.41** | 62.25 |
| `yolov8s` | `.pt` | 21.48 | 0.5380 | 0.4715 | 0.7284 | 0.5999 | 99.20 | 150.54 |
| `yolov8s` | ONNX | 42.68 | 0.5372 | 0.4615 | 0.7270 | 0.5943 | 157.37 | 171.93 |

**Gana `yolov8n` a 640 px.** Es el único que cumple la latencia, y aunque los dos cumplieran también ganaría: `yolov8s` suma 0.017 de mAP50-95, pero tarda casi el triple y encuentra menos peatones y ciclistas. No hizo falta bajar el tamaño de entrada a 480 o 416 px. Exportar a ONNX cambió el mAP50-95 en 0.0022 (`yolov8n`) y 0.0008 (`yolov8s`). En este equipo, ONNX resultó más lento que `.pt`, y así se reporta. Más detalle en [`docs/robustez_y_despliegue.md`](docs/robustez_y_despliegue.md).

### Entrenamiento

- **Configuración** ([`src/config.py`](src/config.py)):
  - ajuste fino desde los pesos de COCO, a 640 px;
  - máximo 50 épocas, con parada temprana (`patience` 10);
  - `weight_decay` 0.0005, lote 16 y semilla 42;
  - en una GPU T4 de Colab ([`notebooks/00_entrenamiento_colab.ipynb`](notebooks/00_entrenamiento_colab.ipynb)).
- **Control del sobreajuste.** La mejor época de ambos candidatos fue la 37. Después, la pérdida de cajas en val sube ligeramente mientras la de train sigue bajando: un sobreajuste leve. La parada temprana lo cortó, y los pesos versionados son los de la época 37. Curvas y diagnóstico: [`notebooks/02_curvas_y_comparacion.ipynb`](notebooks/02_curvas_y_comparacion.ipynb).
- **Corte de `yolov8s`.** Se detuvo en la época 45 de 50 porque la cuenta gratuita llegó al tope de cómputo de Colab. Como su mejor época llevaba 8 sin superarse, la parada temprana habría llegado en la 47: le faltaron como mucho 2 épocas. En total se usaron 201.18 minutos de GPU, con un costo monetario de 0 MXN ([`docs/costos.md`](docs/costos.md)).

## 5. Resultados principales

`models/best.onnx` (`yolov8n`, 640 px), evaluado **una sola vez** en test (1 500 imágenes de MIO-TCD) y en OOD (100 de COCO), después de elegir el modelo en val. Fuentes: [`eval/results/test_metrics.json`](eval/results/test_metrics.json) y [`eval/results/ood_metrics.json`](eval/results/ood_metrics.json).

| Clase (test) | Objetos | Precisión | Recall | F1 | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| `bus` | 433 | 0.891 | 0.577 | 0.701 | 0.670 | 0.568 |
| `bicycle` | 233 | 0.633 | 0.593 | 0.613 | 0.610 | 0.384 |
| `person` | 1 279 | 0.670 | 0.481 | 0.560 | 0.526 | 0.251 |
| `car` | 4 896 | 0.889 | 0.757 | 0.817 | 0.858 | 0.607 |
| **Macro** | 6 841 | **0.771** | **0.602** | **0.673** | **0.666** | **0.453** |

| Conjunto | mAP50 | mAP50-95 | Recall macro | Recall `person` | Recall `bicycle` |
|---|---:|---:|---:|---:|---:|
| Test (MIO-TCD) | 0.666 | 0.453 | 0.602 | 0.481 | 0.593 |
| OOD (COCO) | 0.097 | 0.050 | 0.156 | 0.135 | 0.122 |

El promedio macro da el mismo peso a las cuatro clases. Si se promediara por caja, los autos, que son mayoría, taparían a peatones y ciclistas.

### El costo de los errores

Los errores no pesan lo mismo:

- **Omitir a un peatón o a un ciclista** es lo más grave: podría dejarlo sin prioridad.
- **Una falsa alarma** solo produce una sugerencia que el operador descarta al mirar la imagen.

El costo más alto cae donde el modelo es más débil. El peatón es la clase peor detectada (recall 0.481), y la matriz de confusión muestra que el error dominante es **no ver** el objeto, no confundirlo. Con confianza ≥ 0.25, el 37 % de las personas, el 32 % de los autobuses y el 27 % de las bicicletas de test terminan como fondo. Entre clases, solo 16 de 233 bicicletas se toman por persona. Por eso el modelo se eligió por su recall de vulnerables, y por eso la demo nunca interpreta «sin detecciones» como vía libre. Más detalle en el [informe ético](docs/informe_etico.md).

![Matriz de confusión normalizada de best.onnx en test](docs/figuras/confusion_matrix_test.png)

*Matriz de confusión normalizada de `best.onnx` en test, con confianza ≥ 0.25. La genera `src/evaluate.py`.*

**Qué mira el modelo.** Al tapar zonas de la imagen con un parche gris (sensibilidad por oclusión), la confianza de un peatón detectado cae solo cuando se tapa su cuerpo. El modelo usa a la persona, no el fondo.

![Mapa de oclusión de un acierto: person con confianza 0.87](docs/figuras/oclusion_acierto.png)

*Sensibilidad por oclusión de un acierto (`person`, confianza 0.87, imagen de test `00003826`). La genera `notebooks/03_interpretabilidad.ipynb`. Fotografía de MIO-TCD, CC BY-NC-SA 4.0.*

**Fuera de su dominio, el modelo casi no funciona:** en las fotos de COCO, tomadas a la altura de una persona, el mAP50-95 cae de 0.453 a 0.050.

**Más resultados:**

- **Robustez.** Ante oscuridad, desenfoque y ruido, ninguna degradación hunde al modelo; el desenfoque es la que más resta: el mAP50 baja de 0.692 a 0.658. Ver [`eval/robustez.ipynb`](eval/robustez.ipynb).
- **Subgrupos.** Las cámaras de 342×228 rinden peor que las de 720×480: mAP50-95 de 0.331 contra 0.454. Ver [`eval/auditoria_subgrupos.ipynb`](eval/auditoria_subgrupos.ipynb).
- **Errores.** Cinco errores de test, agrupados por tipo y con una hipótesis de su causa, en [`docs/interpretabilidad.md`](docs/interpretabilidad.md).
- Resumen de todo lo anterior: [`docs/robustez_y_despliegue.md`](docs/robustez_y_despliegue.md).

## 6. Instalación y reproducción

### Inicio rápido

Requiere Python 3.13 y git; corre en CPU. Se recomienda un entorno virtual.

```bash
git clone https://github.com/CCMarv/prioridad-semaforica-zmg.git
cd prioridad-semaforica-zmg
pip install -r requirements.txt
python src/prepare_dataset.py --download
python src/evaluate.py
```

| # | Comando | Qué hace y qué produce |
|---:|---|---|
| 1–2 | `git clone`, `cd` | Baja el código, los pesos entrenados (`models/yolov8n.pt` y `models/yolov8s.pt`) y los resultados versionados |
| 3 | `pip install` | Instala las versiones fijadas con `==` (PyTorch para CPU, Ultralytics, ONNX Runtime, OpenCV y otras) |
| 4 | `prepare_dataset.py --download` | Baja el subconjunto del Release `data-v1`, verifica su SHA-256 y lo extrae en `data/processed/` (train, val y test). Además, vuelve a bajar de COCO las 100 imágenes OOD. Se probó desde el Release público el 3 de diciembre de 2026 y tardó unos **3.5 minutos** |
| 5 | `evaluate.py` | Exporta ambos candidatos a ONNX, mide su latencia y su exactitud en val y aplica la regla de selección. Después evalúa al ganador una sola vez en test y en OOD. Reescribe `models/best.onnx`, `eval/results/comparison.csv`, `hardware.json`, `test_metrics.json` y `ood_metrics.json`, y la matriz de confusión de `docs/figuras/` |

Las latencias dependen del equipo: las del repositorio corresponden al hardware de la [sección 7](#7-cómo-correr-la-demo).

### Reproducibilidad

- **Versiones fijadas** en [`requirements.txt`](requirements.txt) y semilla 42 en [`src/config.py`](src/config.py), donde viven todas las constantes compartidas.
- **Reentrenar** se hace en Colab con GPU T4 mediante [`notebooks/00_entrenamiento_colab.ipynb`](notebooks/00_entrenamiento_colab.ipynb), que usa `src/train.py`. En CPU tardaría días y sobrescribiría los pesos de `models/`. Los registros de cada entrenamiento están en `eval/results/<candidato>_results.csv`, `_args.yaml` y `_training.json`.
- **Reconstruir el conjunto desde MIO-TCD completo** (3.7 GB), con el SHA-256 de cada fuente: [`data/README.md`](data/README.md).

### Estructura del repositorio

```text
prioridad-semaforica-zmg/
├── README.md, MODEL_CARD.md, LICENSE, requirements.txt
├── app/            # demo en tiempo real (demo.py)
├── data/           # README de fuentes y licencias; los datos se descargan, no se versionan
├── docs/           # datasheet, caso del sector, costos, robustez, ética, interpretabilidad, defensa
│   └── figuras/    # figuras de los documentos, cada una con el script que la genera
├── eval/           # notebooks de robustez y de subgrupos
│   └── results/    # métricas, comparación, hardware y registros de entrenamiento
├── models/         # pesos entrenados (.pt) y el modelo desplegado (best.onnx)
├── notebooks/      # entrenamiento en Colab, exploración, curvas e interpretabilidad
└── src/            # config.py, prepare_dataset.py, train.py y evaluate.py
```

## 7. Cómo correr la demo

```bash
python app/demo.py --source ruta/video.mp4
```

Con `--source 0`, la demo usa la cámara web en lugar de un video. Por defecto carga `models/best.onnx`, corre en CPU y sin internet, y no guarda imágenes ni detecciones. Se sale con `q`.

![Ventana de la demo con cajas, estado, prioridad y FPS sobre un video de la ZMG](docs/figuras/demo_captura.png)

*Captura de `app/demo.py` con `best.onnx` sobre el video de la ZMG que aparece en el video de respaldo, tomada por el autor. En este cuadro, el estado es `OK` y la prioridad, `PERSON`, por las dos personas del cruce peatonal. El contador marca 13.6 FPS y 58 ms de inferencia, y el umbral está en 0.35.*

| En pantalla | Detalle |
|---|---|
| Cajas | Clase y confianza de cada detección |
| Umbral | Deslizador de 0.10 a 0.90, con 0.35 al inicio; se ajusta sin volver a analizar el cuadro |
| Estado | `OK`, `BAJA CONFIANZA` (hay detecciones, pero ninguna supera el umbral) o `SIN DETECCIONES` |
| Prioridad sugerida | El actor más vulnerable presente; `INDETERMINADA` si el estado no es `OK` |
| Conteo y rendimiento | Objetos por clase, FPS del ciclo completo y ms de inferencia |
| Aviso fijo | «Apoyo a la decision - no controla semaforos» |

Si la fuente falla, si la lectura de un cuadro falla o si un cuadro da error, la demo muestra un mensaje y reintenta. Solo se detiene, con un mensaje legible, tras 30 fallas seguidas. Un video que termina vuelve a empezar.

### Hardware y rendimiento

| | |
|---|---|
| **Equipo** | Intel Core i3-10105F a 3.70 GHz (8 hilos lógicos), 16 GB de RAM, sin GPU compatible con CUDA, Windows 11 ([`eval/results/hardware.json`](eval/results/hardware.json), [`docs/costos.md`](docs/costos.md)) |
| **Inferencia** | Mediana de **56.41 ms** por imagen (p95 de 62.25 ms) con `best.onnx` a 640 px, medida por `src/evaluate.py` |
| **FPS en pantalla** | Alrededor de **13 FPS**, con ligera fluctuación, sobre un video de una calle de la ZMG de 1920×1080. Los observó el autor en el contador de la demo mientras grababa la pantalla para el video de respaldo; la grabación también usa la CPU |

## 8. Video de respaldo

**[Video de la demo en Google Drive](https://drive.google.com/file/d/1wdKGrk8qh1REyHV5jJ9NuFiONk6fxds2/view?usp=sharing)**: el arranque, el video en flujo, las cajas con su confianza, el deslizador de umbral, los estados y el contador de FPS. Si la demo en vivo falla durante la defensa, se usa este video.

## 9. Limitaciones

- **Dominio.** MIO-TCD proviene de Canadá y Estados Unidos, no de la ZMG, y el desempeño local no se ha medido. Fuera de su dominio (COCO), el mAP50-95 cae de 0.453 a 0.050.
- **Fuga residual.** Entre el 7 % y el 26 % de test puede compartir cámara con train, así que las métricas de test pueden ser optimistas.
- **Peatones.** El modelo omite a más de la mitad (recall 0.481 en test). En los casos analizados, las fallas se concentran en objetos pequeños, lejanos o cortados por el borde.
- **Baja resolución.** Las cámaras de 342×228 rinden peor (mAP50-95 de 0.331), con un subgrupo pequeño de 119 imágenes.
- **Entrenamiento de `yolov8s` incompleto.** Se cortó en la época 45 de 50; le faltaron como mucho 2 épocas.
- **Alcance.**
  - No detecta camiones, motos, vehículos de emergencia ni personas con discapacidad como categoría propia.
  - Analiza cada cuadro por separado, sin seguimiento.
  - No se midieron la lluvia, el deslumbramiento ni el desglose por tamaño de objeto.
- **Uso.** La salida no controla semáforos ni debe usarse para sanciones, vigilancia o conteos oficiales.

Los usos previstos y no previstos, los sesgos y las mitigaciones están en la **[model card](MODEL_CARD.md)**.

## 10. Uso de IA generativa y créditos

### Herramientas de IA generativa

| Herramienta | Para qué se usó |
|---|---|
| **Gemini** (Google) | Investigación previa: la problemática de la prioridad semafórica y ejemplos de uso. Sirvió de base para la versión temprana del plan |
| **Claude Code** (Anthropic) | Planeación de la implementación; escritura y validación del código (`src/`, `app/`), de los notebooks de análisis y de sus salidas; borradores de los documentos de `docs/`, de la model card, de este README y de las diapositivas de la defensa |

### Flujo de trabajo con Claude Code

Cada paso del proyecto siguió el mismo ciclo:

1. **Discutir** el objetivo del paso y lo que exige la rúbrica.
2. **Revisar opciones**, con sus costos y riesgos (por ejemplo, un split aleatorio frente a uno por escena, o `yolov8n` frente a `yolov8s`).
3. **Elegir.** El autor decidía la implementación.
4. **Escribir el código.** Claude Code lo escribía según lo elegido.
5. **Validar.** Se ejecutaba y se revisaban las salidas, los casos de error y que cada cifra saliera de un script o notebook del repositorio.
6. **Revisión del autor y commit.** El autor revisaba cada cambio y hacía él mismo cada commit, como filtro final. Claude Code no ejecutó comandos de Git que modificaran el repositorio.

### Lo que hizo el autor

- **Decisiones del proyecto:** el conjunto de datos, las clases y su mapeo, los umbrales de escena y de noche (a partir de los mosaicos de calibración), la regla de selección y los recortes de alcance.
- **Entrenamiento** en Colab, y la decisión de cerrar `yolov8s` en la época 45 sin reentrenar.
- **Revisiones manuales:**
  - las 25 imágenes de la revisión de etiquetas;
  - los 50 pares de la auditoría de fuga;
  - el mosaico de validación de día/noche;
  - que no hubiera rostros ni placas legibles en las figuras y en el video.
- **Video:** la grabación del video de respaldo y la observación de los FPS.
- **Verificación** de los resultados y de los documentos antes de cada commit.

Toda cifra del repositorio sale de un script o de un notebook versionado. La única excepción son los ~13 FPS en pantalla, observados por el autor.

### Créditos y licencias

- **Código:** AGPL-3.0 ([`LICENSE`](LICENSE)).
- **Datos de MIO-TCD:** CC BY-NC-SA 4.0 ([`docs/MIO-TCD_LICENSE.md`](docs/MIO-TCD_LICENSE.md)). El subconjunto curado se distribuye bajo la misma licencia, solo para uso no comercial. Cita: Z. Luo, F. B. Charron, C. Lemaire, J. Konrad, S. Li, A. Mishra, A. Achkar, J. Eichel y P.-M. Jodoin, «MIO-TCD: A New Benchmark Dataset for Vehicle Classification and Localization», *IEEE Transactions on Image Processing*, 2018. DOI: [10.1109/TIP.2018.2848705](https://doi.org/10.1109/TIP.2018.2848705).
- **Datos de COCO (OOD):**
  - Las anotaciones son CC BY 4.0 ([`docs/COCO_LICENSE.md`](docs/COCO_LICENSE.md)).
  - Las imágenes no se redistribuyen: cada una conserva la licencia de Flickr de su autor.
  - Cita: T.-Y. Lin et al., «Microsoft COCO: Common Objects in Context», *ECCV*, 2014. DOI: [10.1007/978-3-319-10602-1_48](https://doi.org/10.1007/978-3-319-10602-1_48).
- **Figuras con fotografías de MIO-TCD:** CC BY-NC-SA 4.0 ([`docs/figuras/README.md`](docs/figuras/README.md)).
- **Pesos:** derivan de los pesos preentrenados de Ultralytics (AGPL-3.0) y se entrenaron con MIO-TCD, así que son de uso no comercial y con atribución.
- **Librerías:** Ultralytics YOLOv8, PyTorch, ONNX Runtime, OpenCV, NumPy, pandas y Matplotlib (versiones en [`requirements.txt`](requirements.txt)).

## Documentación

| Documento | Contenido |
|---|---|
| [`MODEL_CARD.md`](MODEL_CARD.md) | Detalles del modelo, usos previstos y no previstos, sesgos, limitaciones y mitigaciones |
| [`docs/datasheet.md`](docs/datasheet.md) | Fuente, etiquetado, distribución, subgrupos, partición y auditoría de fuga, revisión de etiquetas, sesgos y privacidad |
| [`docs/caso_sector.md`](docs/caso_sector.md) ([PDF](docs/caso_sector.pdf)) | Sector, problema, usuario y límites, con la cita de la LGMSV |
| [`docs/robustez_y_despliegue.md`](docs/robustez_y_despliegue.md) | Latencia antes y después de ONNX, robustez, OOD, subgrupos y riesgos de despliegue |
| [`docs/interpretabilidad.md`](docs/interpretabilidad.md) | Sensibilidad por oclusión y cinco errores analizados |
| [`docs/informe_etico.md`](docs/informe_etico.md) ([PDF](docs/informe_etico.pdf)) | Privacidad, costo de los errores y supervisión humana |
| [`docs/costos.md`](docs/costos.md) | Hardware, minutos de GPU, almacenamiento y costo monetario |
| [`docs/defensa.md`](docs/defensa.md) ([PDF](docs/defensa.pdf)) | Guion y diapositivas de la defensa |
| [`docs/figuras/README.md`](docs/figuras/README.md) | Índice de figuras, con el origen y la licencia de cada una |
| [`data/README.md`](data/README.md) | Fuentes, descarga, licencias y reconstrucción del conjunto |
| [`notebooks/00_entrenamiento_colab.ipynb`](notebooks/00_entrenamiento_colab.ipynb) | Entrenamiento en Colab T4 |
| [`notebooks/01_exploracion_y_etiquetas.ipynb`](notebooks/01_exploracion_y_etiquetas.ipynb) | Exploración, desbalance, auditoría de fuga y revisión de etiquetas |
| [`notebooks/02_curvas_y_comparacion.ipynb`](notebooks/02_curvas_y_comparacion.ipynb) | Curvas de entrenamiento y diagnóstico de sobreajuste |
| [`notebooks/03_interpretabilidad.ipynb`](notebooks/03_interpretabilidad.ipynb) | Oclusión y figura de los cinco errores |
| [`eval/robustez.ipynb`](eval/robustez.ipynb) | Degradaciones: oscuridad, desenfoque y ruido |
| [`eval/auditoria_subgrupos.ipynb`](eval/auditoria_subgrupos.ipynb) | Métricas por iluminación y resolución |
| [`eval/results/`](eval/results/) | Métricas, comparación de candidatos, hardware y registros de entrenamiento |
