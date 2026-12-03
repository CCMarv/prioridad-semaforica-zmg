# Model card: detector de actores viales para prioridad semafórica

Ficha del modelo que usa la demo (`app/demo.py`). Describe para qué sirve, para qué no, sus sesgos, sus limitaciones y las mitigaciones implementadas. Es el único lugar del repositorio donde viven los usos, los sesgos y las mitigaciones; los demás documentos enlazan aquí. Lo que aún no tiene una ejecución que lo respalde se marca como **PENDIENTE**.

## 1. Detalles del modelo

| Campo | Valor |
|---|---|
| Tarea | Detección de objetos (cajas y clase) en imágenes de cámaras de tráfico |
| Clases | `0 bus`, `1 bicycle`, `2 person`, `3 car` |
| Arquitectura | YOLOv8 de Ultralytics; candidatos `yolov8n` y `yolov8s`. Ganador: **`yolov8n`** (3.1 M de parámetros), elegido por `src/evaluate.py` en val: es el único con latencia ONNX de 80 ms o menos (mediana de 56.41 ms; `yolov8s`, 157.37 ms) y tiene el mayor recall promedio de `person` y `bicycle` (0.615 contra 0.594). Ver [`eval/results/comparison.csv`](eval/results/comparison.csv) |
| Pesos de partida | Preentrenados en COCO por Ultralytics |
| Entrenamiento | 640 px, máximo 50 épocas con `patience=10`, `weight_decay=0.0005`, semilla 42; GPU T4 de Colab. `yolov8n`: 47 épocas (parada temprana), 97.69 min. `yolov8s`: 45 épocas, 103.49 min, **cortado** por el tope de cómputo de Colab (ver sección 7). Mejor época de ambos: la 37, que es la de los pesos de `models/` ([curvas](notebooks/02_curvas_y_comparacion.ipynb)) |
| Formato de despliegue | ONNX (`models/best.onnx`), en CPU con ONNX Runtime |
| Tamaño de entrada en despliegue | 640 px. El ganador cumple la latencia a ese tamaño, así que no hizo falta bajar a 480 ni a 416 (decidido en val) |
| Salida | Cajas con clase y confianza. La demo agrega una prioridad sugerida: `person > bicycle > bus > car` |
| Versión del código | **PENDIENTE** (commit etiquetado `v1.0-final`) |

## 2. Uso previsto

- **Usuario:** un operador o analista de movilidad que observa un crucero semaforizado (ver [`docs/caso_sector.md`](docs/caso_sector.md)).
- **Qué hace:** detecta peatones, ciclistas, autobuses y autos en cada cuadro de una cámara fija o de un video, los cuenta y **sugiere** cuál debería tener prioridad según la jerarquía de movilidad.
- **Cómo se usa:** como apoyo a la decisión de una persona, que siempre ve las cajas, la confianza y el estado del detector antes de actuar.
- **Dónde:** en una computadora local, en CPU y sin internet (`app/demo.py`).

## 3. Usos no previstos

El modelo **no** debe usarse para:

- **Controlar semáforos reales.** La salida no se conecta a ningún controlador, no tiene ventanas temporales ni seguimiento, y un falso negativo podría dejar a un peatón sin tiempo de cruce. La ventana de la demo lo recuerda siempre: «Apoyo a la decision - no controla semaforos».
- **Fotoinfracciones o sanciones.** No identifica vehículos ni placas y no fue evaluado para ese fin.
- **Vigilancia o identificación de personas.** Solo produce cajas y clases; no reconoce rostros ni sigue a nadie entre cuadros.
- **Conteos oficiales o estudios de aforo.** No se midió su exactitud de conteo, y omite objetos pequeños o tapados.
- **Detectar vehículos de emergencia, camiones, motocicletas o personas con discapacidad como categoría propia.** Esas clases no existen en el modelo.
- **Uso comercial.** Los datos de entrenamiento (MIO-TCD) son CC BY-NC-SA 4.0 (sección 7).

## 4. Datos

Entrenado y evaluado con un subconjunto de MIO-TCD Localization (7 000 imágenes de train, 1 500 de val y 1 500 de test, partidas por escena para evitar fuga) y probado fuera de distribución con 100 imágenes de COCO `val2017`. Todo el detalle está en [`docs/datasheet.md`](docs/datasheet.md).

## 5. Desempeño

Las métricas de test y OOD están en `eval/results/test_metrics.json` y `eval/results/ood_metrics.json`, y se resumen en el README. La latencia, la robustez y los subgrupos están en [`docs/robustez_y_despliegue.md`](docs/robustez_y_despliegue.md). Resumen de `best.onnx` a 640 px, evaluado una sola vez en cada conjunto:

| Conjunto | mAP50 | mAP50-95 | Precisión macro | Recall macro | Recall `person` | Recall `bicycle` |
|---|---:|---:|---:|---:|---:|---:|
| Test (MIO-TCD, 1 500 imágenes) | 0.666 | 0.453 | 0.771 | 0.602 | 0.481 | 0.593 |
| OOD (COCO, 100 imágenes) | 0.097 | 0.050 | 0.213 | 0.156 | 0.135 | 0.122 |

- **El peatón, la clase más importante para la prioridad, es la que peor se detecta en test:** el modelo encuentra menos de la mitad (recall 0.481; mAP50-95 0.251).
- **El error dominante es la omisión, no la confusión entre clases.** Con confianza ≥ 0.25, el 37 % de las personas, el 32 % de los autobuses y el 27 % de las bicicletas de test no se detectan, y las clases casi no se confunden entre sí ([matriz de confusión](docs/figuras/confusion_matrix_test.png)).
- **Fuera de su dominio, el modelo casi no funciona:** en las fotos de COCO, el mAP50-95 cae de 0.453 a 0.050.
- **Latencia en CPU** (i3-10105F): mediana de 56.41 ms por imagen en ONNX.

## 6. Sesgos

Los sesgos de los datos están en la sección 10 del datasheet. Su efecto esperado sobre el modelo:

- **Geográfico:** las cámaras son de Canadá y Estados Unidos. En la ZMG cambian los vehículos (más pickups, transporte público distinto), la infraestructura y el comportamiento de peatones y ciclistas. El desempeño local no se ha medido.
- **Por tamaño de objeto:** las personas aparecen sobre todo pequeñas, justo la clase más importante para la prioridad. El efecto medido por tamaño está en la sección 4 de [`docs/robustez_y_despliegue.md`](docs/robustez_y_despliegue.md).
- **Por iluminación:** la noche es minoritaria en train. La comparación de noche contra día está en la misma sección.
- **Por cámara:** pocas cámaras aportan muchas imágenes, así que el modelo puede ajustarse a sus fondos.
- **Por mapeo de clases:** pickups y vans de trabajo cuentan como `car`; los vehículos lejanos que MIO-TCD etiqueta como `motorized_vehicle` no tienen caja, y el modelo puede aprender a ignorarlos.

## 7. Limitaciones

- MIO-TCD no proviene de la ZMG, y sus imágenes son de resolución moderada (720×480 y 342×228), algunas de baja calidad.
- La prueba OOD con COCO no valida el desempeño local, y puede ser optimista porque los pesos base se preentrenaron en COCO (en otra partición).
- El modelo analiza cada cuadro por separado: no sigue objetos ni acumula evidencia en el tiempo.
- La revisión propia de etiquetas cubrió solo 25 imágenes (4.0 % con algún error); el proceso de etiquetado original no está documentado.
- El entrenamiento de `yolov8s` no terminó por sí solo: se cortó en la época 45 de 50 cuando la cuenta gratuita llegó al tope de unidades de cómputo de Colab, y no se reanudó. Su mejor época (la 37) llevaba 8 épocas sin superarse, así que, con `patience` 10, la parada temprana habría llegado en la época 47, a menos que la 46 o la 47 la superaran. Detalle en [`docs/costos.md`](docs/costos.md) y en el notebook 02.
- La latencia y los FPS dependen del equipo; los medidos corresponden al hardware de `eval/results/hardware.json`.

**Licencias:** el código es AGPL-3.0 (`LICENSE`). Los datos de MIO-TCD son CC BY-NC-SA 4.0 ([`docs/MIO-TCD_LICENSE.md`](docs/MIO-TCD_LICENSE.md)) y las anotaciones de COCO, CC BY 4.0 ([`docs/COCO_LICENSE.md`](docs/COCO_LICENSE.md)). Los pesos de `models/` (incluido `best.onnx`) derivan de pesos preentrenados de Ultralytics, distribuidos bajo AGPL-3.0, y se entrenaron con MIO-TCD, CC BY-NC-SA 4.0. Por eso se distribuyen bajo AGPL-3.0, solo para uso no comercial y con atribución a MIO-TCD.

## 8. Mitigaciones implementadas

| Riesgo | Mitigación | Dónde |
|---|---|---|
| Interpretar «no veo a nadie» como vía libre | Sin detecciones confiables, el estado es `SIN DETECCIONES` o `BAJA CONFIANZA` y la prioridad es `INDETERMINADA` | `app/demo.py` (`detection_status`, `suggest_priority`) |
| Pocas imágenes de autobús y bicicleta | Las imágenes de train con esas clases se repiten 2 veces en la lista de entrenamiento | `src/prepare_dataset.py` |
| Métricas infladas por fuga entre cámaras | Partición por grupos de escena; ningún grupo se repite entre splits | `src/prepare_dataset.py`, datasheet sección 8 |
| Elegir un modelo que omite a los vulnerables | El ganador es el de mayor recall de `person` y `bicycle` en val entre los que cumplen la latencia | `src/evaluate.py` |
| Ajustar el modelo al examen | Test se evalúa una sola vez, después de elegir en val | `src/evaluate.py` |
| Que la salida se tome como orden | Aviso fijo en pantalla y umbral visible y ajustable por el operador | `app/demo.py` |
| Errores de etiqueta | Revisión de 25 imágenes y corrección aplicada antes de entrenar | `docs/revision_etiquetas.csv` |

La supervisión humana y el costo de los errores se discuten en [`docs/informe_etico.md`](docs/informe_etico.md).
