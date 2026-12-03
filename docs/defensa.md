# Guion de la defensa (12 minutos)

Guion para las diapositivas de `docs/defensa.pdf`. Cada bloque indica su tiempo, lo que se muestra y lo que se dice. Todas las cifras salen de `eval/results/`.

## 1. Problema y usuario (1.5 min)

- **Diapositiva:** foto de un crucero, la jerarquía de la movilidad y el usuario.
- **Qué decir:**
  - En un crucero, el verde se reparte entre peatones, ciclistas, transporte público y autos.
  - La Ley General de Movilidad y Seguridad Vial (artículo 6) da prioridad, en ese orden, a quien camina, a quien va en bicicleta, al transporte público y, al final, al auto particular.
  - El usuario es un operador o analista de movilidad que mira la cámara. El sistema detecta los actores, los cuenta y **sugiere** una prioridad. No controla semáforos: es apoyo a la decisión.

## 2. Datos (2.5 min)

- **Diapositivas:** clases por split (`figuras/clases_por_split.png`), desbalance (`figuras/desbalance_sobremuestreo.png`) y auditoría de fuga (`figuras/auditoria_fuga.jpg`).
- **Qué decir:**
  - **Fuente.** MIO-TCD Localization, cámaras fijas de tráfico, CC BY-NC-SA 4.0. 10 000 imágenes de `gt_train`: 7 000 / 1 500 / 1 500. Las etiquetas del test oficial no son públicas.
  - **Clases.** `pedestrian` pasa a `person`; `car`, `pickup_truck` y `work_van` pasan a `car`, porque ante el semáforo cumplen el mismo rol.
  - **El problema más delicado es la fuga.** Una cámara fija produce cuadros casi idénticos, y un split aleatorio pondría la misma escena en train y en test. Agrupamos por huella visual (miniatura de 32×32, similitud ≥ 0.80, union-find) y cada grupo va completo a un solo split. El umbral se calibró con imágenes fuera del subconjunto, nunca con test.
  - **Auditoría honesta.** En 50 pares test–train revisados a mano, 7 eran de la misma cámara: fuga residual estimada del 7 % al 26 %. Lo declaramos, y por eso test puede ser optimista.
  - **Desbalance.** Las imágenes con autobús o bicicleta se repiten 2 veces en train.
  - **Calidad de etiquetas.** Revisamos 25 imágenes y encontramos un 4.0 % con algún error.

## 3. Arquitectura y selección (2 min)

- **Diapositivas:** el diagrama del README y la tabla de `comparison.csv`.
- **Qué decir:**
  - **Modelo.** YOLOv8, preentrenado en COCO, ajustado a 640 px, con máximo 50 épocas y parada temprana (`patience` 10). Se entrenó en una T4 de Colab.
  - **Dos candidatos de la misma familia,** `yolov8n` y `yolov8s`, para aislar el efecto del tamaño.
  - **La regla se fijó antes de ver resultados:** entre los que corren a 80 ms o menos (mediana, ONNX, CPU), gana el de mayor recall de peatón y ciclista en val.
  - **Resultado.**
    - `yolov8s` tiene 0.017 más de mAP50-95, pero tarda 157 ms y no detecta más vulnerables (0.594 contra 0.615).
    - **Gana `yolov8n`:** 56.41 ms de mediana en ONNX.
  - **Exportar a ONNX** cambió el mAP en 0.002. En este equipo, ONNX salió más lento que PyTorch, y así lo reportamos.
  - **El corte de `yolov8s`.** Se cortó en la época 45 por el límite gratuito de Colab. Su mejor época llevaba 8 sin mejorar, así que le faltaron como mucho 2 épocas.

## 4. Métricas (2 min)

- **Diapositivas:** la tabla por clase de test, la matriz de confusión (`figuras/confusion_matrix_test.png`), las curvas (`figuras/curvas_yolov8n.png`) y test contra OOD.
- **Qué decir:**
  - **Test, evaluado una sola vez:** mAP50 0.666 y mAP50-95 0.453. Los autos son los mejor detectados (0.607). El peatón es el peor: recall 0.481 y mAP50-95 0.251.
  - **El error dominante es la omisión, no la confusión.** El 37 % de las personas queda como fondo; las clases casi no se mezclan.
  - **Costo del error.** Omitir a un peatón es peor que una falsa alarma. Por eso «sin detecciones» nunca significa vía libre.
  - **OOD (COCO, 100 imágenes):** el mAP50-95 cae a 0.050. El modelo aprendió el punto de vista de cámara elevada con objetos pequeños, y no generaliza a fotos tomadas a la altura de una persona.
  - Si hay tiempo, mostrar la degradación (`figuras/robustez_degradaciones.png`) y la oclusión.

## 5. Demo en vivo (2.5 min)

- `python app/demo.py --source data/videos/<video>.mp4`, sin internet.
- **Mostrar:**
  - las cajas con clase y confianza;
  - el panel con prioridad, conteo, estado, FPS y ms;
  - mover el deslizador hacia arriba hasta ver `BAJA CONFIANZA` y luego hacia abajo;
  - el aviso fijo en la parte inferior.
- **Mencionar** que una cámara desconectada o un cuadro dañado se manejan con mensajes y reintentos.
- **Respaldo:** si la demo falla, reproducir el video de respaldo del README.

## 6. Límites y ética (1.5 min)

- **Qué decir:**
  - **Datos de Norteamérica.** El desempeño en la ZMG no está medido, y OOD muestra que el cambio de dominio es severo.
  - **El peatón,** la clase más importante, es la peor detectada.
  - **Privacidad.** El modelo no identifica personas ni lee placas, y la demo no guarda nada en disco.
  - **Usos no previstos:** control real de semáforos, fotoinfracciones y vigilancia.
  - **Siguiente paso:** anotar video local de la ZMG y medir antes de cualquier uso real.

## Preguntas probables

- **¿Por qué no un split aleatorio?** Inflaría las métricas: la misma cámara caería en train y en test.
- **¿Por qué no sobremuestrear val o test?** Distorsionaría la medición; solo se sobremuestrea train.
- **¿Qué pasa si sube el umbral?** Menos falsas alarmas, pero más omisiones, que son el error caro.
- **¿Qué pasa si se baja el tamaño de entrada?** Más velocidad, pero se pierden objetos pequeños, justo los peatones. No hizo falta: 640 px cumple.
- **¿Qué pasa si se quita `patience`?** Entrena las 50 épocas, con más costo y riesgo de sobreajuste; la mejor época fue la 37.
- **¿Qué es NMS?** Elimina las cajas repetidas sobre el mismo objeto y se queda con la de mayor confianza.
- **¿Por qué importa el orden de `CLASS_NAMES`?** El índice de cada nombre es el ID de clase con el que se entrenaron los pesos.
- **¿Qué mide mAP50-95?** El promedio de la precisión media con umbrales de traslape (IoU) de 0.50 a 0.95. Premia cajas bien ajustadas, no solo bien ubicadas.
- **¿Qué tan reproducible es?** Las versiones y la semilla (42, con `deterministic=True`) están fijas, y los pesos están versionados, así que la evaluación se reproduce sin reentrenar. Que un reentrenamiento dé exactamente los mismos pesos no se comprobó.
