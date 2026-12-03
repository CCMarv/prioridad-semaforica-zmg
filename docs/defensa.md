# Notas del orador: defensa de 12 minutos

Notas para las 15 diapositivas de [`defensa.pdf`](defensa.pdf). Siguen el orden del [README](../README.md): cada bloque indica su tiempo, las diapositivas que cubre y lo que se dice. Las cifras salen de `eval/results/` y de los documentos de `docs/`. La única excepción son los ~13 FPS de la demo, que observó el autor en pantalla.

| Bloque | Diapositivas | Tiempo |
|---|---|---:|
| 1. Problema y usuario | 1–2 | 1.5 min |
| 2. Datos y partición sin fuga | 3–4 | 2.5 min |
| 3. Arquitectura, experimento y entrenamiento | 5–7 | 2 min |
| 4. Resultados | 8–10 | 2 min |
| 5. Reproducción y demo en vivo | 11–12 | 2.5 min |
| 6. Límites, ética y uso de IA | 13–14 | 1.5 min |
| Cierre y preguntas | 15 | — |

## 1. Problema y usuario (1.5 min · diapositivas 1–2)

- El sistema detecta peatones, ciclistas, autobuses y autos en cámaras de tráfico fijas y **sugiere** a quién dar prioridad en un crucero. Es apoyo a la decisión: no controla semáforos.
- En un crucero, el verde se reparte entre actores con necesidades distintas. La Ley General de Movilidad y Seguridad Vial (artículo 6) da prioridad, en este orden, a quien camina, a quien va en bicicleta y al transporte público; el vehículo particular va al final.
- Para aplicar esa jerarquía, alguien tiene que saber en cada momento quién está en el crucero, y hoy eso depende de que una persona mire las cámaras.
- **Usuario:** un operador o analista de movilidad. El sistema cuenta los actores y sugiere al más vulnerable presente: `person > bicycle > bus > car`. La decisión sigue siendo suya. Si no ve nada confiable, no sugiere nada.

## 2. Datos y partición sin fuga (2.5 min · diapositivas 3–4)

**Diapositiva 3, MIO-TCD.**

- **Fuente.** MIO-TCD Localization: cámaras fijas de Canadá y Estados Unidos, con licencia CC BY-NC-SA 4.0. Solo se usa `gt_train`, porque las etiquetas del test oficial no son públicas.
- **Subconjunto.** 10 000 imágenes: 7 000 / 1 500 / 1 500. Entran todas las que tienen peatón o bicicleta (4 925), las clases escasas que deciden la selección; el resto se elige al azar con semilla.
- **Clases.** `pedestrian` pasa a `person`; `car`, `pickup_truck` y `work_van` pasan a `car`, porque ante el semáforo cumplen el mismo rol.
- **Desbalance.** En train, `car` tiene 37.4 veces las cajas de `bus`. Las imágenes con autobús o bicicleta se repiten 2 veces y el factor baja a 22.3. Baja solo eso porque esas imágenes también traen autos.
- **Calidad de etiquetas.** Revisé a mano 25 imágenes: 4.0 % tenía algún error, y se corrigió antes de entrenar.
- **OOD.** 100 imágenes de COCO con semáforo.
- **Descarga.** Los datos se publican en el Release `data-v1`.

**Diapositiva 4, la partición: el punto más delicado.**

- **Problema.** Una cámara fija produce cuadros casi idénticos. Con un split aleatorio, la misma escena caería en train y en test, y las métricas saldrían infladas. MIO-TCD no dice de qué cámara viene cada imagen.
- **Solución.**
  - Cada imagen se reduce a una huella gris de 32×32, donde casi solo queda el fondo.
  - Las imágenes con similitud ≥ 0.80 se unen con union-find.
  - Cada grupo va completo a un solo split, y una comprobación automática lo verifica.
- **Test nunca decide** (tabla de la diapositiva):
  - los umbrales se calibraron con imágenes fuera del subconjunto;
  - la época, el modelo y el tamaño se eligieron con val;
  - test y OOD se evaluaron una sola vez, al final.
- **Auditoría honesta.** Revisé a mano 50 pares test–train y 7 eran de la misma cámara: la fuga residual estimada va del 7 % al 26 %. Lo declaro, y por eso test puede ser optimista.

## 3. Arquitectura, experimento y entrenamiento (2 min · diapositivas 5–7)

**Diapositiva 5, la arquitectura.**

- **Flujo.** Preparación de datos, entrenamiento en Colab T4, evaluación y selección en CPU, y `best.onnx` para test, OOD y la demo.
- **Por qué YOLOv8.** Es un detector de una sola pasada, preentrenado en COCO y exportable a ONNX para correr en CPU.
- **Experimento propio.** Dos tamaños de la misma familia, `yolov8n` (3.1 M de parámetros) y `yolov8s` (11.1 M), con la misma configuración: así se aísla el efecto del tamaño.
- **La regla se fijó antes de ver resultados.** Entre los ONNX con mediana ≤ 80 ms en esta CPU, gana el de mayor recall de peatón y ciclista en val.
  - Los 80 ms dejan margen para pasar de 10 FPS.
  - Se usa el recall porque omitir a un vulnerable es el error más caro.

**Diapositiva 6, el resultado.**

- **Gana `yolov8n` a 640 px.** Es el único que cumple: 56.41 ms de mediana en ONNX, contra 157.37 ms de `yolov8s`.
- Aunque los dos cumplieran, también ganaría: `yolov8s` suma 0.017 de mAP50-95, pero encuentra menos vulnerables (0.594 contra 0.615).
- **Exportar a ONNX** cambió el mAP50-95 en 0.0022 y 0.0008. En esta CPU, ONNX salió más lento que PyTorch, y así lo reporto.

**Diapositiva 7, el entrenamiento.**

- Ajuste fino a 640 px, con máximo 50 épocas, `patience` 10, `weight_decay` 0.0005 y semilla 42.
- La mejor época fue la 37. Después, la pérdida de cajas en val sube ligeramente mientras la de train baja: es un sobreajuste leve. La parada temprana lo cortó, y los pesos son los de la 37.
- `yolov8s` se cortó en la época 45 por el tope gratuito de Colab. Como su mejor época llevaba 8 sin superarse, le faltaron como mucho 2 épocas.
- Costo total: 201 minutos de GPU y 0 pesos.

## 4. Resultados (2 min · diapositivas 8–10)

**Diapositiva 8, test.**

- Se evaluó una sola vez: mAP50 0.666 y mAP50-95 0.453. Los autos son los mejor detectados. El peatón, la clase más importante, es el peor: recall 0.481.
- **Costo de los errores.** Omitir a un peatón o ciclista es peor que una falsa alarma, que el operador descarta al mirar la imagen.
- **El error dominante es no ver, no confundir.** Con confianza ≥ 0.25 quedan como fondo:
  - el 37 % de las personas;
  - el 32 % de los autobuses;
  - el 27 % de las bicicletas.

  Solo 16 de 233 bicicletas se toman por persona. Por eso el modelo se eligió por el recall de vulnerables, y por eso «sin detecciones» nunca significa vía libre.

**Diapositiva 9, fuera de distribución, robustez y subgrupos.**

- **OOD.** En COCO, el mAP50-95 cae a 0.050. Son fotos tomadas a la altura de una persona, y el modelo aprendió la cámara elevada con objetos pequeños.
- **Robustez.** La oscuridad y el ruido casi no afectan; el desenfoque es lo que más resta (mAP50 de 0.692 a 0.658).
- **Subgrupos.** Las cámaras de 342×228 rinden peor (0.331 contra 0.454). De noche hay muy pocas personas para concluir.

**Diapositiva 10, interpretabilidad.**

- **Oclusión.** Si se tapa el cuerpo de la persona, la confianza cae hasta ~0.6; si se tapa el resto de la escena, casi no cambia. El modelo usa a la persona, no el fondo.
- **Cinco errores, por tipo.** El falso positivo más confiable es un auto real sin etiqueta. Los otros cuatro son:
  - un autobús visto desde arriba, tomado por auto;
  - una persona con bicicleta;
  - una persona cortada por el borde;
  - una bicicleta en una multitud.

## 5. Reproducción y demo en vivo (2.5 min · diapositivas 11–12)

**Diapositiva 11, cinco comandos** (unos 20 segundos).

- Clonar, instalar, `--download` y `evaluate.py`.
- La descarga verifica el SHA-256 y tarda unos 3.5 minutos.
- La evaluación usa los pesos versionados, sin reentrenar.

**Diapositiva 12, la demo.** Se corre con `python app/demo.py --source data/videos/opcion_b.mp4`, sin internet.

- **Mostrar:**
  - las cajas con clase y confianza;
  - el panel con prioridad, conteo, estado, FPS y ms;
  - el deslizador: subirlo hasta ver `BAJA CONFIANZA` y la prioridad `INDETERMINADA`, y luego bajarlo;
  - el aviso fijo de la parte inferior.
- **Decir:**
  - Unos 13 FPS en pantalla, en un i3-10105F sin GPU, con una inferencia de 56.41 ms de mediana.
  - Ante una fuente caída o un cuadro dañado, la demo muestra un mensaje y reintenta; solo se detiene tras 30 fallas seguidas.
- **Respaldo:** si la demo falla, reproducir el video de respaldo enlazado en la sección 8 del README.

## 6. Límites, ética y uso de IA (1.5 min · diapositivas 13–14)

**Diapositiva 13, límites y ética.**

- **Límites:**
  - Los datos son de Norteamérica, y el desempeño en la ZMG no está medido; en COCO cae a 0.050.
  - La fuga residual puede hacer optimista a test.
  - El peatón es la clase peor detectada, y las cámaras de baja resolución rinden peor.
- **Ética:**
  - El modelo no identifica personas ni lee placas, y la demo no guarda nada.
  - Usos no previstos: control de semáforos, fotoinfracciones, vigilancia y conteos oficiales.
  - Mitigaciones: `INDETERMINADA`, selección por recall de vulnerables, partición por escena y el aviso fijo.
  - Siguiente paso: anotar video de la ZMG y medir antes de cualquier uso real.

**Diapositiva 14, uso de IA generativa.**

- **Herramientas:**
  - Gemini, para la investigación previa sobre la problemática y los ejemplos de uso, en la versión temprana del plan.
  - Claude Code, para planear la implementación, escribir y validar el código y sus salidas, y hacer borradores de documentos y diapositivas.
- **Ciclo de trabajo:** discutir, revisar opciones, elegir (yo), escribir, validar, y mi revisión con commit propio como filtro.
- **Lo que hice yo:**
  - las decisiones;
  - el entrenamiento;
  - las revisiones manuales de etiquetas, fuga, día/noche y rostros;
  - el video;
  - la verificación.

## Preguntas probables

- **¿Por qué no un split aleatorio?** Inflaría las métricas: la misma cámara caería en train y en test.
- **¿Por qué no sobremuestrear val o test?** Distorsionaría la medición; solo se sobremuestrea train.
- **¿Qué pasa si sube el umbral?** Menos falsas alarmas, pero más omisiones, que son el error caro.
- **¿Qué pasa si se baja el tamaño de entrada?** Gana velocidad, pero se pierden objetos pequeños, justo los peatones. No hizo falta: 640 px cumple.
- **¿Qué pasa si se quita `patience`?** Entrena las 50 épocas, con más costo y riesgo de sobreajuste; la mejor época fue la 37.
- **¿Por qué ONNX si salió más lento?** El formato de despliegue se fijó antes de medir, y la regla compara solo las versiones ONNX; con 56.41 ms cumple. La diferencia se reporta tal cual. Su causa no se midió, así que no se le atribuye ninguna.
- **¿Por qué el promedio macro?** Da el mismo peso a las cuatro clases. Por caja, los autos, que son mayoría, taparían a peatones y ciclistas.
- **¿Qué es NMS?** Elimina las cajas repetidas sobre el mismo objeto y se queda con la de mayor confianza.
- **¿Por qué importa el orden de `CLASS_NAMES`?** El índice de cada nombre es el ID de clase con el que se entrenaron los pesos.
- **¿Qué mide mAP50-95?** El promedio de la precisión media con umbrales de traslape (IoU) de 0.50 a 0.95. Premia las cajas bien ajustadas, no solo bien ubicadas.
- **¿Qué significa `INDETERMINADA`?** Que no hay detecciones confiables. No significa vía libre: el detector puede haber omitido a alguien.
- **¿Qué tan reproducible es?** Las versiones y la semilla (42, con `deterministic=True`) están fijas, y los pesos están versionados, así que la evaluación se reproduce sin reentrenar. Que un reentrenamiento dé exactamente los mismos pesos no se comprobó.
- **¿Para qué usaste la IA?** Ver la diapositiva 14. Las decisiones, el entrenamiento y las revisiones manuales son míos, y cada commit pasó por mi revisión.
