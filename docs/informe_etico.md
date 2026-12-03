# Informe ético

Este informe revisa los riesgos éticos del detector y de su demo: privacidad, sesgos, el costo de cada tipo de error, las mitigaciones y la supervisión humana. No repite la ficha del modelo: los usos previstos y no previstos, la lista de sesgos y la tabla de mitigaciones están en [`MODEL_CARD.md`](../MODEL_CARD.md), y aquí solo se enlazan.

## 1. Privacidad

- **Datos de entrenamiento.** MIO-TCD contiene imágenes de vía pública con personas y vehículos. Sus fuentes no indican si se anonimizaron rostros o placas, y el autor revisó a mano las imágenes que aparecen en las figuras sin encontrar rostros distinguibles ni placas legibles (detalle en la sección 11 del [datasheet](datasheet.md)).
- **Qué produce el modelo.** Solo cajas, clases y confianzas. No reconoce rostros, no lee placas y no sigue a una persona de un cuadro a otro.
- **Qué guarda la demo.** `app/demo.py` muestra los cuadros en pantalla y no escribe imágenes, video ni detecciones en disco. Funciona sin internet, así que nada sale del equipo.
- **Video de la ZMG usado en la demo.** Muestra una calle desde una posición elevada. El autor lo revisó el 3 de diciembre de 2026 y no encontró rostros distinguibles a esa distancia y resolución, así que se publicó sin difuminar. El video de respaldo enlazado en el README lo muestra.
- **Figuras.** Las fotos de COCO nunca aparecen en figuras; las de MIO-TCD se reproducen bajo su licencia, que cubre los derechos de autor pero no el consentimiento de las personas fotografiadas.

## 2. Sesgos

Los sesgos de los datos y su efecto esperado en el modelo están en la sección 6 de [`MODEL_CARD.md`](../MODEL_CARD.md). Desde el punto de vista ético, el más delicado es que las personas aparecen sobre todo pequeñas y lejanas: si el modelo las omite más que a los autos, la herramienta fallaría justo con quien la jerarquía de movilidad pone primero. Cuánto ocurre se mide por iluminación y resolución en [`robustez_y_despliegue.md`](robustez_y_despliegue.md). Resultado: en test, el recall de `person` (0.481) es el más bajo de las cuatro clases, y las cámaras de baja resolución rinden peor (mAP50-95 de 0.331 contra 0.454). La comparación por tamaño de objeto no se hizo.

## 3. Costo de los errores

Los dos errores posibles no pesan lo mismo:

- **Falso negativo (omitir a un actor que sí está).** Omitir a un peatón o a un ciclista es el error más grave: si la sugerencia se usara para dar paso a otros, la persona omitida quedaría expuesta. Por eso el modelo se eligió por su recall de `person` y `bicycle`, y por eso «no veo a nadie» se muestra como `SIN DETECCIONES` con prioridad `INDETERMINADA`, nunca como vía libre.
- **Falso positivo (ver un actor que no está).** Un peatón inexistente produce, a lo sumo, una sugerencia de prioridad innecesaria, que el operador descarta al mirar la imagen. Cuesta tiempo y confianza en la herramienta, pero no pone a nadie en riesgo.
- **Confusión de clase.** Tomar a un ciclista por peatón mantiene la prioridad alta; tomar a un peatón por auto la baja, y equivale en la práctica a un falso negativo.

Recall y precisión por clase en test (`eval/results/test_metrics.json`, confianza mínima de Ultralytics): `person` 0.481 y 0.670; `bicycle` 0.593 y 0.633; `bus` 0.577 y 0.891; `car` 0.757 y 0.889. El costo más alto cae donde el modelo es más débil: omite a más de la mitad de los peatones. Con confianza ≥ 0.25, el 37 % de las personas de test no se detecta, y solo 16 de 233 bicicletas se toman por persona ([matriz de confusión](figuras/confusion_matrix_test.png)). Errores concretos analizados: [`interpretabilidad.md`](interpretabilidad.md).

## 4. Mitigaciones

Las mitigaciones implementadas, con el archivo donde vive cada una, están en la sección 8 de [`MODEL_CARD.md`](../MODEL_CARD.md). En resumen: un estado `INDETERMINADA` cuando no hay detecciones confiables, la selección del modelo por el recall de los usuarios vulnerables, el sobremuestreo de las clases escasas, la partición por escena y un aviso fijo en pantalla.

## 5. Supervisión humana

- La demo es un apoyo a la decisión: no se conecta a ningún semáforo, y la ventana lo dice en todo momento («Apoyo a la decision - no controla semaforos»).
- La persona que opera ve siempre las cajas, la confianza de cada una, el estado del detector y el umbral, y puede mover el umbral con un deslizador.
- Antes de cualquier uso real haría falta medir el desempeño con video de la ZMG, definir quién responde por una decisión tomada con la herramienta y revisar el marco legal local de videovigilancia. Nada de eso está dentro de este proyecto.
