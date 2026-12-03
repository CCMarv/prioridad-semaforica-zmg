# Interpretabilidad y análisis de errores

Qué mira el modelo cuando detecta, y en qué se equivoca. Las figuras salen de `notebooks/03_interpretabilidad.ipynb` y se guardan en `docs/figuras/`; todas usan imágenes de test de MIO-TCD, nunca fotos de COCO.

## 1. Método: sensibilidad por oclusión

Se tapa una zona de la imagen con un parche gris de 64 píxeles y se vuelve a detectar. Si la confianza de la detección cae mucho, esa zona era importante para el modelo. El parche recorre toda la imagen en pasos de 32 píxeles, y con las caídas se arma un mapa de calor. En cada posición se toma la mejor detección de la misma clase cuya caja se traslape al menos en 0.5 (IoU) con la original.

Se eligió porque se explica sin derivadas ni capas internas: tapar y medir. Su costo es que requiere una predicción por cada posición del parche.

## 2. Tres casos

| Caso | Figura | Interpretación |
|---|---|---|
| Un acierto: `person` 0.87, imagen `00003826` | [`oclusion_acierto.png`](figuras/oclusion_acierto.png) | La caída se concentra sobre el cuerpo de la persona: tapar esa zona le quita hasta unos 0.6 de confianza, y tapar el resto de la escena, incluida la camioneta, casi no la cambia. El modelo usa a la persona, no el contexto |
| El falso positivo más confiable: `car` 0.93, imagen `00008602` | [`oclusion_falso_positivo.png`](figuras/oclusion_falso_positivo.png) | En la imagen sí hay un auto rojo, cortado por el borde izquierdo, que no tiene etiqueta. El mapa se concentra sobre ese auto. Es más probable una **etiqueta faltante** que un error del modelo |
| Baja confianza: `bicycle` 0.40, imagen `00005039` | [`oclusion_baja_confianza.png`](figuras/oclusion_baja_confianza.png) | Un ciclista pequeño y lejano. Tapar el ciclista o su entorno inmediato le quita casi toda la confianza (hasta unos 0.35 de 0.40): la detección depende de pocos píxeles |

## 3. Errores por tipo

Candidatos a error en test (confianza 0.25, IoU 0.5), agrupados en omisión, falso positivo y confusión de clase. Sobre las primeras 300 imágenes de test hubo 398 falsos positivos, 291 omisiones y 17 confusiones de clase (`eval/results/error_candidates.csv`). Se eligieron 5 con una regla fija: el falso positivo más confiable, la confusión más confiable de `bus` y la de `person`, y la primera omisión de `person` y de `bicycle`. Las causas son hipótesis a partir de la imagen, no algo medido.

![Cinco errores de test](figuras/errores_test.jpg)

*Los cinco errores, numerados como en la tabla: en verde, las etiquetas reales; en rojo, la caja del error (`notebooks/03_interpretabilidad.ipynb`, última sección).*

| # | Tipo | Imagen | Hipótesis de causa | Mitigación posible |
|---:|---|---|---|---|
| 1 | Falso positivo (`car` 0.93) | `00008602` | Auto real cortado por el borde, sin etiqueta: error de anotación, no del modelo | Revisar las etiquetas de los objetos en los bordes; el 4.0 % de error de la revisión de 25 imágenes apunta en la misma dirección |
| 2 | Confusión `bus` → `car` (0.91) | `00020719` | Autobús visto desde arriba y de espaldas, en una vista cenital poco común; hay pocos autobuses en train | Más ejemplos de autobuses desde ángulos altos; el sobremuestreo de `bus` ya va en esa dirección |
| 3 | Confusión `person` → `bicycle` (0.85) | `00001139` | Persona etiquetada como peatón que va con una bicicleta: la frontera entre peatón y ciclista es ambigua en la anotación | Definir una regla única para personas con bicicleta; para la prioridad, el costo es bajo, porque ambas clases son vulnerables |
| 4 | Omisión de `person` | `00000561` | Persona cortada por el borde inferior de la imagen, junto a la marca de fecha: solo se ve una parte del cuerpo | Más ejemplos de objetos cortados por el borde; para la demo, encuadrar la cámara de modo que el cruce peatonal quede lejos de los bordes |
| 5 | Omisión de `bicycle` | `00009875` | Cruce concurrido con muchas personas y bicicletas pequeñas y superpuestas; las cajas encimadas pueden perderse en la supresión de duplicados (NMS) | Más ejemplos de escenas concurridas; revisar el umbral de IoU de NMS |

## 4. Límites del análisis

- La oclusión muestra qué zonas cambian la confianza, no por qué. Un mapa que señala el cuerpo de una persona no prueba que el modelo «entienda» qué es una persona.
- Un parche gris no es neutral: también puede crear bordes que el modelo no esperaba.
- Tres casos y cinco errores ilustran el comportamiento, pero no lo miden. Las tasas de error están en `eval/results/test_metrics.json`.
- **Conclusión.** En los casos vistos, el modelo responde al objeto y no al fondo. Sus fallas se concentran en objetos pequeños, lejanos o en el borde, y parte de los «errores» son etiquetas faltantes o ambiguas. Eso coincide con la omisión como error dominante en test (`MODEL_CARD.md`, sección 5).
