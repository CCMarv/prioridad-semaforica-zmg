# Interpretabilidad y análisis de errores

Qué mira el modelo cuando detecta, y en qué se equivoca. Las figuras salen de `notebooks/03_interpretabilidad.ipynb` y se guardan en `docs/figuras/`; todas usan imágenes de test de MIO-TCD, nunca fotos de COCO. Lo que aún no tiene una ejecución que lo respalde se marca como **PENDIENTE**.

## 1. Método: sensibilidad por oclusión

Se tapa una zona de la imagen con un parche gris de 64 píxeles y se vuelve a detectar. Si la confianza de la detección cae mucho, esa zona era importante para el modelo. El parche recorre toda la imagen en pasos de 32 píxeles, y con las caídas se arma un mapa de calor. En cada posición se toma la mejor detección de la misma clase cuya caja se traslape al menos en 0.5 (IoU) con la original.

Se eligió porque se explica sin derivadas ni capas internas: tapar y medir. Su costo es que requiere una predicción por cada posición del parche.

## 2. Tres casos

| Caso | Figura | Interpretación |
|---|---|---|
| Un acierto | **PENDIENTE** | **PENDIENTE** |
| Un falso positivo | **PENDIENTE** | **PENDIENTE** |
| Una detección de baja confianza | **PENDIENTE** | **PENDIENTE** |

## 3. Errores por tipo

Candidatos a error en test (confianza 0.25, IoU 0.5), agrupados en omisión, falso positivo y confusión de clase. El autor elige al menos 5 y propone, para cada uno, una hipótesis de causa y una mitigación posible.

| # | Tipo | Imagen | Hipótesis de causa | Mitigación posible |
|---:|---|---|---|---|
| 1 | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** |
| 2 | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** |
| 3 | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** |
| 4 | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** |
| 5 | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** |

## 4. Límites del análisis

- La oclusión muestra qué zonas cambian la confianza, no por qué. Un mapa que señala el cuerpo de una persona no prueba que el modelo «entienda» qué es una persona.
- Un parche gris no es neutral: también puede crear bordes que el modelo no esperaba.
- Tres casos y cinco errores ilustran el comportamiento, pero no lo miden. Las tasas de error están en `eval/results/test_metrics.json`.
- Conclusiones del autor: **PENDIENTE**.
