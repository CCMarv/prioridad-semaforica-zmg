# Figuras

Cada figura indica el script o notebook que la genera. Las de exploración salen de `notebooks/01_exploracion_y_etiquetas.ipynb`, a partir del conjunto que prepara `src/prepare_dataset.py`.

| Archivo | Contenido |
|---|---|
| `clases_por_split.png` | Instancias e imágenes por clase y split |
| `desbalance_sobremuestreo.png` | Instancias de train antes y después del sobremuestreo |
| `iluminacion_resolucion.png` | Proporción día/noche por split y resolución de las imágenes de MIO-TCD |
| `tamano_objetos.png` | Tamaño de objeto (pequeño, mediano, grande) por clase y split |
| `dia_noche_miotcd.jpg` | Mosaico de 30 imágenes de train+val para validar el umbral día/noche |
| `auditoria_fuga.jpg` | Mosaico de 50 imágenes de test junto a su vecina más parecida de train |
| `curvas_yolov8n.png`, `curvas_yolov8s.png` | Pérdidas y mAP por época de cada candidato, con la mejor época (`notebooks/02_curvas_y_comparacion.ipynb`) |
| `confusion_matrix_test.png` | Matriz de confusión normalizada de `best.onnx` en test, con confianza ≥ 0.25 (`src/evaluate.py`) |
| `robustez_degradaciones.png` | mAP50 y recall de `person` y `bicycle` ante oscuridad, desenfoque y ruido (`eval/robustez.ipynb`) |
| `oclusion_acierto.png`, `oclusion_falso_positivo.png`, `oclusion_baja_confianza.png` | Sensibilidad por oclusión en tres imágenes de test (`notebooks/03_interpretabilidad.ipynb`) |
| `errores_test.jpg` | Cinco errores de test con sus etiquetas reales y la caja del error (`notebooks/03_interpretabilidad.ipynb`) |
| `demo_captura.png` | Captura de pantalla de `app/demo.py` con `best.onnx` sobre el video de la ZMG del video de respaldo, tomada por el autor y recortada a la ventana de la demo |
| `revision/` | Las 25 imágenes de train+val revisadas a mano, con sus cajas numeradas (ver `docs/revision_etiquetas.csv`) |

## Licencia de las figuras con fotografías

`dia_noche_miotcd.jpg`, `auditoria_fuga.jpg`, las tres figuras `oclusion_*.png`, `errores_test.jpg` y las imágenes de `revision/` contienen fotografías del **MIOvision Traffic Camera Dataset (MIO-TCD)**, modificadas: reducidas, recortadas en mosaico y con rótulos y cajas dibujados encima. Lo mismo ocurre con las imágenes incrustadas en las salidas de `notebooks/01_exploracion_y_etiquetas.ipynb` y `notebooks/03_interpretabilidad.ipynb`.

Como obras derivadas de MIO-TCD, se distribuyen bajo la licencia **CC BY-NC-SA 4.0** (<https://creativecommons.org/licenses/by-nc-sa/4.0/>), no bajo la licencia del código (`LICENSE`, AGPL-3.0). La cita requerida y las condiciones están en [`docs/MIO-TCD_LICENSE.md`](../MIO-TCD_LICENSE.md).

`demo_captura.png` no proviene de MIO-TCD ni de COCO: es un cuadro del video de la ZMG que usa la demo, el mismo que muestra el video de respaldo. El autor revisó ese video y no encontró rostros distinguibles (ver `docs/informe_etico.md`, sección 1).

Las demás gráficas (`.png`) solo contienen estadísticas, sin fotografías.

Las fotografías del conjunto fuera de distribución (COCO) **no** se incluyen en ninguna figura: cada una conserva la licencia de Flickr de su autor, y varias no permiten publicar versiones modificadas. Su mosaico de validación día/noche se genera localmente y no se versiona.
