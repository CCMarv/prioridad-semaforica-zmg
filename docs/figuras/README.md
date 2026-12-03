# Figuras

Las figuras de esta carpeta las genera `notebooks/01_exploracion_y_etiquetas.ipynb` a partir del conjunto que prepara `src/prepare_dataset.py`.

| Archivo | Contenido |
|---|---|
| `clases_por_split.png` | Instancias e imágenes por clase y split |
| `desbalance_sobremuestreo.png` | Instancias de train antes y después del sobremuestreo |
| `iluminacion_resolucion.png` | Proporción día/noche por split y resolución de las imágenes de MIO-TCD |
| `tamano_objetos.png` | Tamaño de objeto (pequeño, mediano, grande) por clase y split |
| `dia_noche_miotcd.jpg` | Mosaico de 30 imágenes de train+val para validar el umbral día/noche |
| `auditoria_fuga.jpg` | Mosaico de 50 imágenes de test junto a su vecina más parecida de train |
| `revision/` | Las 25 imágenes de train+val revisadas a mano, con sus cajas numeradas (ver `docs/revision_etiquetas.csv`) |

## Licencia de las figuras con fotografías

`dia_noche_miotcd.jpg`, `auditoria_fuga.jpg` y las imágenes de `revision/` contienen fotografías del **MIOvision Traffic Camera Dataset (MIO-TCD)**, modificadas: reducidas, recortadas en mosaico y con rótulos y cajas dibujados encima. Lo mismo ocurre con las imágenes incrustadas en las salidas de `notebooks/01_exploracion_y_etiquetas.ipynb`.

Como obras derivadas de MIO-TCD, se distribuyen bajo la licencia **CC BY-NC-SA 4.0** (<https://creativecommons.org/licenses/by-nc-sa/4.0/>), no bajo la licencia del código (`LICENSE`, AGPL-3.0). La cita requerida y las condiciones están en [`docs/MIO-TCD_LICENSE.md`](../MIO-TCD_LICENSE.md).

Las gráficas (`.png`) solo contienen estadísticas del conjunto, sin fotografías.

Las fotografías del conjunto fuera de distribución (COCO) **no** se incluyen en ninguna figura: cada una conserva la licencia de Flickr de su autor, y varias no permiten publicar versiones modificadas. Su mosaico de validación día/noche se genera localmente y no se versiona.
