# Datos

Los datos no se versionan en Git. Este documento explica de dónde vienen, bajo qué licencia y cómo reconstruir el conjunto que usa el proyecto.

## Fuente principal: MIO-TCD Localization

Se usan las imágenes de cámaras de tráfico fijas del **MIOvision Traffic Camera Dataset (MIO-TCD)**, parte *Localization*, con licencia **CC BY-NC-SA 4.0**. Las condiciones y la cita requerida están en [`docs/MIO-TCD_LICENSE.md`](../docs/MIO-TCD_LICENSE.md). La descarga no requiere registro.

| Dato | Valor |
|---|---|
| URL | `https://tcd.miovision.com/static/dataset/MIO-TCD-Localization.tar` |
| Fecha de descarga | 2026-12-03, de 02:47:43Z a 03:08:15Z |
| Tamaño | 3 739 303 424 bytes |
| SHA-256 | `0801d0ee34e7fb211945cd5ef836551efadac3a1ec876b126608ec5fbe7fab64` |
| Contenido usado | `gt_train.csv` (351 549 cajas, sin encabezado) y `train/` (110 000 imágenes JPG) |

Solo se usa `gt_train.csv`, porque las etiquetas del test oficial no son públicas. El TAR se extrae en `data/raw/miotcd/`, y el script espera `data/raw/miotcd/MIO-TCD-Localization/gt_train.csv`.

### Mapeo a las 4 clases del proyecto

| MIO-TCD | Clase del proyecto |
|---|---|
| `bus` | `bus` (0) |
| `bicycle` | `bicycle` (1) |
| `pedestrian` | `person` (2) |
| `car`, `pickup_truck`, `work_van` | `car` (3) |
| `articulated_truck`, `single_unit_truck`, `motorcycle`, `motorized_vehicle`, `non-motorized_vehicle` | se ignoran |

Las cajas se recortan al borde de la imagen y se descartan las que quedan sin área. Una imagen sin cajas objetivo se conserva con su etiqueta vacía.

### Selección del subconjunto y partición

- **Tamaño:** 10 000 imágenes, repartidas en 7 000 de train, 1 500 de val y 1 500 de test.
- **Selección:** entran todas las imágenes con `bicycle` o `person` (4 925), porque son las clases más escasas y las que deciden la elección del modelo. El resto se completa al azar con semilla fija, por lo que la distribución de clases no es la natural de MIO-TCD.
- **Partición sin fuga:** MIO-TCD no indica la cámara de cada imagen, así que los cuadros de una misma escena se agrupan por similitud visual: miniatura gris de 32×32, umbral 0.80 y union-find. Cada grupo completo va a un solo split.
- **Calibración del umbral:** se hizo con imágenes que no forman parte del subconjunto, así que el split de test no intervino en ninguna decisión.
- **Sobremuestreo:** las imágenes de train con `bus` o `bicycle` aparecen dos veces en `train.txt`.

## Conjunto fuera de distribución (OOD): COCO 2017

Para la prueba OOD se eligen con semilla hasta 100 imágenes de COCO `val2017` que tienen un semáforo (`traffic light`) y al menos una caja de `bus`, `bicycle`, `person` o `car` que no sea `iscrowd`. Las cajas `iscrowd` se excluyen. En COCO las pickups se etiquetan como `truck`, una clase que aquí se ignora; esto difiere del mapeo de MIO-TCD.

| Dato | Valor |
|---|---|
| URL de anotaciones | `https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip` |
| Fecha de descarga | 2026-12-03, de 07:48:58Z a 07:50:37Z |
| Tamaño | 252 907 541 bytes |
| MD5 (coincide con el ETag del servidor) | `f4bbac642086de4f52a3fdda2de5fa2c` |
| SHA-256 | `113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268` |
| Licencia de las anotaciones | CC BY 4.0, según los términos de uso de cocodataset.org; aviso de atribución en [`docs/COCO_LICENSE.md`](../docs/COCO_LICENSE.md) |
| Licencia de las imágenes | La de Flickr de cada imagen; se registra por imagen en `ood_sources.csv` |

Se usa la dirección de S3 «path-style» porque `https://images.cocodataset.org` no presenta un certificado válido para su nombre. Así la descarga se hace cifrada sin recurrir a HTTP.

## Cómo reconstruir el conjunto

Todos los comandos se ejecutan desde la raíz del repositorio.

**Opción A: desde las fuentes originales.** Descarga los dos archivos y colócalos donde los espera el script:

```bash
mkdir -p data/raw/miotcd data/raw/coco
curl -L -o data/raw/miotcd/MIO-TCD-Localization.tar https://tcd.miovision.com/static/dataset/MIO-TCD-Localization.tar
tar -xf data/raw/miotcd/MIO-TCD-Localization.tar -C data/raw/miotcd    # crea data/raw/miotcd/MIO-TCD-Localization/
curl -L -o data/raw/coco/annotations_trainval2017.zip https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip
```

Compara el SHA-256 de cada archivo con el de las tablas de arriba (`sha256sum` en Linux, `certutil -hashfile <archivo> SHA256` en Windows). El ZIP de COCO se lee sin extraerlo. Después:

```bash
python src/prepare_dataset.py              # conjunto completo en data/processed y eval/results/split_metadata.csv
python src/prepare_dataset.py --limit 100  # prueba corta en data/smoke, sin OOD
python src/prepare_dataset.py --bundle     # además, data/miotcd_trainval.zip con train y val para Colab
python src/prepare_dataset.py --package    # además, data/miotcd_subset.zip publicable con los avisos de licencia de MIO-TCD y COCO
python src/prepare_dataset.py --download   # baja el subconjunto publicado, sin MIO-TCD completo
python src/prepare_dataset.py --calibrate  # muestra la calibración de los umbrales de escena y de noche
```

**Opción B: desde el subconjunto publicado.** `--download` baja el ZIP del subconjunto ya preparado, sin MIO-TCD completo. Enlace: <https://github.com/CCMarv/prioridad-semaforica-zmg/releases/download/data-v1/miotcd_subset.zip> (Release `data-v1`); SHA-256: `bd64c4153e8eb98641c8da83aa42b93df74fae016941a4cf64f0bdb0c4a5e7ac`. El ZIP no incluye las imágenes de COCO, cada una con su propia licencia; `--download` las vuelve a bajar desde las URL de `ood_sources.csv`.

`notebooks/01_exploracion_y_etiquetas.ipynb` necesita la opción A: usa la caché de huellas (`data/processed/cache/fingerprints.npz`), que solo genera la preparación completa y que el subconjunto publicado no incluye.

## Estructura de salida

```text
data/processed/
├── images/{train,val,test,ood}/   # JPG
├── labels/{train,val,test,ood}/   # YOLO: clase cx cy w h, normalizados
├── train.txt                      # rutas ./images/train/..., con sobremuestreo
├── dataset.yaml                   # train.txt, images/val, images/test, nombres de clase
├── ood.yaml
└── ood_sources.csv                # nombre, URL y licencia de cada imagen OOD
```

`eval/results/split_metadata.csv` registra una fila por imagen con las columnas `split,name,scene_group,resolution,lighting,n_bus,n_bicycle,n_person,n_car`. `scene_group` es el nombre de la imagen raíz de su grupo de escena, y `lighting` vale `day` o `night` según el brillo medio de la imagen.
