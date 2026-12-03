# Licencia de los datos: COCO (conjunto fuera de distribución)

El conjunto fuera de distribución (OOD) de este proyecto usa 100 imágenes de **COCO val2017** y etiquetas derivadas de sus anotaciones, obtenidas de <https://cocodataset.org/>.

## Anotaciones

Según los términos de uso de COCO, «las anotaciones de este conjunto, junto con su sitio web, pertenecen al COCO Consortium y se distribuyen bajo una licencia Creative Commons Attribution 4.0». Licencia: **Creative Commons Atribución 4.0 Internacional (CC BY 4.0)**, <https://creativecommons.org/licenses/by/4.0/legalcode>.

Cambios hechos a las anotaciones originales (`instances_val2017.json`):

- Se conservan solo las cajas de `bus`, `bicycle`, `person` y `car`, renombradas a las 4 clases del proyecto.
- Se excluyen las cajas marcadas `iscrowd`, que cubren multitudes sin instancias separadas.
- Las cajas se convierten al formato YOLO (centro, ancho y alto normalizados), en la carpeta `labels/ood/`.

## Imágenes

Las imágenes **no se incluyen** en el paquete. El COCO Consortium no es dueño de sus derechos de autor: cada imagen proviene de Flickr y su uso debe respetar los Términos de Uso de Flickr. El archivo `ood_sources.csv` guarda la URL de cada imagen y el script `src/prepare_dataset.py --download` las vuelve a bajar desde ahí.

## Cita

T.-Y. Lin, M. Maire, S. Belongie, J. Hays, P. Perona, D. Ramanan, P. Dollár y C. L. Zitnick, "Microsoft COCO: Common Objects in Context", *European Conference on Computer Vision (ECCV)*, 2014. DOI: 10.1007/978-3-319-10602-1_48.
