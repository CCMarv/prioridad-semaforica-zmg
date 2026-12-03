# Datasheet del conjunto de datos

Este documento describe el conjunto con el que se entrena y evalúa el detector del proyecto: de dónde viene, qué contiene, cómo se partió y qué limitaciones tiene. Todas las cifras se midieron sobre el conjunto preparado por `src/prepare_dataset.py` y se reproducen en `notebooks/01_exploracion_y_etiquetas.ipynb`.

## 1. Fuente y licencia

- **Fuente principal:** MIOvision Traffic Camera Dataset (MIO-TCD), parte *Localization*. Se usan solo las imágenes de `gt_train.csv` (110 000 imágenes y 351 549 cajas), porque las etiquetas del test oficial no son públicas. La URL, la fecha de descarga, el tamaño y el SHA-256 del archivo están en [`data/README.md`](../data/README.md).
- **Licencia:** CC BY-NC-SA 4.0. Las condiciones y la cita requerida están en [`MIO-TCD_LICENSE.md`](MIO-TCD_LICENSE.md). El subconjunto curado que publica este proyecto (selección, mapeo, corrección y partición) se distribuye bajo la misma licencia; el código se rige por la AGPL-3.0.
- **Conjunto fuera de distribución (OOD):** 100 imágenes de COCO `val2017` (sección 12). Según los términos de uso de cocodataset.org, las anotaciones de COCO se distribuyen bajo CC BY 4.0, que exige atribución; el aviso y los cambios hechos están en [`COCO_LICENSE.md`](COCO_LICENSE.md), que también va dentro del paquete publicado. Cada imagen conserva su licencia de Flickr (sección 12).
- **Subconjunto publicado para reproducir sin descargar MIO-TCD completo:** publicado como Release `data-v1` del repositorio, <https://github.com/CCMarv/prioridad-semaforica-zmg/releases/download/data-v1/miotcd_subset.zip>. El paquete pesa 282 314 976 bytes y su SHA-256 es `bd64c4153e8eb98641c8da83aa42b93df74fae016941a4cf64f0bdb0c4a5e7ac`; incluye los avisos de licencia de MIO-TCD y de COCO.

## 2. Tamaño y clases

| Conjunto | Imágenes | Grupos de escena |
|---|---:|---:|
| train | 7 000 | 162 |
| val | 1 500 | 154 |
| test | 1 500 | 154 |
| OOD (COCO) | 100 | — |

Cuatro clases, en el orden de sus identificadores: `0 bus`, `1 bicycle`, `2 person` y `3 car`.

**Selección del subconjunto.** Entran todas las imágenes de `gt_train` con `bicycle` o `person` (4 925), porque son las clases más escasas y las que deciden la elección del modelo. El resto, hasta 10 000, se completa al azar con semilla fija. Por eso la distribución de clases **no** es la natural de MIO-TCD.

## 3. Representatividad: el problema y el usuario

El proyecto detecta peatones, ciclistas, autobuses y autos en la imagen de una cámara de crucero para **sugerir** una prioridad semafórica (`person > bicycle > bus > car`). El usuario es un operador o analista de movilidad; la salida no controla semáforos.

**En qué representa el problema:**

- Las imágenes son de cámaras de tráfico fijas, el mismo punto de vista elevado que tendría una cámara en un crucero semaforizado.
- Incluye los cuatro actores que importan para la prioridad, con cajas de localización.
- Según la página oficial del dataset (consultada el 3 de diciembre de 2026), las imágenes fueron tomadas «at different times of the day and different periods of the year», por lo que hay escenas de día y de noche (sección 7).

**En qué no lo representa:**

- **Geografía:** según la misma página, las cámaras están en Canadá y Estados Unidos, no en la Zona Metropolitana de Guadalajara. Diseño vial, vehículos, rutas de autobús y comportamiento de peatones y ciclistas pueden diferir.
- **Calidad de imagen:** solo hay dos resoluciones, 720×480 y 342×228, menores que las de una cámara actual.
- **Clases ausentes:** no se detectan camiones, motocicletas, vehículos de emergencia ni personas con discapacidad como categoría propia (sección 5).
- No hay ninguna imagen de la ZMG en el conjunto; el desempeño local no se valida con estos datos.

## 4. Origen y etiquetado según su publicación

Lo que dice la página oficial del dataset (<https://tcd.miovision.com/challenge/dataset.html>, consultada el 3 de diciembre de 2026):

- Las imágenes provienen de «thousands of traffic cameras deployed all over Canada and the United States».
- Fueron seleccionadas «to cover a wide range of challenges».
- Sobre el etiquetado, solo indica que «each moving object has been carefully identified by nearly 200 persons».

Lo que dice el resumen de la publicación (Luo et al., *IEEE Transactions on Image Processing*, 2018, DOI 10.1109/TIP.2018.2848705; resumen consultado en PubMed, PMID 29994117, el 3 de diciembre de 2026):

- MIO-TCD reúne 786 702 imágenes anotadas, tomadas «at different times of the day and different periods of the year by hundreds of traffic surveillance cameras deployed across Canada and the United States».
- La parte *Localization* tiene 137 743 cuadros completos; la parte de clasificación, 648 959 recortes.

Las dos fuentes no coinciden en el número de cámaras: la página dice «thousands» y el resumen «hundreds». No se encontró una versión de acceso abierto del artículo completo, así que **no están documentados en las fuentes consultadas**:

- el número exacto de cámaras y su ubicación;
- quiénes etiquetaron, con qué herramienta y con qué instrucciones;
- el control de calidad de las anotaciones (revisión, acuerdo entre anotadores o tasa de error publicada).

La revisión propia de la sección 9 es la única medida de calidad de las etiquetas con la que cuenta este proyecto.

MIO-TCD no trae identificador de cámara, hora ni clima por imagen. Por eso la partición (sección 8) y los subgrupos (sección 7) se derivan de las propias imágenes.

## 5. Mapeo de clases

| MIO-TCD | Clase del proyecto |
|---|---|
| `bus` | `bus` |
| `bicycle` | `bicycle` |
| `pedestrian` | `person` |
| `car`, `pickup_truck`, `work_van` | `car` |
| `articulated_truck`, `single_unit_truck`, `motorcycle`, `motorized_vehicle`, `non-motorized_vehicle` | se ignoran |

`car` significa vehículo ligero particular: pickups y vans de trabajo cumplen el mismo rol ante el semáforo, y las pickups son comunes en la ZMG. Los camiones no se agrupan en `car` para no mezclar vehículos de carga.

Las cajas se recortan al borde de la imagen y se descartan las que quedan sin área. Una imagen sin objetos de las cuatro clases se conserva con etiqueta vacía. En el subconjunto se descartaron 4 139 cajas de categorías ignoradas y 2 sin área.

## 6. Distribución por clase y split

Instancias (cajas) por clase:

| Conjunto | `bus` | `bicycle` | `person` | `car` |
|---|---:|---:|---:|---:|
| train | 696 | 1 703 | 5 447 | 26 011 |
| val | 204 | 324 | 403 | 3 619 |
| test | 433 | 233 | 1 279 | 4 896 |
| OOD | 26 | 29 | 371 | 387 |

Imágenes que contienen cada clase:

| Conjunto | `bus` | `bicycle` | `person` | `car` |
|---|---:|---:|---:|---:|
| train | 547 | 1 231 | 3 043 | 6 243 |
| val | 181 | 270 | 274 | 1 376 |
| test | 369 | 144 | 450 | 1 368 |
| OOD | 20 | 20 | 75 | 76 |

![Instancias e imágenes por clase y split](figuras/clases_por_split.png)

**Desbalance y estrategia.** En train, `car` tiene 37.4 veces las cajas de `bus`, la clase menos frecuente. Las 1 733 imágenes de train con `bus` o `bicycle` aparecen dos veces en `train.txt` (8 733 líneas). El sobremuestreo no copia archivos: solo repite la línea de la imagen.

| Clase (train) | Antes | Después |
|---|---:|---:|
| `bus` | 696 | 1 392 |
| `bicycle` | 1 703 | 3 406 |
| `person` | 5 447 | 7 019 |
| `car` | 26 011 | 31 079 |

El factor de desbalance baja de 37.4 a 22.3. Baja menos de la mitad porque las imágenes duplicadas también contienen autos.

![Instancias de train antes y después del sobremuestreo](figuras/desbalance_sobremuestreo.png)

## 7. Subgrupos

**Iluminación.** MIO-TCD no indica la hora, así que cada imagen se etiqueta `night` si su brillo medio en gris (0 a 255) es menor que 100, y `day` en otro caso. El umbral se fijó con imágenes de `gt_train` que no entran al subconjunto.

| Conjunto | `day` | `night` | % noche |
|---|---:|---:|---:|
| train | 6 110 | 890 | 12.7 |
| val | 1 389 | 111 | 7.4 |
| test | 1 342 | 158 | 10.5 |
| OOD | 69 | 31 | 31.0 |

**Validación del umbral.** Se revisaron a mano 15 imágenes `day` y 15 `night` de train y val, sin mirar su brillo: 0 de 30 desacuerdos. El mosaico está en [`figuras/dia_noche_miotcd.jpg`](figuras/dia_noche_miotcd.jpg). Test no se usó en esta validación. El resultado en el OOD se reporta en la sección 12.

**Resolución.** MIO-TCD solo tiene dos:

| Resolución | train | val | test |
|---|---:|---:|---:|
| 720×480 | 6 330 | 1 152 | 1 381 |
| 342×228 | 670 | 348 | 119 |

El OOD de COCO tiene 37 resoluciones distintas en 100 imágenes.

![Proporción día/noche y resolución por split](figuras/iluminacion_resolucion.png)

**Tamaño de objeto.** Cada caja se clasifica por su área en píxeles de la imagen original, con los límites de COCO: pequeña bajo 32×32, mediana bajo 96×96 y grande el resto.

| Conjunto | % pequeño | % mediano | % grande |
|---|---:|---:|---:|
| train | 36.2 | 48.7 | 15.2 |
| val | 29.7 | 52.7 | 17.6 |
| test | 36.4 | 44.2 | 19.5 |
| OOD | 53.6 | 34.3 | 12.1 |

`person` es la clase más pequeña: en train, 3 475 de sus 5 447 cajas son pequeñas. `bus` es la más grande: 479 de 696 son grandes.

![Tamaño de objeto por clase y split](figuras/tamano_objetos.png)

## 8. Partición sin fuga y su auditoría

**El riesgo.** Una cámara fija produce muchos cuadros casi idénticos. Si unos caen en train y otros en test, el modelo se evalúa sobre escenas que ya vio y las métricas se inflan.

**El método.** MIO-TCD no indica la cámara de cada imagen, así que los cuadros de una misma escena se agrupan por similitud visual:

1. Cada imagen se reduce a una huella: una miniatura en gris de 32×32, desenfocada y normalizada.
2. Solo se comparan imágenes de la misma resolución.
3. Dos imágenes con similitud de 0.80 o más se unen en el mismo grupo, y los grupos se encadenan con union-find.
4. Cada grupo completo se asigna a un solo split, con semilla fija. Una comprobación automática verifica que ningún grupo aparece en dos splits.

Se formaron 470 grupos; el mayor tiene 3 136 imágenes y cabe completo en train. El umbral de 0.80 se calibró con 3 000 imágenes de `gt_train` que no entran al subconjunto, así que el split de test no intervino. Umbrales más bajos unirían más cuadros de la misma cámara, pero el encadenamiento formaría grupos demasiado grandes para repartirlos entre splits.

**La auditoría.** Para 50 imágenes de test elegidas con semilla se buscó su vecina más parecida en todo train, sin restringir la resolución, y el autor revisó los 50 pares a mano.

- 47 de los 50 pares tienen la misma resolución. Ningún par llega a 0.80 de similitud; la máxima es 0.790.
- **7 de los 50 pares son de la misma cámara** (14 %; intervalo de confianza del 95 % de Wilson: 7.0 % a 26.2 %).
- Los 7 son de 720×480, con similitudes de 0.669 a 0.790. La huella no los distingue del resto: la mediana de los 50 pares es 0.671, así que ningún umbral los separaría.

![Mosaico de la auditoría de fuga](figuras/auditoria_fuga.jpg)

*En cada recuadro, a la izquierda la imagen de test y a la derecha su vecina de train, con su similitud.*

**Fuga residual declarada.** Hay cuadros de una misma cámara que la huella no unió porque cambiaron la luz, el tráfico o el encuadre. Se estima que entre 7 % y 26 % de las imágenes de test tienen en train una imagen de su misma cámara. El conjunto no se modificó por este resultado: **las métricas en test pueden ser optimistas** y así se reportarán.

## 9. Revisión de etiquetas

Se eligieron con semilla 25 imágenes de train y val (23 y 2), y el autor las revisó a mano con dos criterios:

- un objeto cuenta como faltante solo si se reconoce con claridad por sí mismo; las siluetas lejanas que la calidad de la imagen vuelve indistinguibles no cuentan;
- lo que el mapeo ignora a propósito no es error; por ejemplo, una motocicleta y su conductor.

**Resultado:** 1 de 25 imágenes con al menos un error, es decir, **4.0 %** (`% error = imágenes con error / imágenes revisadas × 100`). El error es una persona sin caja en la imagen `00051445`. Con 25 imágenes la estimación es gruesa: indica que los errores no son frecuentes, pero no permite una cifra precisa.

**Corrección.** La caja faltante se registró en [`revision_etiquetas.csv`](revision_etiquetas.csv), y `prepare_dataset.py` la aplica antes del sobremuestreo. Tras regenerar el conjunto, las personas de train pasaron de 5 446 a 5 447; la partición y los demás conteos no cambiaron. Las 25 imágenes, con sus cajas numeradas, están en [`figuras/revision/`](figuras/revision/).

## 10. Sesgos conocidos

- **Geográfico:** cámaras de Canadá y Estados Unidos, no de la ZMG (sección 3).
- **De selección:** el subconjunto incluye todas las imágenes con peatón o bicicleta, así que estas clases están sobrerrepresentadas respecto de MIO-TCD completo. Además, la partición por escenas deja splits con proporciones distintas; por ejemplo, test tiene 369 imágenes con autobús y val 181, y la proporción nocturna va de 7.4 % en val a 12.7 % en train.
- **De tamaño:** las personas son mayormente pequeñas (sección 7), justo la clase más importante para la prioridad.
- **De iluminación:** la noche es minoritaria (12.7 % de train), y la etiqueta `day`/`night` es un indicador de brillo, no la hora real.
- **De clases ignoradas:** MIO-TCD usa `motorized_vehicle` para vehículos demasiado pequeños para clasificar (según su página oficial), y esa clase se ignora. Un auto lejano puede no tener caja `car`.
- **De concentración por cámara:** el grupo de escena mayor tiene 3 136 de las 7 000 imágenes de train, así que algunas cámaras pesan mucho más que otras en el entrenamiento.
- **De etiquetado:** el proceso de anotación original no está documentado en lo consultado (sección 4), y la revisión propia solo cubre 25 imágenes.

## 11. Privacidad

- Las imágenes son de vía pública y pueden mostrar personas y vehículos. Ni la página oficial ni el resumen de la publicación indican si se anonimizaron rostros o placas (sección 4).
- El autor revisó a mano todas las imágenes de MIO-TCD que aparecen en las figuras con fotografías: las 25 de la revisión de etiquetas, las 30 del mosaico día/noche y los 50 pares de la auditoría de fuga. En ninguna se distingue un rostro ni se lee una placa; a su juicio, la resolución original de las imágenes (720×480 y 342×228) lo impide. Es una muestra: el resto del subconjunto no se revisó una por una.
- Por eso las figuras de `docs/figuras/` reproducen esas fotografías sin difuminar. Ya son públicas en la descarga de MIO-TCD, a mayor resolución, y se reproducen bajo su licencia CC BY-NC-SA 4.0, como se explica en [`figuras/README.md`](figuras/README.md). Esa licencia cubre los derechos de autor, no el consentimiento de las personas que aparecen en las fotos.
- El proyecto no identifica personas: el detector solo produce cajas y clases. La demo no guarda imágenes, video ni detecciones en disco (`app/demo.py`).
- El conjunto OOD no se incluye en figuras ni en el paquete publicado; sus fotos se descargan desde COCO.

## 12. Conjunto fuera de distribución (OOD)

**Qué es.** 100 imágenes de COCO `val2017` elegidas con semilla entre las 154 que tienen un semáforo (`traffic light`) y al menos una caja de las cuatro clases que no sea `iscrowd`. Las cajas `iscrowd` se excluyen porque engloban a muchas personas en una sola caja. Sirve para ver cómo se comporta el modelo con fotos que no son de cámaras de tráfico fijas.

**En qué difiere de MIO-TCD:**

- Son fotos tomadas a mano, desde la calle, con 37 resoluciones distintas.
- Tienen más cajas pequeñas (53.6 %, contra 36.2 %, 29.7 % y 36.4 % en train, val y test).
- En COCO las pickups se etiquetan como `truck`, una clase que aquí se ignora; en MIO-TCD las pickups son `car`.
- Los pesos base de los modelos se preentrenaron en COCO, en otra partición. El dominio de COCO no es nuevo para ellos, así que esta prueba puede ser optimista, y tampoco valida el desempeño en la ZMG.

**Licencias.** Cada imagen conserva la licencia de Flickr de su autor, registrada en `ood_sources.csv`: 23 «Attribution», 9 «Attribution-ShareAlike», 7 «Attribution-NoDerivs», 10 «Attribution-NonCommercial», 21 «Attribution-NonCommercial-ShareAlike» y 30 «Attribution-NonCommercial-NoDerivs». Todas exigen citar al autor, cuyo nombre no está en COCO, y 37 prohíben versiones modificadas. Por eso no se redistribuyen: `prepare_dataset.py --download` las vuelve a bajar desde COCO.

**Limitación de día/noche.** El umbral de brillo se calibró con cámaras de MIO-TCD y no se traslada a las fotos de COCO. En una revisión manual de 15 imágenes `day` y 15 `night` del OOD, las 15 `day` eran correctas, pero de las 15 `night` solo 4 eran claramente nocturnas: 9 eran fotos de día algo oscuras y 2 quedaron en duda (atardecer o amanecer). Por eso **la etiqueta `night` del OOD (31 de 100 imágenes) no es confiable**, y el análisis por iluminación en OOD no se interpretará como día contra noche. El umbral no se recalibró con el OOD. El mosaico de esa revisión no se publica, por las licencias de las fotos.
