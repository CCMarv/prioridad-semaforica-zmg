# Costos

Lo que costó entrenar, evaluar y correr el proyecto, solo con cifras medidas. Lo que aún no se mide se marca como **PENDIENTE**.

## Hardware

| Uso | Equipo |
|---|---|
| Datos, evaluación, demo y documentación | Computadora local, CPU Intel Core i3-10105F, 16 GB de RAM, sin GPU con CUDA (detalle medido en `eval/results/hardware.json`) |
| Entrenamiento de los dos candidatos | GPU NVIDIA T4 de Google Colab, cuenta gratuita |

## Tiempo de GPU

| Candidato | Épocas | Minutos en la T4 | Reanudaciones |
|---|---:|---:|---:|
| `yolov8n` | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** |
| `yolov8s` | **PENDIENTE** | **PENDIENTE** | **PENDIENTE** |

Fuente: `eval/results/<candidato>_training.json`. Antes de entrenar se midió una época de `yolov8s` en 2.21 minutos, validación incluida.

## Almacenamiento

| Elemento | Tamaño |
|---|---:|
| Subconjunto publicado (`miotcd_subset.zip`) | 282 314 976 bytes |
| Pesos versionados en `models/` | **PENDIENTE** |

## Costo monetario

Cómputo pagado: **PENDIENTE** (confirmación del autor). Consumo eléctrico del equipo local: no se midió.
