# Costos

Lo que costó entrenar, evaluar y correr el proyecto, solo con cifras medidas.

## Hardware

| Uso | Equipo |
|---|---|
| Datos, evaluación, demo y documentación | Computadora local, CPU Intel Core i3-10105F, 16 GB de RAM, sin GPU con CUDA (detalle medido en `eval/results/hardware.json`) |
| Entrenamiento de los dos candidatos | GPU NVIDIA T4 de Google Colab, cuenta gratuita |

## Tiempo de GPU

| Candidato | Épocas | Minutos en la T4 | Reanudaciones |
|---|---:|---:|---:|
| `yolov8n` | 47 | 97.69 | 0 |
| `yolov8s` | 45 (cortado) | 103.49 | 0 |
| **Total** | | **201.18** | |

Fuente: `eval/results/<candidato>_training.json`. Antes de entrenar se midió una época de `yolov8s` en 2.21 minutos, validación incluida; la cota prevista para ambos candidatos era de 221 minutos.

**Corte de `yolov8s`.** `yolov8n` terminó por parada temprana en la época 47. `yolov8s` no terminó solo: la cuenta gratuita llegó al tope de unidades de cómputo de Colab y la sesión se cerró a mitad de su época 46, así que se cerró en la época 45, sin reanudar ni usar otra cuenta. Su mejor época fue la 37, igual que la de `yolov8n`. Con `patience` 10, la parada temprana habría llegado en la época 47, salvo que la 46 o la 47 superaran a la 37; por tanto, el corte dejó sin correr como mucho 2 épocas, unos 4.6 minutos de GPU (estimación: 2 épocas × 2.30 minutos por época, el promedio de `yolov8s`, 103.49 / 45). El cálculo está en `notebooks/02_curvas_y_comparacion.ipynb`.

## Almacenamiento

| Elemento | Tamaño |
|---|---:|
| Subconjunto publicado (`miotcd_subset.zip`) | 282 314 976 bytes |
| `models/yolov8n.pt` | 6 489 002 bytes |
| `models/yolov8s.pt` | 22 521 201 bytes |
| `models/best.onnx` (`yolov8n` exportado a ONNX por `src/evaluate.py`) | 12 776 113 bytes |

## Costo monetario

Cómputo pagado: **0 MXN**. El entrenamiento usó la cuenta gratuita de Colab, sin comprar unidades de cómputo (confirmado por el autor), y todo lo demás corrió en el equipo propio. Consumo eléctrico del equipo local: no se midió.
