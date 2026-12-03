# Caso del sector: movilidad urbana en la ZMG

Una página cualitativa sobre dónde encaja el proyecto: el sector, el problema, el usuario y los límites. Lo que aún no está verificado se marca como **PENDIENTE**.

## Sector

Gestión del tránsito y de la movilidad urbana en la Zona Metropolitana de Guadalajara (ZMG): cruceros semaforizados donde coinciden peatones, ciclistas, transporte público y autos particulares.

## Problema

En un crucero, el tiempo de verde se reparte entre actores con necesidades distintas. La jerarquía de la movilidad pone primero a quien camina, luego a quien va en bicicleta, después al transporte público y al final al auto particular. Cita verificada de esa jerarquía, con su fecha de consulta: **PENDIENTE** (verificación del autor).

Para aplicar esa jerarquía, alguien tiene que saber, en cada momento, qué actores hay en el crucero. Hoy eso depende de que una persona mire las cámaras. El proyecto explora si un detector en tiempo real puede hacer ese conteo y sugerir a quién convendría dar prioridad.

## Usuario

Un operador o analista de movilidad que observa un crucero, en vivo o en video grabado. Usa la herramienta para ver de un vistazo cuántos peatones, ciclistas, autobuses y autos hay, y qué prioridad sugiere la jerarquía. La decisión sigue siendo suya.

## Qué aporta

- Detecta las cuatro clases en cada cuadro de una cámara fija y las cuenta.
- Sugiere una prioridad simple y explicable: el actor más vulnerable presente.
- Dice cuándo no sabe: sin detecciones confiables, la prioridad es `INDETERMINADA`.
- Corre en una computadora común, en CPU y sin internet.

## Límites

- No controla semáforos ni se conecta a ningún controlador.
- Se entrenó con cámaras de Canadá y Estados Unidos; su desempeño en la ZMG no está medido.
- No reconoce camiones, motocicletas, vehículos de emergencia ni personas con discapacidad como categoría propia.
- Analiza cada cuadro por separado: no estima tiempos de espera ni flujos.

Los usos no previstos y los riesgos están en [`MODEL_CARD.md`](../MODEL_CARD.md) e [`informe_etico.md`](informe_etico.md).
