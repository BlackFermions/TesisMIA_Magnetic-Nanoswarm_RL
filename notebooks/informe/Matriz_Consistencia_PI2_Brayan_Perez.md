# Matriz de consistencia y operacionalización de variables (versión preliminar)

**Tesis:** Generalización de políticas de aprendizaje por refuerzo ante diferentes niveles de fidelidad de simulación · **Estudiante:** Brayan Bruce Pérez Escobar · **Asesora:** Mtr. Ing. María Fernanda Tejada Begazo · **Curso:** Proyecto de Investigación 2 (Glen Rodríguez) · Lima, diciembre de 2026

## 1. Problema y pregunta de investigación

**Situación problemática.** Las políticas de aprendizaje por refuerzo (RL) para micro y nanorrobots se entrenan en simulación, y la alta fidelidad física es costosa. Una política entrenada con física simplificada puede fallar cuando la física cambia; Medany et al. (2025) lo observaron al agregar flujo, sin estudiarlo de forma sistemática. Caso de estudio: un enjambre de 200 partículas que una fuerza de control idealizada y común dirige a la rama objetivo de una bifurcación en Y simulada, en cuatro niveles: **R1** sin flujo, **R2** flujo estacionario, **R3** flujo pulsátil y **R4** pulsátil con movimiento browniano.

**Pregunta general.** ¿En qué medida el entrenamiento con un currículo progresivo de fidelidad (R1 → R2 → R3 → R4) aumenta el desempeño medio de una política PPO en los cuatro niveles de fidelidad, frente a la mejor política entrenada en un único nivel, con el mismo presupuesto de interacciones con el entorno?

## 2. Matriz de consistencia

| Nivel | Pregunta | Objetivo | Hipótesis de investigación | Variables | Indicador |
|---|---|---|---|---|---|
| **General** | ¿Aumenta el currículo R1→R4 el η medio de la política en los cuatro niveles, frente a la mejor política de un solo nivel? | **OG.** Incrementar en al menos 0.03 el η medio en los cuatro niveles de fidelidad de una política PPO que dirige el enjambre, mediante un currículo R1→R2→R3→R4, respecto de la mejor política entrenada en un único nivel, con el mismo presupuesto de interacciones. | **HG.** La política PPO entrenada con currículo R1→R4 obtiene un η medio en los cuatro niveles al menos 0.03 mayor que la mejor política entrenada en un único nivel. | VI: régimen de entrenamiento (X).<br>VD: η medio en R1–R4 según el régimen, Y(X).<br>Control: sección 3. | Y(X) = ¼ Σⱼ η(π<sub>X</sub>, Rⱼ)<br>π<sub>X</sub>: política entrenada con el régimen X |
| **Específico 1** | ¿Aumenta el currículo el η en los niveles de mayor fidelidad? | **OE1.** Incrementar en al menos 0.05 el η medio en los niveles de mayor fidelidad (R3 y R4) mediante el currículo, respecto de la mejor política de un solo nivel. | **HE1.** La política con currículo obtiene en R3 y R4 un η medio al menos 0.05 mayor que la mejor política de un solo nivel. | VI: régimen de entrenamiento (X).<br>VD: η medio en R3–R4 según el régimen, Y₁(X). | Y₁(X) = ½ [η(π<sub>X</sub>, R3) + η(π<sub>X</sub>, R4)] |
| **Específico 2** | ¿Mantiene el currículo el η en los niveles de menor fidelidad? | **OE2.** Mantener el η medio en los niveles de menor fidelidad (R1 y R2) a no más de 0.05 por debajo del de la mejor política de un solo nivel, mediante el currículo. | **HE2.** La política con currículo no pierde más de 0.05 de η medio en R1 y R2 frente a la mejor política de un solo nivel. | VI: régimen de entrenamiento (X).<br>VD: η medio en R1–R2 según el régimen, Y₂(X). | Y₂(X) = ½ [η(π<sub>X</sub>, R1) + η(π<sub>X</sub>, R2)] |

## 3. Operacionalización de las variables

| Variable (tipo) | Definición conceptual | Definición operacional | Indicador | Escala |
|---|---|---|---|---|
| **Régimen de entrenamiento (VI)** | Forma en que se presentan los niveles de fidelidad a la política durante el entrenamiento. | Un solo nivel (la mejor: mayor Y en las semillas de ajuste) o currículo R1→R2→R3→R4 con regla de avance fijada antes; mismo presupuesto de interacciones. | 0 = un solo nivel; 1 = currículo | Nominal dicotómica |
| **η medio en R1–R4 (VD general)** | Capacidad de la política para llevar el enjambre a la rama objetivo cuando cambia la física. | Media de η en los cuatro niveles de la política π<sub>X</sub> entrenada con el régimen X; η = partículas que llegan a la rama objetivo / 200. | Y(X) = ¼ Σⱼ η(π<sub>X</sub>, Rⱼ); mayor es mejor | Razón (0–1) |
| **η medio en R3–R4 (VD de HE1)** | Desempeño en los niveles de mayor fidelidad. | Media de η en R3 y R4. | Y₁(X); mayor es mejor | Razón (0–1) |
| **η medio en R1–R2 (VD de HE2)** | Desempeño en los niveles de menor fidelidad. | Media de η en R1 y R2. | Y₂(X); mayor es mejor | Razón (0–1) |
| **Simulador (control)** | Física y geometría del entorno. | Entorno v0.2 con R1–R4 congelados, igual para todas las políticas. | Versión del entorno | Nominal |
| **Agente y presupuesto (control)** | Algoritmo, configuración y cantidad de experiencia. | PPO con la misma configuración, observación de 9 variables y el mismo número de interacciones. | Configuración; n.º de interacciones | Nominal; razón |
| **Episodios de evaluación (control)** | Condiciones con que se mide cada política. | Mismas semillas de episodio y mismas 8 fases iniciales del pulso en todas las políticas y niveles. | Semillas y fases | Nominal |

## 4. Plan de generalización fuera de la muestra (Plan B)

Sin datos de un sistema físico, se usan divisiones robustas y un cambio sintético; el alcance es la generalización entre simuladores.

- **Hold-out:** un bloque nuevo de semillas de reporte, nunca usado en decisiones, para contrastar las hipótesis.
- **Cambio sintético:** con las políticas congeladas, barrer fuera del rango de entrenamiento la difusión browniana y la amplitud del pulso (incluido el rango calibrado para una arteriola, 0.22–0.69), y reportar η según la intensidad.
- **Reporte:** η interno (media ± desviación entre semillas) frente a externo (IC por bootstrap), con su diferencia.
