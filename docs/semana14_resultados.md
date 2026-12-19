# Semana 14. Repetición de la acción, matriz de políticas y currículo

Proyecto de Investigación II, semana 14. Rama `sprint5-busquedaHiperparametros`. Resultados obtenidos entre el 14 y el 18 de diciembre de 2026.

La semana parte de la versión base del sprint anterior, que en R1 aprendía de forma irregular entre semillas. Se probaron por separado los mecanismos que Medany et al. (2025) usan en su entrenamiento y se adoptó el único que mejoró R1 sin cambiar la tarea. Con esa versión se entrenaron políticas en cada nivel de fidelidad, se construyó la matriz de generalización y se evaluó el currículo R1 → R4 con dos variantes.

La métrica es η, la fracción del enjambre que llega a la rama objetivo, medida sin ruido. Durante el entrenamiento se evalúa con 8 episodios fijos y la matriz final con 30 episodios que no se usaron en el entrenamiento. Todas las corridas usan PPO con la misma configuración y 300 000 pasos de PPO por política.

---

## 1. Versión base en R1

La versión base usa la recompensa lineal en la distancia, el castigo de pared μ = 0.5, β = 12 y el inicio del enjambre en la entrada del vaso madre. La política decide la fuerza en cada paso del entorno, 1519 decisiones por episodio.

Con 3 semillas la base aprendió en las tres, pero la semilla 1002 recién superó η = 0.9 a los 220 000 pasos. Con 5 semillas aprendieron 3 de 5. Las semillas 1003 y 1004 superaron η = 0.9 y luego cayeron a 0 varias veces, y terminaron con η de 0.20 y 0.80. El η final medio fue 0.78 con desviación de 0.33 entre semillas.

![Base y MCc con 5 semillas](../results/figures/sem14_semillas_R1/fig79_R1_5_semillas_eta.png)

Figura 1. η durante el entrenamiento en R1 con 5 semillas, base a la izquierda y MCc a la derecha. Notebook `sem14_semillas_R1.ipynb`, sección 7.

---

## 2. Mecanismos de Medany probados en R1

El código de Medany et al. (2025) agrega tres mecanismos al entrenamiento. El primero castiga los choques contra la pared (`game_env_by_the_wall.py`), el segundo reinicia el episodio en un punto al azar en el 70 % de los casos y donde quedó en el 30 % (`game_env_dreamer_cont.py`), y el tercero repite cada acción 4 pasos y suma sus recompensas (`MaxAndSkipEnv(4)`). El paper justifica el tercero en la página 1081, donde reporta que lo eligió tras comparar repeticiones de 1, 2 y 4 por su convergencia más rápida (Fig. 3f), con referencia a Mnih et al. (2015) y Kalyanakrishnan et al. (2021).

Primero se entrenó la versión con los tres mecanismos juntos (MC). Luego se entrenó la base con un solo mecanismo cada vez, MCa con el castigo por choque, MCb con el inicio al azar y MCc con la repetición de la acción, además de la combinación de castigo e inicio (A).

![Base más una sola mejora](../results/figures/sem14_pared_R1/fig76_R1_una_mejora_eta.png)

Figura 2. η durante el entrenamiento en R1 de la base, de cada mecanismo por separado, de castigo más inicio y de los tres juntos, 3 semillas. Notebook `sem14_pared_R1.ipynb`, sección 8.6.

![Media de las seis versiones](../results/figures/sem14_pared_R1/fig77_R1_una_mejora_eta_medio.png)

Figura 3. η medio de las 3 semillas para las seis versiones. Notebook `sem14_pared_R1.ipynb`, sección 8.6.

MCa no aprendió en ninguna semilla, el enjambre se detiene en la bifurcación. MCb aprendió en las 3 semillas en 80 000 a 120 000 pasos. MCc aprendió en las 3 en 30 000 a 50 000 pasos de PPO y fue la versión con mayor porcentaje de evaluaciones que llegan, 87 %. El castigo por choque no mejoró ninguna combinación. Al no aprenderse con él, el radio de Medany nunca terminó un episodio, se perdieron 0 partículas en todas las corridas.

Se adoptó MCc porque mantiene la recompensa y el inicio en la entrada de la base. MCb también mejora R1, pero cambia la distribución de inicio del entrenamiento y se descartó por esa razón.

Con 5 semillas (Figura 1) MCc aprendió en las 5, con η final medio de 0.97 y desviación de 0.02. El primer η ≥ 0.9 llegó en promedio a los 44 000 pasos de PPO frente a 142 000 de la base. Medido en pasos del entorno, MCc necesitó 176 000 frente a 142 000, porque cada decisión simula 4 pasos.

![Media y rango de 5 semillas](../results/figures/sem14_semillas_R1/fig80_R1_5_semillas_eta_media.png)

Figura 4. η medio y rango entre el mínimo y el máximo de las 5 semillas, base y MCc. Notebook `sem14_semillas_R1.ipynb`, sección 7.

---

## 3. Entrenamiento en cada nivel con MCc

Con MCc se entrenaron πR1, πR2, πR3 y πR4, cada una en un solo nivel, con 10 semillas (1000 a 1009). Las semillas 1000 a 1004 de πR1 son las de la sección 2.

![Curvas de aprendizaje](../results/figures/sem14_MCc_niveles/fig83_curvas_aprendizaje.png)

Figura 5. A la izquierda, η en el nivel de entrenamiento con media e intervalo de confianza del 95 % de 10 semillas. A la derecha, el currículo de la sección 5. Notebook `sem14_MCc_niveles.ipynb`, sección 8.3.

πR2 y πR3 superaron η = 0.9 a los 20 000 pasos en todas las semillas. πR1 lo hizo en promedio a los 50 000 pasos, con mayor dispersión entre semillas. πR4 alcanzó 0.8 a los 20 000 pasos y se estabilizó en 0.82, valor que ninguna política supera en R4. Con la política inicial, sin entrenar, η ya es cercano a 0.5 en R2, R3 y R4 y es 0 en R1.

---

## 4. Matriz de generalización

Cada política se evaluó en los cuatro niveles con 30 episodios nuevos (semillas 9000 a 9029). La unidad de análisis es la semilla y cada celda reporta la media de 10 semillas con su intervalo de confianza del 95 % por bootstrap.

![Matriz y brecha](../results/figures/sem14_MCc_niveles/fig81_matriz_eta_y_brecha.png)

Figura 6. A la izquierda η por nivel de entrenamiento (fila) y de evaluación (columna). A la derecha la brecha de fidelidad, η en el nivel propio menos η en el nivel evaluado. Notebook `sem14_MCc_niveles.ipynb`, sección 8.1. Valores en `experiments/sem14_MCc_niveles/matriz_eta.csv` y `matriz_brecha.csv`.

πR1 pierde 0.17, 0.27 y 0.30 al evaluarse en R2, R3 y R4. πR3 funciona en R2 y R4 pero cae a 0.15 en R1, donde el 78 % de los episodios termina a medio camino. πR4 obtiene 0.96, 0.95, 0.96 y 0.82 en R1 a R4, con desviación entre semillas menor que 0.004 en cada nivel, y es la política con mayor η medio en los cuatro niveles, 0.92. Su brecha es negativa porque su nivel propio tiene el techo más bajo.

Las métricas secundarias por política (fracción en la otra rama, tiempo de tránsito, esfuerzo, eficiencia muestral y estabilidad entre semillas) están en el notebook `sem14_MCc_niveles.ipynb`, sección 8.4, y en `experiments/sem14_MCc_niveles/metricas_secundarias.csv`.

---

## 5. Currículo R1 → R4

El currículo entrena en bloques de 10 240 pasos de PPO y, tras cada bloque, evalúa en los cuatro niveles. Pasa al siguiente nivel cuando η ≥ 0.9 en tres evaluaciones seguidas del nivel actual o al llegar a 75 000 pasos en el nivel. El presupuesto total es el mismo de las políticas fijas. Son las reglas definidas en la semana 13.

![Currículo frente a políticas fijas](../results/figures/sem14_MCc_niveles/fig82_curriculo_vs_fijas.png)

Figura 7. η medio en R1 a R4 de cada política, un punto por semilla, con media e intervalo de confianza del 95 %. Notebook `sem14_MCc_niveles.ipynb`, sección 8.2.

El currículo igualó a πR4 en R2, R3 y R4 y obtuvo 0.64 en R1. Su η medio fue 0.84 frente a 0.92 de πR4, una diferencia de −0.08 con intervalo de [−0.15, −0.02]. En 6 de 10 semillas el currículo mantuvo R1 en 0.95 o más. En las semillas 1001, 1004 y 1009 alcanzó R1 al final de su etapa y lo perdió durante la etapa R2. En la semilla 1005 salió de R1 por el tope sin haberlo aprendido. Las semillas 1004, 1005 y 1009 salieron de R1 por el tope.

### 5.1 Eficiencia del currículo en R4

Se compararon el currículo y πR4 con las métricas de transferencia de Narvekar et al. (2020), sobre η en R4 y contando todos los pasos de entrenamiento.

![η en R4 durante el entrenamiento](../results/figures/sem14_curriculo_repaso/fig87_D_eta_R4_tres.png)

Figura 8. η en R4 a lo largo del entrenamiento, media e intervalo de confianza de 10 semillas. Notebook `sem14_curriculo_repaso.ipynb`, sección 8.3.

El currículo llegó a R4 con η de 0.76 en R4, frente a 0.50 de una política sin entrenar. πR4 alcanzó η = 0.8 a los 20 000 pasos en las 10 semillas y el currículo entre 31 000 y 266 000. El área bajo la curva fue 0.82 para πR4 y 0.73 para el currículo. Valores por semilla en `experiments/sem14_curriculo_repaso/D_metricas_por_semilla_3.csv`.

Los checkpoints de πR4 evaluados en los cuatro niveles muestran que su η en R1 fue 0.00 a los 50 000 pasos, 0.67 a los 100 000 y 0.96 a los 200 000, sin haber entrenado en R1.

![η medio en los cuatro niveles durante el entrenamiento](../results/figures/sem14_curriculo_repaso/fig88_D_media4_tres.png)

Figura 9. η medio en R1 a R4 a lo largo del entrenamiento. Para πR4 son sus checkpoints cada 50 000 pasos. Notebook `sem14_curriculo_repaso.ipynb`, sección 8.3.

### 5.2 Currículo con repaso

Se repitió el currículo con un solo cambio. En cada etapa, 2 de los 4 entornos paralelos entrenan en el nivel actual y los otros 2 en un nivel anterior elegido al azar en cada episodio, siguiendo la idea de ampliar la distribución de entrenamiento en lugar de reemplazarla (Matiisen et al., 2020; Akkaya et al., 2019). Las reglas de cambio, PPO y las semillas son las mismas.

![Currículo con repaso](../results/figures/sem14_curriculo_repaso/fig86_A_repaso_vs_curriculo_vs_R4.png)

Figura 10. η medio en R1 a R4 de πR4, del currículo y del currículo con repaso, un punto por semilla. Notebook `sem14_curriculo_repaso.ipynb`, sección 8.2. Diferencias en `experiments/sem14_curriculo_repaso/comparacion_3_politicas.csv`.

Con repaso, 9 de 10 semillas mantuvieron R1 en 0.95 o más y el η en R1 subió de 0.64 a 0.87. La semilla 1009 volvió a perder R1 al entrar en R2. En R4 el η bajó de 0.81 a 0.78, con diferencia de −0.03 e intervalo de [−0.05, −0.02]. El η medio en los cuatro niveles fue 0.89. Frente al currículo simple la diferencia fue +0.05 con intervalo de [−0.03, +0.13]. Frente a πR4 fue −0.03 con intervalo de [−0.08, −0.01], y la probabilidad de que una semilla del currículo con repaso supere a una de πR4 fue 0.12.

### 5.3 Resumen de las políticas con 300 000 pasos

Tabla 1. η medio de 10 semillas por nivel de evaluación, con 30 episodios nuevos por nivel. Calculada de `experiments/sem14_MCc_niveles/episodios_matriz.csv` y `experiments/sem14_curriculo_repaso/episodios_matriz_3_politicas.csv`.

| Política | η en R1 | η en R2 | η en R3 | η en R4 | η medio R1 a R4 | Semillas con η ≥ 0.9 en R1 |
|---|---|---|---|---|---|---|
| πR1 | 0.97 | 0.80 | 0.71 | 0.67 | 0.79 | 10 de 10 |
| πR2 | 0.96 | 0.96 | 0.93 | 0.73 | 0.89 | 10 de 10 |
| πR3 | 0.15 | 0.95 | 0.95 | 0.76 | 0.70 | 0 de 10 |
| πR4 | 0.96 | 0.95 | 0.95 | 0.82 | 0.92 | 10 de 10 |
| π currículo | 0.64 | 0.95 | 0.95 | 0.81 | 0.84 | 6 de 10 |
| π currículo con repaso | 0.87 | 0.95 | 0.95 | 0.78 | 0.89 | 9 de 10 |

---

## 6. Piloto del entrenamiento intercalado

Por sugerencia del asesor se probó un entrenamiento intercalado, que entrena un bloque de 10 240 pasos en R1, luego en R2, R3 y R4 y repite el ciclo. El piloto usa 3 semillas y 102 400 pasos de PPO, un tercio del presupuesto, y se compara con πR4, el currículo y el currículo con repaso en el mismo número de pasos.

![Piloto intercalado](../results/figures/sem14_intercalado_piloto/fig89_intercalado_piloto_100k.png)

Figura 11. η en R1 y η medio en R1 a R4 durante los primeros 100 000 pasos. Notebook `sem14_intercalado_piloto.ipynb`, sección 8.1. Valores en `experiments/sem14_intercalado_piloto/comparacion_100k.csv`.

A los 102 400 pasos el η medio en R1 a R4 de las semillas 1000, 1001 y 1002 fue 0.91, 0.67 y 0.86 para el intercalado, con media de 0.82. Con las mismas semillas y el mismo número de pasos, πR4 obtuvo 0.84, el currículo 0.91 y el currículo con repaso 0.83. En R2, R3 y R4 las cuatro versiones quedaron entre 0.95 y 0.96 en R2 y R3 y entre 0.76 y 0.83 en R4. Las diferencias en la media se deben a R1, donde cada valor bajo corresponde a una semilla con η de 0 en ese nivel.

En el intercalado, R1 recibe un cuarto del entrenamiento, unos 30 000 pasos en el piloto. Al final del primer ciclo ninguna semilla había aprendido R1. La semilla 1000 alcanzó 0.97 al final del segundo ciclo y lo mantuvo en 0.96 después de entrenar en R2, la semilla 1002 llegó a 0.76 al final y la semilla 1001 se mantuvo en 0. Con 3 semillas y un tercio del presupuesto, el piloto no distingue al intercalado de las otras versiones.

Tabla 2. η medio de las semillas 1000 a 1002 a unos 100 000 pasos de PPO, con 8 episodios por nivel. Calculada de `experiments/sem14_intercalado_piloto/comparacion_100k.csv`.

| Política | η en R1 | η en R2 | η en R3 | η en R4 | η medio R1 a R4 |
|---|---|---|---|---|---|
| πR4 | 0.64 | 0.95 | 0.95 | 0.82 | 0.84 |
| π currículo | 0.97 | 0.95 | 0.95 | 0.77 | 0.91 |
| π currículo con repaso | 0.64 | 0.95 | 0.95 | 0.77 | 0.83 |
| π intercalado (piloto) | 0.58 | 0.96 | 0.95 | 0.78 | 0.82 |

---

## Referencias

Akkaya, I. et al. (2019). Solving Rubik's Cube with a robot hand. arXiv 1910.07113.

Kalyanakrishnan, S. et al. (2021). An analysis of frame-skipping in reinforcement learning. arXiv 2102.03718.

Matiisen, T., Oliver, A., Cohen, T. y Schulman, J. (2020). Teacher-student curriculum learning. IEEE Transactions on Neural Networks and Learning Systems, 31(9).

Medany, M. et al. (2025). Model-based reinforcement learning for ultrasound-driven autonomous microrobots. Nature Machine Intelligence, 7, 1076-1090.

Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. Nature, 518, 529-533.

Narvekar, S. et al. (2020). Curriculum learning for reinforcement learning domains, a framework and survey. Journal of Machine Learning Research, 21.
