# Último sprint. Consolidación experimental de la solución

Proyecto de Investigación II, semanas 13 y 14. Rama `sprint5-busquedaHiperparametros`. Los resultados se obtuvieron el 11 de diciembre de 2026.

La tesis estudia la generalización de políticas de aprendizaje por refuerzo ante distintos niveles de fidelidad de simulación (R1 a R4). Un agente PPO controla un enjambre de 200 micropartículas magnéticas en una bifurcación en Y, en el entorno v0.3, escenario A. R1 no tiene flujo, R2 tiene flujo estacionario, R3 flujo pulsátil y R4 flujo pulsátil con dispersión por glóbulos rojos.

El sprint parte del modelo base de la semana 12 y lo mejora en tres cambios sucesivos de la función de recompensa. Luego compara la matriz de políticas antes y después de los cambios y, al final, prueba el entrenamiento por currículo.

| Paso | Qué se hizo | Familia del catálogo | Sección |
|---|---|---|---|
| 0 | Modelo base (sem12) | Referencia | 1 |
| 1 | Recompensa de Medany con castigo a las partículas atoradas (μ) | Comparación con la referencia | 2 |
| 2 | Subir el castigo por desvío a la otra rama (β = 12) | Sensibilidad de pesos de la recompensa | 3 |
| 3 | Quitar el costo de fuerza ($w_u$ = 0) | Ablación de un término de la recompensa | 4 |
| 4 | Matriz de políticas antes y después | Generalización | 5 |
| 5 | Currículo R1 → R4 frente a entrenar solo en R4 | Hipótesis principal de la tesis | 6 |

En todos los casos la métrica es η, la fracción de partículas que llega a la rama objetivo, medida en 20 episodios fijos por nivel. Las variantes no se comparan por su retorno, porque la recompensa cambia entre ellas. Todas usan PPO con la misma configuración, la semilla 1000 y 300 000 pasos por política.

---

## 1. Modelo base (sem12)

PPO con lr 3·10⁻⁴, γ 0.995, 4 entornos, `n_steps` 512, batch 256 y 10 épocas. La recompensa es

$$
r = 0.1\,\Delta d + 1\,\Delta\eta_{obj} - 0.5\,\Delta\eta_{otra} - (0.08/1519)\lVert F\rVert^2
$$

![Matriz del modelo base](../results/figures/fig31_ppo_v03_matriz_A.png)

Figura 1. Matriz del modelo base. A la izquierda η (fila = nivel de entrenamiento, columna = nivel de evaluación) y a la derecha la pérdida al cambiar de nivel (FidelityGap).

El problema principal está en R1. La política entrenada en R1 llega en solo 8 de 20 episodios y no funciona en R2 ni en R3. En los episodios que fallan, el enjambre se queda atorado en la entrada porque la política empuja hacia atrás (61 % de los pasos).

![Diagnóstico de R1 en el modelo base](../results/figures/fig32_diagnostico_R1_A.png)

Figura 2. Modelo base en R1. A la izquierda el avance de cada episodio (verde llega, rojo no llega). A la derecha la dirección de la fuerza aplicada. Los episodios rojos se quedan en 0 empujando hacia atrás y hacia abajo.

---

## 2. Cambio 1. Recompensa de Medany con castigo a las partículas atoradas

Se reemplazó la recompensa por una basada en Medany et al. (2025), adaptada al enjambre. El término μ castiga a cada partícula pegada a la pared cuando la fuerza la empuja contra ella, que es lo que ocurría con las partículas atoradas. También se agregaron un castigo por tiempo (λ) y un término κ para la posición respecto del centro cuando hay flujo.

$$
r_t = \frac{c}{N}\sum_{i\,\in\,\text{activas}}\Big[\Big(\frac{1}{d_i+\varepsilon} - \lambda\Big) - \mu\,\mathbb{1}[\text{pared}_i]\max\!\Big(0,\tfrac{F\cdot n_i}{\lVert F\rVert}\Big) - \kappa\,\mathbb{1}[\text{castigada}_i]\Big]
+ \alpha\,\Delta\eta_{obj} - \beta\,\Delta\eta_{otra} - w_u\lVert F\rVert^2
$$

| Término | Valor | Qué incentiva |
|---|---|---|
| Distancia $1/(d+\varepsilon)$, con ε = 0.1 | c = 2/1519 | Acercarse a la meta |
| λ (tiempo) | 10 | Llegar pronto, cada partícula activa cuesta en cada paso |
| μ (pared) | 0.5 | No empujar contra la pared, en proporción a la inclinación de la fuerza hacia ella |
| κ (centro) | 0.5 | Alejarse del centro al ir contra el flujo e ir por el centro al ir a favor |
| α (llegada) | 10 | Cada partícula que entra en la rama objetivo |
| β (otra rama) | 2 | Castigo por cada partícula que entra en la otra rama |
| $w_u$ (esfuerzo) | 0.08/1519 | Costo por usar el imán |

### 2.1 Resultado en R1

| Recompensa | η medio | Llegaron | Pasos empujando hacia atrás | \|F\| medio |
|---|---|---|---|---|
| Modelo base | 0.400 | 8/20 | 61 % | 0.95 |
| Medany, primer intento (c = 1/1519) | 0.000 | 0/20 | 7 % | 0.24 |
| Medany (c = 2/1519) | 0.960 | 20/20 | 0 % | 0.98 |

![Diagnóstico de R1 con la nueva recompensa](../results/figures/sem13_v2/fig35_diagnostico_R1_v2.png)

Figura 3. R1 con el modelo base (arriba), el primer intento (al medio) y la recompensa final de este cambio (abajo). Con la nueva recompensa todos los episodios llegan y la fuerza apunta siempre hacia la meta.

En el primer intento la política empujaba con poca fuerza y se quedaba a medio camino, porque el término de distancia pesaba poco frente al costo de fuerza. Al subir c, la política deja de atorarse y llega en todos los episodios. Como en este cambio se modificaron varios términos a la vez, la mejora no se atribuye solo a μ.

### 2.2 Efecto en los demás niveles. Cae el aprendizaje en R4

![Convergencia por nivel con el cambio 1](../results/figures/sem13_v2/fig36_convergencia_v2_niveles.png)

Figura 4. η de evaluación durante el entrenamiento en cada nivel, con el modelo base (gris) y con el cambio 1 (azul). En R4 la curva azul baja de 0.80 a 0.69.

![Matriz con el cambio 1](../results/figures/sem13_v2/fig37_matriz_v2.png)

Figura 5. Matriz con el cambio 1. La política entrenada en R4 ya no funciona en R1 (η = 0) y baja a 0.59 en R2 y R3.

| πR4 | η en R1 | η en R2 | η en R3 | η en R4 | Partículas a la otra rama en R4 |
|---|---|---|---|---|---|
| Modelo base | 0.966 | 0.952 | 0.944 | 0.754 | 19.7 % |
| Cambio 1 | 0.000 | 0.591 | 0.596 | 0.656 | 29.5 % |

El cambio 1 resolvió los atorados en R1, pero la política entrenada en R4 empezó a mandar más partículas a la otra rama y perdió su capacidad de generalizar.

---

## 3. Cambio 2. Castigo suficiente al desvío (β = 12)

Con β = 2 el desvío a la otra rama no se castigaba lo suficiente. Una partícula que se va a la otra rama deja de estar activa y ya no paga el castigo por tiempo λ. Si β es menor que lo que esa partícula pagaría por seguir activa, mandarla a la otra rama le conviene al agente. Por eso se subió β a 12, más que el premio por llegar (α = 10), sin cambiar nada más.

Antes de entrenar se verificó que la nueva recompensa ordena mejor a 6 heurísticas según su η (correlación de Spearman entre retorno y η).

| Nivel | β = 2 | β = 12 |
|---|---|---|
| R1 | 0.770 | 0.770 |
| R2 | 0.939 | 0.940 |
| R3 | 0.919 | 0.960 |
| R4 | 0.936 | 0.975 |

![Convergencia con β = 12](../results/figures/sem13_v2/fig42_convergencia_v3_beta12.png)

Figura 6. Arriba, η de evaluación con el modelo base (gris), β = 2 (azul) y β = 12 (rojo). Abajo, retorno y η de los episodios de entrenamiento con β = 12. En R4 la curva roja ya no cae y en R1 es idéntica a la de β = 2.

| πR4 | η en R1 | η en R2 | η en R3 | η en R4 | Partículas a la otra rama en R4 |
|---|---|---|---|---|---|
| Modelo base | 0.966 | 0.952 | 0.944 | 0.754 | 19.7 % |
| β = 2 | 0.000 | 0.591 | 0.596 | 0.656 | 29.5 % |
| β = 12 | 0.960 | 0.953 | 0.955 | 0.771 | 18.0 % |

Con β = 12 la política de R4 vuelve a funcionar en los cuatro niveles, ya no cae durante el entrenamiento y supera al modelo base en R4. En R1 el cambio no tiene efecto, porque sin flujo ninguna partícula llega a la otra rama. Se adoptó β = 12.

---

## 4. Cambio 3. Ablación del costo de fuerza ($w_u$ = 0)

En R1 la evaluación de la política oscilaba durante el entrenamiento y caía a η = 0 varias veces. En esas caídas la política empujaba con poca fuerza, lo que el costo $w_u$ hace rentable. Como la tesis no optimiza energía, se probó quitar ese término. La versión A mantiene $w_u$ = 0.08/1519 y la versión B usa $w_u$ = 0, con todo lo demás igual (β = 12).

![Ablación de w_u, convergencia](../results/figures/sem13_ablacion_curriculo/fig45_ablacion_wu_convergencia.png)

Figura 7. η de evaluación (arriba) y de entrenamiento (abajo) en R1 y R4, con el modelo base (gris), la versión A (rojo) y la versión B (azul).

![Modelos intermedios en R1](../results/figures/sem13_v2/fig44_fotos_v2_vs_v2b.png)

Figura 8. Modelos guardados cada 20 000 pasos en R1, con $w_u$ (azul) y sin $w_u$ (rojo). De arriba abajo, η, fuerza media y paso en que el enjambre empieza a avanzar. Con $w_u$ las caídas coinciden con fuerza baja y arranque tardío.

| R1 | Caídas a η ≈ 0 después de aprender | η medio en las últimas 5 evaluaciones | Política final, η | Política final, llegaron |
|---|---|---|---|---|
| A (con $w_u$) | 4 | 0.583 | 0.960 | 20/20 |
| B ($w_u$ = 0) | 0 | 0.939 | 0.665 | 13/20 |

![Ablación de w_u en los cuatro niveles](../results/figures/sem13_ablacion_curriculo/fig46_ablacion_wu_niveles.png)

Figura 9. η en los cuatro niveles de las políticas A y B entrenadas en R1 (izquierda) y en R4 (derecha). La línea negra es la heurística que empuja siempre hacia la rama.

Sin $w_u$ desaparecen las caídas por fuerza débil durante el entrenamiento. Sin embargo, la política final de B en R1 falla en 7 de 20 episodios por otro motivo, porque vuelve a empujar hacia atrás y se queda en la entrada. Este atasco aparece en las últimas actualizaciones, después de un periodo en que la política sí llegaba, y no se debe al ruido de exploración (con ruido empeora a 4 de 20). En R4, A y B dan el mismo resultado.

Para revisar si la inestabilidad de R1 venía de PPO, se probó `n_steps` = 2048 en lugar de 512, para que cada actualización vea episodios completos de R1.

![n_steps 512 frente a 2048](../results/figures/sem13_v2/fig50_R1_nsteps_512_vs_2048.png)

Figura 10. η de evaluación en R1 con `n_steps` = 512 (gris) y 2048 (verde), con $w_u$ (izquierda) y sin $w_u$ (derecha).

Con 2048 el aprendizaje es más lento y con $w_u$ siguen apareciendo caídas, así que este cambio no explica la inestabilidad de R1.

La conclusión sobre $w_u$ está pendiente de redactar con el autor.

---

## 5. Matriz de políticas antes y después de los cambios

La matriz final usa la versión B (β = 12 y $w_u$ = 0). Se compara con la del modelo base (Figura 1).

![Matriz final](../results/figures/sem13_ablacion_curriculo/fig47_matriz_B.png)

Figura 11. Matriz final. A la izquierda η, al centro la pérdida al cambiar de nivel (FidelityGap) y a la derecha la diferencia con el modelo base (azul mejora, rojo empeora).

| Política | R1 | R2 | R3 | R4 | η medio | η medio en el modelo base |
|---|---|---|---|---|---|---|
| πR1 | 0.665 | 0.953 | 0.955 | 0.771 | 0.836 | 0.156 |
| πR2 | 0.000 | 0.936 | 0.897 | 0.644 | 0.619 | 0.887 |
| πR3 | 0.000 | 0.951 | 0.945 | 0.734 | 0.658 | 0.661 |
| πR4 | 0.960 | 0.954 | 0.954 | 0.776 | 0.911 | 0.904 |
| Heurística "rama" | 0.962 | 0.948 | 0.901 | 0.702 | 0.878 | 0.878 |

La mejora principal está en πR1, que pasa de 0.156 a 0.836 en η medio y ahora funciona en R2, R3 y R4. πR4 sigue siendo la que mejor generaliza (0.911). πR2 empeora en R1 (de 0.958 a 0) y πR3 se mantiene igual. Las políticas entrenadas con flujo pierden entre 0.21 y 0.29 al pasar a R4, mientras que la entrenada en R4 no pierde al pasar a niveles más simples.

---

## 6. Entrenamiento por currículo

Una sola política (versión B) entrena en orden R1, R2, R3 y R4. Cambia de nivel con η ≥ 0.90 en 3 evaluaciones seguidas o al llegar a 75 000 pasos. Usa el mismo presupuesto que una política fija (300 000 pasos). Gana si su η medio en R1–R4 supera al de πR4 (bitácora, entrada 12).

![Avance del currículo](../results/figures/sem13_ablacion_curriculo/fig48_curriculo_avance.png)

Figura 12. Arriba, η en los cuatro niveles durante el currículo. Las franjas indican el nivel en que se entrena y la línea discontinua es πR4 evaluada en R4. Abajo, η de los episodios de entrenamiento.

| Nivel | Pasos en el nivel | Motivo del cambio |
|---|---|---|
| R1 | 71 680 | Tope del nivel |
| R2 | 30 720 | η ≥ 0.90 en 3 evaluaciones seguidas |
| R3 | 30 720 | η ≥ 0.90 en 3 evaluaciones seguidas |
| R4 | 167 936 | Fin del presupuesto |

![Currículo frente a políticas fijas](../results/figures/sem13_ablacion_curriculo/fig49_curriculo_vs_fijas.png)

Figura 13. η por nivel y η medio del currículo, de πR4, de πR1 y de la heurística.

| Política | η en R1 | η en R2 | η en R3 | η en R4 | η medio R1–R4 |
|---|---|---|---|---|---|
| Currículo | 0.000 | 0.950 | 0.898 | 0.744 | 0.648 |
| πR4 (solo R4) | 0.960 | 0.954 | 0.954 | 0.776 | 0.911 |

El currículo no cumple el criterio de éxito (−0.263). Casi toda la diferencia está en R1, porque en R2–R4 queda cerca de πR4 (0.864 frente a 0.895). El currículo aprendió R1 recién al final de esa etapa y lo olvidó al entrenar en R2. R2 y R3 sí se conservaron durante la etapa de R4. Al final se comporta como πR2 y πR3, que tampoco funcionan en R1.

La interpretación de este resultado está pendiente de definir con el autor.

---

## 7. Conclusiones

1. La recompensa de Medany adaptada resuelve los atorados de R1 frente al modelo base (20 de 20 episodios frente a 8 de 20).
2. Ese cambio hizo caer el aprendizaje de R4 porque el desvío a la otra rama no se castigaba lo suficiente. Con β = 12 la política de R4 recupera la generalización y supera al modelo base. Se adopta β = 12.
3. Sobre el costo de fuerza $w_u$, la conclusión está pendiente de redactar con el autor.
4. La inestabilidad del aprendizaje en R1 no depende solo de la recompensa. La política alcanza la conducta correcta y la pierde en actualizaciones posteriores, y el cambio de `n_steps` no la explicó.
5. En la matriz final, πR1 mejora de 0.156 a 0.836 en η medio y πR4 sigue siendo la que mejor generaliza (0.911).
6. Con este diseño y una sola semilla, el currículo no cumple el criterio de éxito (0.648 frente a 0.911), principalmente porque pierde el desempeño en R1. La interpretación queda pendiente de definir con el autor.

---

## 8. Ideas de mejora para el siguiente sprint

| Idea | Familia | Costo estimado |
|---|---|---|
| Reportar el mejor modelo según la validación y no el último | Protocolo | No requiere reentrenar, porque los modelos intermedios ya están guardados |
| Usar semillas de prueba separadas (7000 a 7019) para el reporte final | Rigor de la evaluación | Unos 15 minutos de evaluación |
| Repetir las comparaciones clave con 3 semillas de PPO | Estabilidad | Entre 2 y 3 horas |
| Evaluar variantes del currículo, por ejemplo con repaso de los niveles anteriores o con otro tope para R1 | Hipótesis principal | Unos 70 minutos por variante |
| Variar el horizonte de R1, que hoy deja poco margen sobre los 1370 pasos del viaje | Sensibilidad | Unos 30 minutos por valor |
| Ablación de μ, κ y λ, de uno en uno | Ablación | Alrededor de 1 hora por término (R1 y R4) |
| Agregar ruido a las observaciones de las políticas congeladas | Robustez | Solo evaluación |

---

## 9. Evidencia y código

| Notebook | Contenido |
|---|---|
| [sem12_calibracion_vaso.ipynb](../notebooks/sem12_calibracion_vaso.ipynb) | Modelo base (sem12) |
| [sem13_recompensa_medany.ipynb](../notebooks/sem13_recompensa_medany.ipynb) | Cambio 1 en R1, modelos intermedios, ablación de $w_u$ en R1, prueba con ruido y `n_steps` |
| [sem13_v2_niveles.ipynb](../notebooks/sem13_v2_niveles.ipynb) | Cambio 1 en R1 a R4, diagnóstico de R4 y cambio 2 (β = 12) |
| [sem13_ablacion_matriz_curriculo.ipynb](../notebooks/sem13_ablacion_matriz_curriculo.ipynb) | Cambio 3 (versiones A y B), matriz final y currículo |

Los datos están en `experiments/sem12_ppo_piloto/`, `experiments/sem13_recompensa_medany/`, `experiments/sem13_v2_niveles/` y `experiments/sem13_ablacion_curriculo/`. Cada política guarda `model.zip`, `obs_rms.npz`, sus curvas y un `meta.json` con la semilla, los pasos y los parámetros de la recompensa.
