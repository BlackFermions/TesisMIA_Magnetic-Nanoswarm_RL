# Último sprint. Consolidación experimental de la solución

Proyecto de Investigación II, semanas 13 y 14. Rama `sprint5-busquedaHiperparametros`. Los resultados se obtuvieron el 11 de diciembre de 2026.

La tesis estudia la generalización de políticas de aprendizaje por refuerzo ante distintos niveles de fidelidad de simulación (R1 a R4). Un agente PPO controla un enjambre de 200 micropartículas magnéticas en una bifurcación en Y, en el entorno v0.3, escenario A.

---

## 1. Objetivo del sprint

El objetivo es obtener evidencia sobre lo que aporta cada componente de la función de recompensa y sobre las condiciones en que la solución funciona. La comparación se hace contra la mejor configuración estable del sprint anterior (sem12).

| Familia del catálogo | Experimento | Sección |
|---|---|---|
| Comparación con la referencia (obligatorio) | Recompensa de Medany adaptada frente a la recompensa de sem12 | 4 |
| Sensibilidad de los pesos de la recompensa | β = 2 frente a β = 12 | 5 |
| Ablación de términos de la recompensa | Con y sin costo de fuerza $w_u$ | 6 |
| Análisis de casos exitosos y fallidos | Modos de fallo observados | 7 |
| Sensibilidad de un hiperparámetro de PPO | `n_steps` = 512 frente a 2048 en R1 | 8 |
| Generalización | Matriz 4 × 4 con la recompensa elegida | 9 |
| Hipótesis principal de la tesis | Currículo R1 → R4 frente a entrenar solo en R4 | 10 |

---

## 2. Configuración de referencia (sem12)

- Entorno v0.3, escenario A, con una micropartícula de 5 µm y un gradiente de 5 T/m. La fuerza máxima es F_max = 0.158 y el horizonte es de 1519 pasos. R1 no tiene flujo, R2 tiene flujo estacionario, R3 flujo pulsátil y R4 flujo pulsátil con dispersión por glóbulos rojos.
- PPO con lr 3·10⁻⁴, γ 0.995, 4 entornos, `n_steps` 512, batch 256 y 10 épocas. Se usa `VecNormalize` solo en las observaciones, la observación `sin_fase` y una fase del latido al azar durante el entrenamiento. Semilla 1000 y 300 000 pasos por política.
- Recompensa de sem12, $r = 0.1\,\Delta d + 1\,\Delta\eta_{obj} - 0.5\,\Delta\eta_{otra} - (0.08/1519)\lVert F\rVert^2$.
- La métrica es η, la fracción de partículas que llega a la rama objetivo. Se mide en 20 episodios fijos por nivel (semillas 5000 a 5019, con cuatro fases del latido) y es la misma para todas las variantes. Las variantes no se comparan por su retorno, porque la definición de la recompensa cambia entre ellas.

Matriz de la referencia. Cada fila es el nivel de entrenamiento y cada columna el nivel de evaluación.

| sem12 | R1 | R2 | R3 | R4 |
|---|---|---|---|---|
| πR1 | 0.400 | 0.000 | 0.000 | 0.222 |
| πR2 | 0.958 | 0.958 | 0.955 | 0.675 |
| πR3 | 0.000 | 0.950 | 0.938 | 0.756 |
| πR4 | 0.966 | 0.952 | 0.944 | 0.754 |
| Heurística "rama" | 0.962 | 0.948 | 0.901 | 0.702 |

El problema de partida es que πR1 llega en solo 8 de 20 episodios y no funciona en R2 ni en R3.

---

## 3. Cambio evaluado. Recompensa basada en Medany et al. (2025), adaptada al enjambre

$$
r_t = \frac{c}{N}\sum_{i\,\in\,\text{activas}}\Big[\Big(\frac{1}{d_i+\varepsilon} - \lambda\Big) - \mu\,\mathbb{1}[\text{pared}_i]\max\!\Big(0,\tfrac{F\cdot n_i}{\lVert F\rVert}\Big) - \kappa\,\mathbb{1}[\text{castigada}_i]\Big]
+ \alpha\,\Delta\eta_{obj} - \beta\,\Delta\eta_{otra} - w_u\lVert F\rVert^2
$$

| Término | Valor | Qué incentiva |
|---|---|---|
| Distancia $1/(d+\varepsilon)$, con ε = 0.1 | c = 2/1519 | Acercarse a la meta |
| λ (tiempo) | 10 | Llegar pronto, ya que cada partícula activa cuesta en cada paso |
| μ (pared) | 0.5 | No empujar contra la pared, en proporción a la inclinación de F hacia ella |
| κ (centro) | 0.5 | Alejarse del centro al ir contra el flujo e ir por el centro al ir a favor. Sin flujo no actúa |
| α (llegada) | 10 | Cada partícula que entra en la rama objetivo |
| β (otra rama) | 2 y luego 12 (sección 5) | Castigo por cada partícula que entra en la otra rama |
| $w_u$ (esfuerzo) | 0.08/1519 o 0 (sección 6) | Costo por usar el imán |

El código está en [sem13_recompensa_medany.ipynb](../notebooks/sem13_recompensa_medany.ipynb), secciones 8 a 12.

---

## 4. Experimento obligatorio. Recompensa adaptada frente a la referencia en R1

Política entrenada y evaluada en R1, con 20 episodios.

| Recompensa | η medio | Llegaron | Pasos medios | \|F\| medio | Pasos empujando hacia atrás |
|---|---|---|---|---|---|
| sem12 (referencia) | 0.400 | 8/20 | 1461 | 0.95 | 61 % |
| Medany adaptada, primera versión (c = 1/1519) | 0.000 | 0/20 | 1519 | 0.24 | 7 % |
| Medany adaptada (c = 2/1519) | 0.960 | 20/20 | 1369 | 0.98 | 0 % |

La primera versión empujaba con poca fuerza y se quedaba a medio camino. Al subir c y tomar α, β, λ y ε de Medany, la política llega en todos los episodios. Como cambiaron varios parámetros a la vez, la mejora no se atribuye a uno solo.

Las figuras son [fig34](../results/figures/sem13_v2/fig34_convergencia_R1_v2.png) y [fig35](../results/figures/sem13_v2/fig35_diagnostico_R1_v2.png).

---

## 5. Sensibilidad del castigo β por partícula entregada a la otra rama

Con β = 2, πR4 perdía partículas hacia la otra rama y no funcionaba en R1. Con β bajo, mandar partículas a la otra rama resulta rentable porque dejan de pagar λ. Se probó β = 12 sin cambiar nada más.

Antes de entrenar se midió la alineación entre el retorno y η sobre 6 heurísticas, mediante la correlación de Spearman.

| Nivel | β = 2 | β = 12 |
|---|---|---|
| R1 | 0.770 | 0.770 |
| R2 | 0.939 | 0.940 |
| R3 | 0.919 | 0.960 |
| R4 | 0.936 | 0.975 |

Luego se entrenó la política en R4 y se evaluó en los cuatro niveles, con 20 episodios por casilla.

| πR4 | η en R1 | η en R2 | η en R3 | η en R4 | Otra rama en R4 |
|---|---|---|---|---|---|
| sem12 (referencia) | 0.966 | 0.952 | 0.944 | 0.754 | 19.7 % |
| β = 2 | 0.000 | 0.591 | 0.596 | 0.656 | 29.5 % |
| β = 12 | 0.960 | 0.953 | 0.955 | 0.771 | 18.0 % |
| Heurística "rama" | 0.962 | 0.948 | 0.901 | 0.702 | |

Con β = 12, πR4 vuelve a funcionar en R1, R2 y R3, supera a la referencia en R4 y su aprendizaje ya no decae (con β = 2 bajaba de 0.80 a 0.69). En R1 β no tiene efecto, porque sin flujo ninguna partícula llega a la otra rama. Se adoptó β = 12.

La figura es [fig42](../results/figures/sem13_v2/fig42_convergencia_v3_beta12.png) y el código está en [sem13_v2_niveles.ipynb](../notebooks/sem13_v2_niveles.ipynb), sección 10.

---

## 6. Ablación del costo de fuerza $w_u$

La versión A usa $w_u$ = 0.08/1519 y la versión B usa $w_u$ = 0. Todo lo demás es igual. En R1, B es idéntica a la corrida "v2b" de [sem13_recompensa_medany.ipynb](../notebooks/sem13_recompensa_medany.ipynb), sección 15.

### 6.1 Curva de evaluación en R1 (8 episodios cada 20 000 pasos)

| | Primera evaluación con η ≥ 0.9 | Evaluaciones en η ≈ 0 después de esa | η medio en las últimas 5 evaluaciones | η de entrenamiento en el último 20 % |
|---|---|---|---|---|
| A (con $w_u$) | 80 000 | 4 (100k, 120k, 220k, 260k) | 0.583 | 0.712 |
| B ($w_u$ = 0) | 140 000 | 0 | 0.939 | 0.932 |

### 6.2 Modelos guardados cada 20 000 pasos en R1 (8 episodios por modelo)

| Modelos de 160k a 280k | A (con $w_u$) | B ($w_u$ = 0) |
|---|---|---|
| Modelos con 8/8 episodios que llegan | 5 de 7 | 7 de 7 |
| \|F\| medio en los modelos que fallan | 0.79 y 0.58 | ninguno falla |
| Paso en que el enjambre empieza a avanzar | entre 83 y 158, y 338 y 602 en los que fallan | entre 61 y 123 |

### 6.3 Política final (20 episodios por casilla)

| Política | η en R1 | η en R2 | η en R3 | η en R4 | \|F\| medio en los primeros 300 pasos de R1 |
|---|---|---|---|---|---|
| A, entrenada en R1 | 0.960 | 0.955 | 0.955 | 0.777 | 0.95 |
| B, entrenada en R1 | 0.665 | 0.953 | 0.955 | 0.771 | 0.59 |
| A, entrenada en R4 | 0.960 | 0.954 | 0.955 | 0.771 | 1.00 |
| B, entrenada en R4 | 0.960 | 0.954 | 0.954 | 0.776 | 1.00 |

En R1, jugando la política con el ruido de exploración (como al entrenar), A llega en 19 de 20 episodios y B en 4 de 20.

Sin $w_u$ desaparecen las caídas por fuerza débil que tenía A. Pero la política final de B en R1 falla en 7 de 20 episodios por otro motivo, porque empuja hacia atrás y se queda en la entrada. En R4, A y B dan el mismo resultado.

La conclusión sobre $w_u$ está pendiente de redactar con el autor.

Las figuras son [fig43](../results/figures/sem13_v2/fig43_convergencia_R1_v2b.png), [fig44](../results/figures/sem13_v2/fig44_fotos_v2_vs_v2b.png), [fig45](../results/figures/sem13_ablacion_curriculo/fig45_ablacion_wu_convergencia.png) y [fig46](../results/figures/sem13_ablacion_curriculo/fig46_ablacion_wu_niveles.png).

---

## 7. Análisis de casos fallidos

| Modo de fallo | Dónde se observó | Evidencia |
|---|---|---|
| Fuerza débil y arranque tardío | R1, primera versión y versión A (caídas en 100k, 120k, 220k y 260k) | \|F\| entre 0.24 y 0.79. El enjambre empieza a avanzar entre los pasos 338 y 637, frente a 61 a 158 cuando llega |
| Atasco empujando hacia atrás | R1, versión B, política final | 6 de 20 episodios con avance de 0 %, el 100 % de los pasos hacia atrás y \|F\| ≈ 0.96 |
| Pérdida hacia la otra rama | R4 con β = 2 | 29.5 % de las partículas va a la otra rama (18.0 % con β = 12) |
| Falta de tiempo | R1, episodios lentos | Por ejemplo, la versión B con la semilla 5017 termina con η = 0.82 y el enjambre casi en la salida, con \|F\| = 0.80. A fuerza máxima, el viaje toma unos 1370 de los 1519 pasos |
| Fuerza en dirección poco eficiente | R1, política del currículo (sección 10) | Fuerza alta (\|F\| = 0.91) a unos 51°, sin llegar en ningún episodio dentro del horizonte |

El atasco de B no se debe al ruido de exploración, porque con ruido empeora (4 de 20). Aparece en las últimas actualizaciones del entrenamiento, después de un periodo en que la política sí llegaba.

El código está en [sem13_recompensa_medany.ipynb](../notebooks/sem13_recompensa_medany.ipynb), secciones 13 y 15.2 a 15.4, y en [sem13_v2_niveles.ipynb](../notebooks/sem13_v2_niveles.ipynb), sección 8.

---

## 8. Sensibilidad de `n_steps` de PPO en R1

Con `n_steps` = 512, cada actualización de PPO ve solo un tercio de un episodio de R1, y podría alterar la acción del inicio sin datos del inicio. Este valor se fijó cuando el horizonte era de 800 pasos. Se probó 2048, que cubre episodios completos, con las versiones A y B.

| Recompensa | n_steps | Primera evaluación con η ≥ 0.9 | Caídas a η ≈ 0 después | η medio en las últimas 5 evaluaciones | Episodios de entrenamiento que llegan | Final sin ruido | Final con ruido (3 muestras) |
|---|---|---|---|---|---|---|---|
| A | 512 | 80 000 | 4 | 0.583 | 74/200 | 20/20 | 57/60* |
| A | 2048 | 120 000 | 2 | 0.875 | 2/196 | 20/20 | 33/60 |
| B | 512 | 140 000 | 0 | 0.939 | 87/204 | 13/20 | 12/60* |
| B | 2048 | 240 000 | 0 | 0.875 | 2/196 | 20/20 | 18/60 |

\* Con `n_steps` = 512, las 3 muestras con ruido salieron idénticas por un error en la semilla, que ya se corrigió. Equivalen a 20 episodios repetidos.

Con 2048 el aprendizaje es más lento y A sigue teniendo caídas. Las políticas finales llegan sin ruido, pero con ruido fallan en la mitad o más de los episodios. El resultado no confirma que `n_steps` sea la causa de la inestabilidad.

La figura es [fig50](../results/figures/sem13_v2/fig50_R1_nsteps_512_vs_2048.png) y el código está en [sem13_recompensa_medany.ipynb](../notebooks/sem13_recompensa_medany.ipynb), sección 15.5.

---

## 9. Generalización con la matriz 4 × 4 (versión B)

Cada política se entrenó en un nivel (fila) y se evaluó en los cuatro (columnas), con las mismas 20 semillas y fases que la referencia.

| B | R1 | R2 | R3 | R4 | η medio R1–R4 | η medio R1–R4 en sem12 |
|---|---|---|---|---|---|---|
| πR1 | 0.665 | 0.953 | 0.955 | 0.771 | 0.836 | 0.156 |
| πR2 | 0.000 | 0.936 | 0.897 | 0.644 | 0.619 | 0.887 |
| πR3 | 0.000 | 0.951 | 0.945 | 0.734 | 0.658 | 0.661 |
| πR4 | 0.960 | 0.954 | 0.954 | 0.776 | 0.911 | 0.904 |
| Heurística "rama" | 0.962 | 0.948 | 0.901 | 0.702 | 0.878 | 0.878 |

FidelityGap, definido como Gap(i → j) = η(πRi en Ri) − η(πRi en Rj). Un valor positivo indica que la política pierde desempeño al cambiar de nivel.

| B | R1 | R2 | R3 | R4 |
|---|---|---|---|---|
| πR1 | 0 | −0.288 | −0.290 | −0.106 |
| πR2 | 0.936 | 0 | 0.039 | 0.292 |
| πR3 | 0.945 | −0.006 | 0 | 0.210 |
| πR4 | −0.184 | −0.178 | −0.178 | 0 |

En su propio nivel, la diferencia de PPO frente a la heurística es de −0.297 en R1, −0.012 en R2, +0.044 en R3 y +0.073 en R4.

πR4 es la que mejor generaliza (0.911), igual que en sem12. πR1 mejora mucho frente a sem12 (de 0.156 a 0.836). πR2 y πR3 no funcionan en R1. Entrenar con flujo pierde entre 0.21 y 0.29 al pasar a R4, mientras que entrenar en R4 no pierde nada al pasar a niveles más simples.

La figura es [fig47](../results/figures/sem13_ablacion_curriculo/fig47_matriz_B.png) y el código está en [sem13_ablacion_matriz_curriculo.ipynb](../notebooks/sem13_ablacion_matriz_curriculo.ipynb), secciones 5 a 7.

---

## 10. Currículo R1 → R2 → R3 → R4 frente a entrenar solo en R4

Una sola política (versión B) entrena en orden R1, R2, R3 y R4. Cambia de nivel con η ≥ 0.90 en 3 evaluaciones seguidas o al llegar a 75 000 pasos. Usa el mismo presupuesto que una política fija (300 000 pasos). Gana si su η medio en R1–R4 supera al de πR4 (bitácora, entrada 12).

| Nivel | Pasos en el nivel | Motivo del cambio |
|---|---|---|
| R1 | 71 680 | Tope del nivel |
| R2 | 30 720 | η ≥ 0.90 en 3 evaluaciones seguidas |
| R3 | 30 720 | η ≥ 0.90 en 3 evaluaciones seguidas |
| R4 | 167 936 | Fin del presupuesto |

Evolución de η durante el currículo, con evaluaciones en los cuatro niveles.

| Paso | Entrena en | η en R1 | η en R2 | η en R3 | η en R4 |
|---|---|---|---|---|---|
| 61 440 | R1 | 0.00 | 0.52 | 0.52 | 0.52 |
| 71 680 | R1 | 0.96 | 0.55 | 0.56 | 0.53 |
| 81 920 | R2 | 0.96 | 0.95 | 0.93 | 0.73 |
| 92 160 | R2 | 0.00 | 0.96 | 0.95 | 0.76 |
| 133 120 | R3 | 0.00 | 0.96 | 0.95 | 0.76 |
| 204 800 | R4 | 0.00 | 0.95 | 0.95 | 0.80 |
| 301 056 | R4 | 0.00 | 0.95 | 0.90 | 0.76 |

Resultado final con 20 episodios por casilla.

| Política | η en R1 | η en R2 | η en R3 | η en R4 | η medio R1–R4 | Otra rama en R4 |
|---|---|---|---|---|---|---|
| Currículo | 0.000 | 0.950 | 0.898 | 0.744 | 0.648 | 20.8 % |
| πR4 (solo R4) | 0.960 | 0.954 | 0.954 | 0.776 | 0.911 | 17.6 % |

El currículo no cumple el criterio de éxito (−0.263). Casi toda la diferencia está en R1, porque en R2–R4 queda cerca de πR4 (0.864 frente a 0.895).

El currículo aprendió R1 recién al final de esa etapa y lo olvidó al entrenar en R2. Desde los 92 160 pasos su η en R1 fue 0. R2 y R3 sí se conservaron durante la etapa de R4. Al final se comporta como πR2 y πR3, que tampoco funcionan en R1.

La interpretación de este resultado está pendiente de definir con el autor.

Las figuras son [fig48](../results/figures/sem13_ablacion_curriculo/fig48_curriculo_avance.png) y [fig49](../results/figures/sem13_ablacion_curriculo/fig49_curriculo_vs_fijas.png), y el código está en [sem13_ablacion_matriz_curriculo.ipynb](../notebooks/sem13_ablacion_matriz_curriculo.ipynb), sección 8.


---

## 12. Conclusiones 

1. La recompensa adaptada de Medany resuelve R1 frente a la referencia (20 de 20 episodios frente a 8 de 20) y es la base de los experimentos siguientes.
2. Se adopta β = 12, porque corrige la pérdida de partículas hacia la otra rama en R4 y restablece la generalización de πR4 hacia R1, R2 y R3.
3. Sobre el costo de fuerza $w_u$, la conclusión está pendiente de redactar con el autor.
4. La inestabilidad del aprendizaje en R1 no depende solo de la recompensa. La política alcanza la conducta correcta y la pierde en actualizaciones posteriores. Su causa no está identificada, y el cambio de `n_steps` no la explicó (sección 8).
5. Con la versión B, πR4 es la política que mejor generaliza (η medio de 0.911), como ocurría con la referencia.
6. Con este diseño y una sola semilla, el currículo no cumple el criterio de éxito (0.648 frente a 0.911), principalmente porque pierde el desempeño en R1. La interpretación queda pendiente de definir con el autor.

---

## 13. Ideas de mejora para el siguiente sprint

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

## 14. Evidencia y código

| Notebook | Contenido |
|---|---|
| [sem13_recompensa_medany.ipynb](../notebooks/sem13_recompensa_medany.ipynb) | Recompensa adaptada en R1, modelos intermedios, ablación de $w_u$ en R1, prueba con ruido y `n_steps` |
| [sem13_v2_niveles.ipynb](../notebooks/sem13_v2_niveles.ipynb) | Recompensa en R1 a R4, matriz con β = 2, diagnóstico de R4 y β = 12 |
| [sem13_ablacion_matriz_curriculo.ipynb](../notebooks/sem13_ablacion_matriz_curriculo.ipynb) | Ablación entre A y B, matriz con B y currículo |

Los datos están en `experiments/sem13_recompensa_medany/`, `experiments/sem13_v2_niveles/` y `experiments/sem13_ablacion_curriculo/`. Cada política guarda `model.zip`, `obs_rms.npz`, sus curvas y un `meta.json` con la semilla, los pasos y los parámetros de la recompensa.
