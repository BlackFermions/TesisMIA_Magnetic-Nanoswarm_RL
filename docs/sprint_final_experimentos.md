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

El problema de partida es que πR1 llega en solo 8 de 20 episodios en su propio nivel y no funciona en R2 ni en R3. Además, con la recompensa de sem12 una heurística que duda 200 pasos antes de ir a la rama recibe más retorno que una que va directo.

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

En la primera versión la política empujaba con poca fuerza (\|F\| = 0.24) y se detenía alrededor del 27 % del camino, porque con un c pequeño el costo de fuerza pesaba más que la ganancia por avanzar. Con c = 2/1519, y con α, β, λ y ε tomados de Medany, la política llega en todos los episodios. Como entre ambas versiones cambiaron varios parámetros a la vez, la mejora no se atribuye a un solo término.

Las figuras son [fig34](../results/figures/sem13_v2/fig34_convergencia_R1_v2.png) y [fig35](../results/figures/sem13_v2/fig35_diagnostico_R1_v2.png).

---

## 5. Sensibilidad del castigo β por partícula entregada a la otra rama

Con β = 2, la política entrenada en R4 perdió partículas hacia la otra rama y dejó de funcionar en R1. Una partícula que entra en la otra rama deja de pagar λ, por lo que con un β bajo ese camino puede resultar rentable. Se probó β = 12 sin cambiar ningún otro valor.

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

Durante el entrenamiento, la curva de evaluación de πR4 con β = 2 bajó de 0.80 a 0.69. Con β = 12 subió a 0.85 a los 40 000 pasos y se mantuvo entre 0.78 y 0.80.

Con β = 12, πR4 recupera la generalización hacia R1, R2 y R3 y supera a la referencia (0.771 frente a 0.754) y a la heurística (0.702) en su propio nivel. En R1 el valor de β no tiene efecto, porque sin flujo ninguna partícula llega a la otra rama, y la política R1 con β = 12 resultó idéntica a la de β = 2. Por estos resultados se adoptó β = 12.

La figura es [fig42](../results/figures/sem13_v2/fig42_convergencia_v3_beta12.png) y el código está en [sem13_v2_niveles.ipynb](../notebooks/sem13_v2_niveles.ipynb), sección 10.

---

## 6. Ablación del costo de fuerza $w_u$

La versión A usa $w_u$ = 0.08/1519 y la versión B usa $w_u$ = 0. Todo lo demás es igual, con β = 12, la misma semilla y el mismo presupuesto. En R1, la versión B coincide con la corrida "v2b" de [sem13_recompensa_medany.ipynb](../notebooks/sem13_recompensa_medany.ipynb), sección 15. Sus curvas de evaluación son idénticas, y en ninguno de los 204 episodios de entrenamiento hubo partículas en la otra rama.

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

Entre los 140 000 y los 280 000 pasos, B no tuvo ninguna caída. En A las caídas coinciden con una fuerza baja (\|F\| entre 0.58 y 0.79) y un arranque tardío, que es el efecto esperado de $w_u$ porque hace rentable empujar con poca fuerza. Sin embargo, la política final de B entrenada en R1 falla en 7 de 20 episodios por otro motivo. Empuja hacia atrás con fuerza alta (\|F\| ≈ 0.96) y se queda en la entrada, un modo de fallo que no depende de la magnitud de la fuerza. En R4 las políticas A y B dan prácticamente el mismo resultado en los cuatro niveles.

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

Para saber si el atasco de B se debía al ruido de exploración, se jugó la política con ruido. B empeoró (4 de 20, frente a 13 de 20 sin ruido), así que el ruido no la rescata.

Respecto del momento en que aparece el atasco, 11 de los últimos 12 episodios de entrenamiento de B llegan, el modelo de los 300 000 pasos falla en 1 de 8 episodios y el modelo final (301 056 pasos) en 7 de 20. El atasco surge en las últimas actualizaciones, después de un periodo en que la política sí llegaba.

El código está en [sem13_recompensa_medany.ipynb](../notebooks/sem13_recompensa_medany.ipynb), secciones 13 y 15.2 a 15.4, y en [sem13_v2_niveles.ipynb](../notebooks/sem13_v2_niveles.ipynb), sección 8.

---

## 8. Sensibilidad de `n_steps` de PPO en R1

La hipótesis era que, con `n_steps` = 512, cada actualización de PPO ve alrededor de un tercio de un episodio de R1 (unos 1370 pasos) y puede modificar la acción del inicio sin tener datos del inicio. Con 2048, cada actualización ve episodios completos. El valor de 512 se fijó en el Sprint 3, cuando el horizonte era de 800 pasos, y la búsqueda de hiperparámetros del Sprint 5 (entorno v0.2) solo probó 256, 512 y 1024.

Se cambió únicamente `n_steps`, de 512 a 2048, con las versiones A y B. Esto implica menos actualizaciones (37 en lugar de 147), con un total de pasos de gradiente similar.

| Recompensa | n_steps | Primera evaluación con η ≥ 0.9 | Caídas a η ≈ 0 después | η medio en las últimas 5 evaluaciones | Episodios de entrenamiento que llegan | Final sin ruido | Final con ruido (3 muestras) |
|---|---|---|---|---|---|---|---|
| A | 512 | 80 000 | 4 | 0.583 | 74/200 | 20/20 | 57/60* |
| A | 2048 | 120 000 | 2 | 0.875 | 2/196 | 20/20 | 33/60 |
| B | 512 | 140 000 | 0 | 0.939 | 87/204 | 13/20 | 12/60* |
| B | 2048 | 240 000 | 0 | 0.875 | 2/196 | 20/20 | 18/60 |

\* Con `n_steps` = 512, las 3 muestras con ruido salieron idénticas por un error en la semilla, que ya se corrigió. Equivalen a 20 episodios repetidos.

Con 2048 el aprendizaje es más lento. Los episodios de entrenamiento casi nunca llegan (2 de 196) y B recién alcanza una buena evaluación a los 240 000 pasos. En A siguen apareciendo caídas. Las políticas finales llegan en 20 de 20 episodios sin ruido y no se atascan en la entrada, pero con ruido solo llegan en el 55 % (A) y el 30 % (B) de los episodios. Este resultado no confirma que `n_steps` sea la causa de la inestabilidad en R1, porque la menor cantidad de actualizaciones afecta la comparación y, a los 300 000 pasos, las corridas con 2048 se encuentran en una etapa más temprana del aprendizaje.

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

πR4 tiene el mayor η medio (0.911), similar al de la referencia (0.904). πR2 y πR3 no funcionan en R1 (η = 0). En sem12, πR2 sí funcionaba en R1 (0.958) y πR3 no (0.000). πR1 mejora su η medio frente a sem12 (de 0.156 a 0.836), aunque su valor en R1 (0.665) refleja la caída al final del entrenamiento descrita en la sección 6. Las políticas entrenadas con flujo pierden entre 0.21 y 0.29 al pasar a R4, y πR4 pierde menos al pasar a los niveles más simples, donde incluso mejora.

La figura es [fig47](../results/figures/sem13_ablacion_curriculo/fig47_matriz_B.png) y el código está en [sem13_ablacion_matriz_curriculo.ipynb](../notebooks/sem13_ablacion_matriz_curriculo.ipynb), secciones 5 a 7.

---

## 10. Currículo R1 → R2 → R3 → R4 frente a entrenar solo en R4

El diseño sigue la entrada 12 de la bitácora. Una sola política, con la versión B, conserva la red y la normalización de observaciones al cambiar de nivel. Pasa al siguiente nivel cuando obtiene η ≥ 0.90 en 3 evaluaciones seguidas (cada 10 240 pasos, con 8 episodios) o al llegar al tope de 75 000 pasos por nivel. El presupuesto total es de 300 000 pasos, igual que el de cada política fija, y R4 recibe lo que queda. El criterio de éxito establecido de antemano es que el η medio del currículo en R1–R4 supere al de πR4.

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

La diferencia en η medio es de −0.263, de modo que el currículo no cumple el criterio de éxito. Sin contar R1, el η medio en R2–R4 es de 0.864 para el currículo y de 0.895 para πR4.

La etapa de R1 terminó por el tope justo cuando la política obtuvo su primera evaluación buena en R1 (0.96 a los 71 680 pasos). Una evaluación después de pasar a R2, el η en R1 seguía en 0.96, pero desde los 92 160 pasos bajó a 0 y no se recuperó hasta el final. R2 y R3 se mantuvieron alrededor de 0.95 durante toda la etapa de R4, con R3 en 0.90 al final. En R1, la política final empuja con fuerza alta (\|F\| = 0.91) en un ángulo medio de 51° y ningún episodio llega dentro del horizonte. La fila final del currículo se parece a las de πR2 y πR3 de la matriz, que tampoco funcionan en R1. El entrenamiento del currículo tomó 71 minutos, frente a 33 a 40 minutos de cada política fija, por las evaluaciones en los cuatro niveles.

La interpretación de este resultado está pendiente de definir con el autor.

Las figuras son [fig48](../results/figures/sem13_ablacion_curriculo/fig48_curriculo_avance.png) y [fig49](../results/figures/sem13_ablacion_curriculo/fig49_curriculo_vs_fijas.png), y el código está en [sem13_ablacion_matriz_curriculo.ipynb](../notebooks/sem13_ablacion_matriz_curriculo.ipynb), sección 8.

---

## 11. Limitaciones

- Todos los experimentos usan una sola semilla de PPO (1000). Con esta semilla, el resultado en R1 depende del momento en que se corta el entrenamiento (sección 6.3), por lo que es necesario repetir con al menos 3 semillas.
- Las semillas de validación y de prueba se superponen. Las 8 de validación (5000 a 5007) están dentro de las 20 de evaluación (5000 a 5019). En R1, donde la fase del latido no influye, 8 de los 20 episodios de prueba coinciden con los de validación. Además, las versiones de la recompensa se eligieron observando esta misma evaluación.
- Entre la primera y la segunda versión de la recompensa cambiaron varios parámetros a la vez (sección 4).
- Se reporta el último modelo de cada entrenamiento y no el mejor según la validación.
- El umbral τ y el tope del currículo son provisionales (bitácora, entrada 12) y se probó una sola configuración.

---

## 12. Conclusiones actualizadas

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
